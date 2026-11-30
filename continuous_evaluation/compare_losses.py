"""Controlled loss comparison; same inputs, weights, batches and battery model.

Run python compare_losses.py. Defaults: LASSO-initialized linear predictor,
20 fine-tuning epochs, all 17 losses, seeds 42/77/123. --predictor mlp uses
the original shared-hour 194-64-1 MLP, warmed up for 2000 MSE epochs first.
No holdout-based epoch selection or loss-weight optimization is performed.
This is a fixed-budget SCREEN of objectives, not a claim of full convergence.
"""
import argparse
import copy
import json
import os
from pathlib import Path
from time import perf_counter
import warnings

os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.multioutput import MultiOutputRegressor

from battery import solve
from compare_models import comparison_table
from evaluate import load_data
from loss_suite import LOSSES,forecast_loss
from model import train_model
from train_profit import (STATES,build_inputs,optimal_action,predictor_for,
                          score,warm_start)

METRICS=["rank_accuracy_pct","direction_accuracy_pct","price_turn_f1",
         "peak_accuracy_pct","trough_accuracy_pct","peak_time_mae_hours",
         "trough_time_mae_hours","spread_mae","slope_mae"]


class HourlyMLP(torch.nn.Module):
    """Present the same daily features to the original shared-hour MLP."""
    def __init__(self,network):
        super().__init__()
        self.network=network.double()
        self.register_buffer("hours",torch.eye(24,dtype=torch.float64))

    def forward(self,x):
        repeated=x[:,None,:].expand(-1,24,-1)
        return self.network(torch.cat([repeated,self.hours[None].expand(len(x),-1,-1)],dim=2))


def diagnostic_metrics(rows,scale,tie_margin):
    if not rows:return {}
    data=pd.DataFrame(rows)
    actual=data.actual_price.to_numpy().reshape(-1,24)
    predicted=data.predicted_price.to_numpy().reshape(-1,24)
    i,j=np.triu_indices(24,1)
    spread=actual[:,j]-actual[:,i]
    predicted_spread=predicted[:,j]-predicted[:,i]
    valid=np.abs(spread)>tie_margin*scale
    rank=100*np.mean(np.sign(spread[valid])==np.sign(predicted_spread[valid])) if valid.any() else np.nan
    dy,dp=np.diff(actual,axis=1),np.diff(predicted,axis=1)
    valid_direction=np.abs(dy)>tie_margin*scale
    direction=100*np.mean(np.sign(dy[valid_direction])==np.sign(dp[valid_direction])) if valid_direction.any() else np.nan
    valid_turn=valid_direction[:,:-1]&valid_direction[:,1:]
    true_turn=(dy[:,:-1]*dy[:,1:]<0)&valid_turn
    predicted_turn=(dp[:,:-1]*dp[:,1:]<0)&valid_turn
    denominator=true_turn.sum()+predicted_turn.sum()
    turn_f1=2*(true_turn&predicted_turn).sum()/denominator if denominator else np.nan
    peak_hit,trough_hit,peak_error,trough_error=[],[],[],[]
    for y,p in zip(actual,predicted):
        high=np.flatnonzero(np.isclose(y,y.max(),rtol=0,atol=1e-6))
        low=np.flatnonzero(np.isclose(y,y.min(),rtol=0,atol=1e-6))
        peak,trough=np.argmax(p),np.argmin(p)
        peak_hit.append(peak in high);trough_hit.append(trough in low)
        peak_error.append(np.abs(high-peak).min());trough_error.append(np.abs(low-trough).min())
    return dict(rank_accuracy_pct=rank,direction_accuracy_pct=direction,
                price_turn_f1=turn_f1,peak_accuracy_pct=100*np.mean(peak_hit),
                trough_accuracy_pct=100*np.mean(trough_hit),
                peak_time_mae_hours=np.mean(peak_error),trough_time_mae_hours=np.mean(trough_error),
                spread_mae=np.abs(predicted_spread-spread).mean(),slope_mae=np.abs(dp-dy).mean())


def train_variant(initial,x,y,cache,seed,name,args):
    network=copy.deepcopy(initial)
    network.train()
    tx,ty=torch.tensor(x,dtype=torch.float64),torch.tensor(y,dtype=torch.float64)
    center,scale=float(y.mean()),max(float(y.std()),1e-8)
    optimizer=torch.optim.Adam(network.parameters(),lr=args.lr)
    # Identical mini-batch order across losses; state RNG is independent so
    # enabling SPO+ cannot change the subsequent mini-batch permutations.
    order_rng=np.random.default_rng(seed)
    state_rng=np.random.default_rng(seed+1000)
    history=[]
    for epoch in range(args.epochs):
        order=order_rng.permutation(len(x))
        state_ids=state_rng.integers(len(STATES),size=len(x))
        total=0.
        for start in range(0,len(x),args.batch_size):
            batch=order[start:start+args.batch_size]
            ids=state_ids[batch]
            stars=torch.tensor(cache[batch,ids],dtype=torch.float64) if cache is not None and "SPOplus" in name else None
            predicted=network(tx[batch])
            loss=forecast_loss(name,predicted,ty[batch],center,scale,args.weight,
                args.temperature,args.tie_margin,args.dtw_gamma,args.dilate_alpha,
                oracle_actions=stars,energies=STATES[ids])
            if not torch.isfinite(loss):raise RuntimeError("Non-finite training loss")
            optimizer.zero_grad()
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in network.parameters()):
                raise RuntimeError("Non-finite gradient")
            torch.nn.utils.clip_grad_norm_(network.parameters(),max_norm=5.)
            optimizer.step()
            total+=loss.detach().item()*len(batch)
        history.append(dict(predictor=args.predictor,loss=name,seed=seed,epoch=epoch+1,
                            training_objective=total/len(x)))
        if epoch==0 or (epoch+1)%5==0 or epoch+1==args.epochs:
            print(f"  {name} epoch {epoch+1}: objective={total/len(x):.5f}",flush=True)
    network.eval()
    return network,history


def summarize(records):
    runs=pd.DataFrame(records)
    result=comparison_table(runs)
    for metric in METRICS:
        result[metric]=result.model.map(runs.groupby("model")[metric].mean())
        result.loc[~result.eligible,metric]=np.nan
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--predictor",choices=["linear","mlp"],default="linear")
    parser.add_argument("--losses",nargs="+",choices=LOSSES,default=LOSSES)
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,77,123])
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--warmup-epochs",type=int,default=2000)
    parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--lr",type=float,default=.001)
    parser.add_argument("--lasso-alpha",type=float,default=.1)
    parser.add_argument("--weight",type=float,default=.5)
    parser.add_argument("--temperature",type=float,default=.25)
    parser.add_argument("--tie-margin",type=float,default=.05)
    parser.add_argument("--dtw-gamma",type=float,default=.01)
    parser.add_argument("--dilate-alpha",type=float,default=.5)
    parser.add_argument("--output",type=Path,default=None)
    args=parser.parse_args()
    positive=[args.lr,args.lasso_alpha,args.temperature,args.dtw_gamma]
    if not np.isfinite(positive+[args.weight,args.tie_margin,args.dilate_alpha]).all() or min(positive)<=0 or min(
            args.epochs,args.warmup_epochs,args.batch_size)<1 or min(args.weight,args.tie_margin)<0 or not 0<args.dilate_alpha<1:
        parser.error("Invalid positive iteration/scale parameters or nonnegative loss weights")
    args.output=args.output or Path(__file__).resolve().parent/f"loss_comparison_{args.predictor}"
    names=list(dict.fromkeys(args.losses));seeds=list(dict.fromkeys(args.seeds))
    torch.set_num_threads(1)
    market=load_data(args.data_dir)
    split=int(.8*market["days"])
    training,testing=np.arange(split),np.arange(split,market["days"])
    x,y,mean,std=build_inputs(market,training)
    scale=max(float(y.std()),1e-8)
    print(f"{args.predictor}: {split} fitting / {len(testing)} continuous held-out days.")
    print("Same initialization and mini-batch order across losses; terminal value OFF; lossless.")
    print("All target scaling is global and fitted on training data only.",flush=True)
    cache=None;cache_seconds=0.
    if any("SPOplus" in name for name in names):
        print("Caching training-only daily oracle actions at 0, 2.5 and 5 MWh...",flush=True)
        started=perf_counter()
        cache=np.stack([np.stack([optimal_action(c,e) for e in STATES]) for c in y])
        cache_seconds=perf_counter()-started
    oracle=solve(market["price"][testing+7].ravel(),eta=1.)
    if not oracle["certified_optimal"]:raise RuntimeError("Holdout oracle is not certified optimal")
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"comparison.csv").unlink(missing_ok=True)
    records,actions,history=[],[],[]
    settings={k:v for k,v in vars(args).items() if k not in ("output","data_dir")}
    settings.update(price_center=float(y.mean()),price_scale=scale,gradient_clip=5.,
                    target_scaling="global_training_only",protocol="shared_warm_start_finetuning",
                    daily_starting_energies=STATES.tolist(),warmup_learning_rate=.001,
                    torch_version=torch.__version__,sklearn_version=sklearn.__version__,
                    numpy_version=np.__version__)
    for seed in seeds:
        print(f"\nInitializing {args.predictor}, seed {seed}",flush=True)
        started=perf_counter()
        torch.manual_seed(seed)
        if args.predictor=="linear":
            with warnings.catch_warnings():
                warnings.simplefilter("error",ConvergenceWarning)
                estimator=MultiOutputRegressor(Lasso(alpha=args.lasso_alpha,max_iter=20000,
                    tol=1e-3,selection="cyclic")).fit(x,y)
            initial=warm_start(estimator)
        else:
            network,m,s=train_model(market,training,seed,args.warmup_epochs,.001)
            np.testing.assert_allclose(m,mean);np.testing.assert_allclose(s,std)
            initial=HourlyMLP(network)
        initial.eval()
        initial_seconds=perf_counter()-started
        for name in ["Initial"]+names:
            label=f"{args.predictor}_{name}"
            print(f"\n{label}, seed {seed}",flush=True)
            started=perf_counter()
            try:
                if name=="Initial":network=initial
                else:
                    network,trace=train_variant(initial,x,y,cache,seed,name,args)
                    history.extend(trace)
                fit_seconds=initial_seconds+perf_counter()-started+(cache_seconds if "SPOplus" in name else 0.)
                predict=predictor_for(network,mean,std,torch_model=True)
                record,rows=score(label,seed,predict,market,testing,oracle,fit_seconds,settings)
            except Exception as error:
                message=f"{type(error).__name__}: {error}"
                def failing(*inputs):raise RuntimeError(message)
                record,rows=score(label,seed,failing,market,testing,oracle,
                                  initial_seconds+perf_counter()-started,settings)
            record.update(predictor=args.predictor,loss=name,**{m:np.nan for m in METRICS})
            if record["status"]=="passed":record.update(diagnostic_metrics(rows,scale,args.tie_margin))
            records.append(record);actions.extend(rows)
            pd.DataFrame(records).to_csv(args.output/"runs.csv",index=False)
            pd.DataFrame(actions).to_csv(args.output/"actions.csv",index=False)
            pd.DataFrame(history).to_csv(args.output/"training.csv",index=False)
    summary=summarize(records)
    summary.to_csv(args.output/"comparison.csv",index=False)
    display=["model","eligible","mean_revenue","std_revenue","oracle_capture_pct",
             "price_mae","rank_accuracy_pct","direction_accuracy_pct","peak_time_mae_hours"]
    print("\nSame-budget holdout loss comparison:")
    print(summary[display].round(2).to_string(index=False))
    print("\nSaved comparison.csv, runs.csv, actions.csv, training.csv to",args.output)
    print(f"All {len(names)} objectives use fixed loss weights, not holdout-tuned weights.")


if __name__=="__main__":main()
