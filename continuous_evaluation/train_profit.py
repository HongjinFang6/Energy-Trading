"""LASSO versus a LASSO-initialized linear predictor trained with SPO+.

Lossless battery only. Keep beside compare_models.py and the existing scripts.
Reference: Elmachtoub & Grigas, Smart 'Predict, then Optimize', Management
Science 68(1), 2022. https://doi.org/10.1287/mnsc.2020.3922
SPO+ targets daily decision regret; evaluation scores continuous actual revenue.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.multioutput import MultiOutputRegressor

from battery import solve
from compare_models import ComparisonScheduler, comparison_table
from evaluate import evaluate_week, load_data
from model import PRICE_LAGS, features, numeric_inputs

STATES = np.array([0., 2.5, 5.])


def optimal_action(costs, energy):
    result = solve(costs, initial_energy=float(energy), eta=1.)
    if not result["certified_optimal"]:
        raise RuntimeError("SPO+ requires an optimal training solve")
    return result["schedule"].ravel()


def spo_plus(predicted, actual, oracle_actions, energies):
    """Exact SPO+ value with a valid subgradient, without differentiating SciPy.

    p_star = argmin_p actual @ p
    p_bar  = argmin_p (2*predicted-actual) @ p
    loss   = (2*predicted-actual) @ (p_star-p_bar)
    gradient with respect to predicted = 2*(p_star-p_bar).
    Both solves must use the SAME initial energy and physical constraints.
    """
    reflected = (2 * predicted.detach() - actual).cpu().numpy()
    other_actions = np.stack([optimal_action(c, energy)
                              for c, energy in zip(reflected, energies)])
    other_actions = torch.as_tensor(other_actions, dtype=predicted.dtype)
    return ((2 * predicted - actual) * (oracle_actions - other_actions)).sum(dim=1)


def build_inputs(market, training):
    indices = training + 7
    forecasts = market["forecast"][indices]
    profiles = market["price"][indices[:, None] - PRICE_LAGS]
    numeric = numeric_inputs(forecasts, profiles)
    mean, std = numeric.mean(axis=0), numeric.std(axis=0)
    std[std == 0] = 1
    x = features(market["calendar"][indices], forecasts, profiles, mean, std)[:, 0, :170].numpy()
    return x, market["price"][indices], mean, std


def predictor_for(model, mean, std, torch_model=False):
    def predict(month, day, weekday, forecast, past_prices):
        past = np.asarray(past_prices)
        if past.shape != (24, 7):
            raise ValueError("Expected (24,7) historical price profiles")
        profiles = past[:, PRICE_LAGS - 1].T[None]
        x = features([[month, day, weekday]], np.asarray(forecast).reshape(1,24),
                     profiles, mean, std)[:, 0, :170].numpy()
        if not torch_model:
            return model.predict(x)[0]
        with torch.no_grad():
            return model(torch.as_tensor(x, dtype=torch.float64)).numpy()[0]
    return predict


def warm_start(estimator):
    network = torch.nn.Linear(170, 24).double()
    with torch.no_grad():
        network.weight.copy_(torch.tensor(np.stack([e.coef_ for e in estimator.estimators_])))
        network.bias.copy_(torch.tensor([e.intercept_ for e in estimator.estimators_]))
    return network


def fit_profit(estimator, x, y, oracle_cache, seed, args):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    network = warm_start(estimator)
    tx, ty = torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    with torch.no_grad():
        initial_predictions = network(tx).clone()
    optimizer = torch.optim.Adam(network.parameters(), lr=args.lr)
    history = []
    for epoch in range(args.profit_epochs):
        order = rng.permutation(len(x))
        total_loss, total_anchor = 0., 0.
        for start in range(0, len(x), args.batch_size):
            batch = order[start:start + args.batch_size]
            state_ids = rng.integers(len(STATES), size=len(batch))
            oracle_actions = torch.tensor(oracle_cache[batch, state_ids], dtype=torch.float64)
            predicted = network(tx[batch])
            losses = spo_plus(predicted, ty[batch], oracle_actions, STATES[state_ids])
            anchor = ((predicted - initial_predictions[batch]) ** 2).mean()
            # Divide daily SPO+ by 24 for numerical scaling. The optional
            # anchor penalizes excessive drift from the original predictor.
            loss = losses.mean() / 24 + args.anchor_weight * anchor
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += losses.detach().sum().item()
            total_anchor += anchor.detach().item() * len(batch)
        history.append(dict(seed=seed, epoch=epoch + 1,
                            mean_spo_plus=total_loss / len(x),
                            anchor_mse=total_anchor / len(x)))
        print(f"  Profit epoch {epoch + 1}: sampled daily SPO+ = "
              f"{total_loss / len(x):.2f} (surrogate, not earned profit)", flush=True)
    network.eval()
    return network, history


def score(name, seed, predict, market, testing, oracle, fit_seconds, settings):
    result, rows = evaluate_week(ComparisonScheduler(predict, 1.), market, testing, 1.)
    if result["revenue"] > oracle["revenue_upper_bound"] + 1e-5:
        raise ValueError("Score exceeds matched oracle bound")
    passed = result["status"] == "passed"
    errors = np.array([r["predicted_price"] - r["actual_price"] for r in rows])
    record = dict(
        model=name, seed=seed, eta=1., terminal_value_enabled=False, **result,
        oracle_revenue=oracle["revenue"], oracle_certified=oracle["certified_optimal"],
        oracle_capture_pct=100 * result["revenue"] / oracle["revenue"]
            if passed and oracle["revenue"] > 0 else np.nan,
        regret=oracle["revenue"] - result["revenue"] if passed else np.nan,
        price_mae=np.abs(errors).mean() if passed else np.nan,
        price_mse=(errors**2).mean() if passed else np.nan,
        fit_seconds=fit_seconds, convergence_warnings=0,
        settings=json.dumps(settings, sort_keys=True), training_days=int(testing[0]),
        testing_days=len(testing),
    )
    for t, row in enumerate(rows):
        row.update(model=name, seed=seed, eta=1.,
                   oracle_action_mwh=oracle["schedule"][t, 0],
                   oracle_energy_after_mwh=oracle["energy"][t + 1])
    print(f"{name}, seed {seed}: {result['status']}, actual revenue "
          f"${result['revenue']:,.2f}; {result['error']}", flush=True)
    return record, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 77, 123])
    parser.add_argument("--profit-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--lasso-alpha", type=float, default=.1)
    parser.add_argument("--anchor-weight", type=float, default=0.)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "profit_comparison")
    args = parser.parse_args()
    if min(args.profit_epochs, args.batch_size) < 1 or not np.isfinite(
            [args.lr, args.lasso_alpha, args.anchor_weight]).all() or min(
            args.lr, args.lasso_alpha) <= 0 or args.anchor_weight < 0:
        parser.error("Epochs, batch size, lr and alpha must be positive; anchor-weight must be nonnegative")
    seeds = list(dict.fromkeys(args.seeds))
    market = load_data(args.data_dir)
    split = int(.8 * market["days"])
    training, testing = np.arange(split), np.arange(split, market["days"])
    print(f"Training {split} days; continuous holdout {len(testing)} days; lossless; terminal value OFF.")
    x, y, mean, std = build_inputs(market, training)
    started = perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        estimator = MultiOutputRegressor(Lasso(alpha=args.lasso_alpha, max_iter=20000,
                                               tol=1e-3, selection="cyclic")).fit(x, y)
    lasso_seconds = perf_counter() - started
    print("Caching training-only perfect-price daily actions at 0, 2.5 and 5 MWh...", flush=True)
    started = perf_counter()
    cache = np.stack([np.stack([optimal_action(c, energy) for energy in STATES]) for c in y])
    cache_seconds = perf_counter() - started
    # This holdout oracle is used ONLY for reporting, never for fitting.
    oracle = solve(market["price"][testing + 7].ravel(), eta=1.)
    if not oracle["certified_optimal"]:
        raise RuntimeError("Holdout oracle was not certified optimal")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.csv").unlink(missing_ok=True)
    records, actions, training_history = [], [], []
    settings = dict(lasso_alpha=args.lasso_alpha, profit_epochs=args.profit_epochs,
                    batch_size=args.batch_size, lr=args.lr, anchor_weight=args.anchor_weight,
                    training_initial_energies=STATES.tolist())
    for seed in seeds:
        baseline = predictor_for(estimator, mean, std)
        record, rows = score("LASSO", seed, baseline, market, testing, oracle,
                             lasso_seconds, dict(alpha=args.lasso_alpha))
        records.append(record)
        actions.extend(rows)
        started = perf_counter()
        network, history = fit_profit(estimator, x, y, cache, seed, args)
        duration = perf_counter() - started + cache_seconds + lasso_seconds
        training_history.extend(history)
        predict = predictor_for(network, mean, std, torch_model=True)
        record, rows = score("Linear_SPOplus", seed, predict, market, testing, oracle,
                             duration, settings)
        records.append(record)
        actions.extend(rows)
        pd.DataFrame(records).to_csv(args.output / "runs.csv", index=False)
        pd.DataFrame(actions).to_csv(args.output / "actions.csv", index=False)
        pd.DataFrame(training_history).to_csv(args.output / "training.csv", index=False)
    summary = comparison_table(pd.DataFrame(records))
    summary.to_csv(args.output / "comparison.csv", index=False)
    print("\nContinuous holdout revenue (no holdout-based epoch selection):")
    print(summary.round(2).to_string(index=False))
    print("\nSaved comparison.csv, runs.csv, actions.csv and training.csv to", args.output)


if __name__ == "__main__":
    main()
