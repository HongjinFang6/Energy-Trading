"""Forecast losses and reproducible checks: python loss_suite.py --check.

Published methods: RankNet (Burges et al., ICML 2005); DILATE, equations
(1)-(4) (Le Guen & Thome, NeurIPS 2019); SPO+ (Elmachtoub & Grigas, 2022).
The weighted ranking, spread, slope, turning-point and peak combinations
below are explicitly our adaptations, not exact reproductions of whole papers.
MAE_Spread uses the price + pairwise-variability family in Smets et al.,
Energy 333 (2025), equation (7), with exponent 1 and uniform component weights.
MAE_DirectionalSpread is a wrong-sign spread penalty adaptation, inspired by
Serafin & Weron (Energy Economics, 2025), not their full trading experiment.

All ordinary losses use one GLOBAL training-fitted price mean/std, not per-day
or per-hour target normalization. Normalizing each day separately would hide
economically important price levels or spread magnitudes.
"""
import argparse
import numpy as np
import torch
from torch.nn import functional as F

LOSSES = ["MSE", "MAE", "Huber", "MSE_Spread", "MAE_Spread", "MSE_Rank",
          "MSE_Slope", "MSE_Direction", "MAE_DirectionalSpread", "MSE_Peaks",
          "MSE_PeakTime", "MSE_TurningPoints", "MSE_ShapeCombo", "DILATE",
          "MSE_DILATE", "SPOplus", "MSE_SPOplus"]


def weighted_mean(value, weight):
    # Return a connected zero if every target pair is tied/near-tied.
    return (value * weight).sum() / weight.sum().clamp_min(1e-12)


def components(p, y, temperature=.25, tie_margin=.05):
    """p,y: (days,hours), expressed in global training-standardized price units."""
    n = p.shape[1]
    i, j = torch.triu_indices(n, n, offset=1, device=p.device)
    predicted_spread, spread = p[:, j] - p[:, i], y[:, j] - y[:, i]
    direction = spread.sign()
    weights = spread.abs().clamp(max=3.) * (spread.abs() > tie_margin)
    rank = weighted_mean(F.softplus(-direction * predicted_spread / temperature), weights)
    dp, dy = p[:, 1:] - p[:, :-1], y[:, 1:] - y[:, :-1]
    slope_weights = dy.abs().clamp(max=3.) * (dy.abs() > tie_margin)
    directional = weighted_mean(F.softplus(-dy.sign() * dp / temperature), slope_weights)
    # Soft labels handle broad peaks and near-ties without a hard argmax gradient.
    target_high, target_low = F.softmax(y / temperature, dim=1), F.softmax(-y / temperature, dim=1)
    peaks = -.5 * ((target_high * F.log_softmax(p / temperature, dim=1)).sum(dim=1)
                   + (target_low * F.log_softmax(-p / temperature, dim=1)).sum(dim=1)).mean()
    hours = torch.arange(n, device=p.device, dtype=p.dtype)
    # Distance to the nearest exactly tied true extremum, rather than an
    # expected argmax index (which could incorrectly average two distant peaks).
    high_mask, low_mask = y == y.max(dim=1, keepdim=True).values, y == y.min(dim=1, keepdim=True).values
    distances = (hours[:, None] - hours[None, :]).abs()[None]
    high_distance = distances.masked_fill(~high_mask[:, None, :], float("inf")).min(dim=2).values
    low_distance = distances.masked_fill(~low_mask[:, None, :], float("inf")).min(dim=2).values
    peak_time = .5 * ((F.softmax(p / temperature, dim=1) * high_distance).sum(dim=1)
                     + (F.softmax(-p / temperature, dim=1) * low_distance).sum(dim=1)).mean() / max(1, n-1)
    # This detects price-curve turns, NOT battery charge/discharge switches.
    up = torch.sigmoid(dp / temperature)
    turn_probability = up[:, :-1] * (1-up[:, 1:]) + (1-up[:, :-1]) * up[:, 1:]
    true_turn = (dy[:, :-1] * dy[:, 1:] < 0).to(p.dtype)
    valid_turn = (dy[:, :-1].abs() > tie_margin) & (dy[:, 1:].abs() > tie_margin)
    turn_loss = weighted_mean(F.binary_cross_entropy(
        turn_probability.clamp(1e-7, 1-1e-7), true_turn, reduction="none"), valid_turn.to(p.dtype))
    return dict(
        MSE=F.mse_loss(p,y), MAE=F.l1_loss(p,y), Huber=F.huber_loss(p,y,delta=1.),
        spread=F.huber_loss(predicted_spread,spread,delta=1.),
        spread_absolute=F.l1_loss(predicted_spread,spread), rank=rank,
        slope=F.huber_loss(dp,dy,delta=1.), direction=directional,
        wrong_spread=weighted_mean(F.relu(-spread * predicted_spread),
                                   (spread.abs() > tie_margin).to(p.dtype)),
        peaks=peaks, peak_time=peak_time, turns=turn_loss,
    )


def soft_dtw(distance, gamma=.01):
    """Exact soft-DTW recurrence, vectorized across anti-diagonals and days.

    No alignment is detached: second derivatives remain available for DILATE.
    """
    batch, n, m = distance.shape
    zero, infinity = distance.new_zeros(batch), distance.new_full((batch,), float("inf"))
    cells = {(0,0): zero}
    for diagonal in range(2, n+m+1):
        pairs = [(i,diagonal-i) for i in range(max(1,diagonal-m),min(n,diagonal-1)+1)]
        previous = torch.stack([torch.stack([
            cells.get((i-1,j),infinity), cells.get((i,j-1),infinity),
            cells.get((i-1,j-1),infinity)],dim=1) for i,j in pairs],dim=1)
        local = torch.stack([distance[:,i-1,j-1] for i,j in pairs],dim=1)
        values = local - gamma * torch.logsumexp(-previous/gamma,dim=2)
        for (i,j), value in zip(pairs,values.unbind(dim=1)):
            cells[i,j] = value
    return cells[n,m]


def dilate(p,y,gamma=.01,alpha=.5):
    """Original separated shape/temporal DILATE equations, scalar time series.

    Shape = soft-DTW of squared distances; temporal = expected alignment
    weighted by (i-j)^2 / T^2. create_graph=True is ESSENTIAL to train timing.
    Soft-DTW itself may be negative; that is not an implementation error.
    """
    distance = (p[:,:,None]-y[:,None,:])**2
    shape = soft_dtw(distance,gamma)
    alignment = torch.autograd.grad(shape.sum(),distance,create_graph=True)[0]
    hours = torch.arange(p.shape[1],device=p.device,dtype=p.dtype)
    omega = (hours[:,None]-hours[None,:])**2 / p.shape[1]**2
    temporal = (alignment * omega).sum(dim=(1,2))
    return (alpha*shape+(1-alpha)*temporal).mean()


def forecast_loss(name,predicted,actual,center,scale,weight=.5,
                  temperature=.25,tie_margin=.05,gamma=.01,dilate_alpha=.5,
                  oracle_actions=None,energies=None):
    p,y = (predicted-center)/scale,(actual-center)/scale
    if name in ("SPOplus","MSE_SPOplus"):
        from train_profit import spo_plus
        # Dimensionless daily regret surrogate, using original $/MWh costs.
        decision = spo_plus(predicted,actual,oracle_actions,energies).mean() / (p.shape[1]*scale*2.5)
        return decision if name=="SPOplus" else F.mse_loss(p,y)+weight*decision
    if name in ("DILATE","MSE_DILATE"):
        shape = dilate(p,y,gamma,dilate_alpha)
        return shape if name=="DILATE" else F.mse_loss(p,y)+weight*shape
    c = components(p,y,temperature,tie_margin)
    if name in ("MSE","MAE","Huber"):
        return c[name]
    if name=="MAE_Spread":
        return c["MAE"]+weight*c["spread_absolute"]
    if name=="MAE_DirectionalSpread":
        return c["MAE"]+weight*c["wrong_spread"]
    if name=="MSE_ShapeCombo":
        return c["MSE"]+weight*(c["spread"]+c["rank"]+c["slope"]+c["peaks"]+c["turns"])/5
    term = {"MSE_Spread":"spread", "MSE_Rank":"rank", "MSE_Slope":"slope",
            "MSE_Direction":"direction", "MSE_Peaks":"peaks", "MSE_PeakTime":"peak_time",
            "MSE_TurningPoints":"turns"}[name]
    return c["MSE"]+weight*c[term]


def checks():
    """Independent references and finite-difference tests, not just shape tests."""
    torch.set_num_threads(1)
    torch.manual_seed(18)
    dtype=torch.float64
    y=torch.tensor([[0.,1.,3.,2.,-1.]],dtype=dtype)
    good,bad=components(y,y),components(-y,y)
    for term in ["rank","direction","peaks"]:
        assert good[term] < bad[term]
    monotonic=torch.arange(5,dtype=dtype)[None]
    assert good["turns"] < components(monotonic,y)["turns"]
    assert good["spread"].item()==0 and good["slope"].item()==0
    assert components(y+40,y)["spread"].item() < 1e-20
    flat=components(torch.zeros_like(y),torch.zeros_like(y))
    for term in ["rank","direction","turns"]:
        assert flat[term].item()==0
    # Squared all-pair spreads equal centered MSE, an important redundancy.
    p=torch.randn(2,5,dtype=dtype)
    r=p-y
    i,j=torch.triu_indices(5,5,1)
    np.testing.assert_allclose(((r[:,j]-r[:,i])**2).sum(dim=1),
                               5*((r-r.mean(dim=1,keepdim=True))**2).sum(dim=1))
    target=torch.tensor([[0.,0.,8.,0.,0.]],dtype=dtype)
    near=torch.tensor([[0.,0.,0.,8.,0.]],dtype=dtype)
    far=torch.tensor([[8.,0.,0.,0.,0.]],dtype=dtype)
    assert components(near,target)["peak_time"] < components(far,target)["peak_time"]
    # Enumerate every 3x3 warping path: independent of the DP recurrence.
    paths=[]
    def enumerate_paths(i,j,path):
        path=path+[(i,j)]
        if (i,j)==(2,2):
            paths.append(path);return
        for di,dj in [(1,0),(0,1),(1,1)]:
            if i+di<3 and j+dj<3: enumerate_paths(i+di,j+dj,path)
    enumerate_paths(0,0,[])
    assert len(paths)==13
    masks=torch.zeros(13,3,3,dtype=dtype)
    for k,path in enumerate(paths):
        for i,j in path:masks[k,i,j]=1
    d=torch.rand(1,3,3,dtype=dtype,requires_grad=True)
    gamma=.2
    costs=(masks*d[:,None]).sum(dim=(2,3))
    brute=-gamma*torch.logsumexp(-costs/gamma,dim=1)
    dp=soft_dtw(d,gamma)
    torch.testing.assert_close(dp,brute)
    expected=(F.softmax(-costs/gamma,dim=1)[:,:,None,None]*masks).sum(dim=1)
    alignment=torch.autograd.grad(dp.sum(),d,create_graph=True)[0]
    torch.testing.assert_close(alignment,expected)
    idx=torch.arange(3,dtype=dtype)
    omega=(idx[:,None]-idx[None,:])**2/9
    actual_temporal=(alignment*omega).sum()
    brute_temporal=(expected*omega).sum()
    torch.testing.assert_close(torch.autograd.grad(actual_temporal,d,retain_graph=True)[0],
                               torch.autograd.grad(brute_temporal,d)[0])
    assert torch.autograd.gradcheck(lambda x:soft_dtw(x,.2), (d,),atol=1e-5)
    pp=torch.randn(1,3,dtype=dtype,requires_grad=True)
    yy=torch.randn(1,3,dtype=dtype)
    assert torch.autograd.gradcheck(lambda x:dilate(x,yy,.2,.5),(pp,),atol=1e-4)
    # Test complete loss gradients away from nondifferentiable Huber/MAE kinks.
    pp=torch.randn(2,5,dtype=dtype,requires_grad=True)
    yy=torch.randn(2,5,dtype=dtype)
    for name in LOSSES:
        if name in ("SPOplus","MSE_SPOplus","DILATE","MSE_DILATE"):continue
        assert torch.autograd.gradcheck(lambda x:forecast_loss(name,x,yy,0.,1.),(pp,),atol=1e-4),name
    # Battery-specific SPO+ sign and true-regret upper bound.
    from train_profit import optimal_action
    for energy in [0.,2.5,5.]:
        yy=torch.randn(1,24,dtype=dtype)*20+40
        pp=(torch.randn(1,24,dtype=dtype)*20+40).requires_grad_()
        star=torch.tensor(optimal_action(yy[0].numpy(),energy)[None],dtype=dtype)
        loss=forecast_loss("SPOplus",pp,yy,0.,1.,oracle_actions=star,energies=[energy])
        loss.backward()
        reflected=optimal_action((2*pp.detach()-yy)[0].numpy(),energy)
        torch.testing.assert_close(pp.grad,2*(star-torch.tensor(reflected[None]))/(24*2.5))
        regret=yy[0].numpy()@(optimal_action(pp.detach()[0].numpy(),energy)-star[0].numpy())
        assert loss.item()*24*2.5 >= regret-1e-5
    print("PASS: pair ordering/direction/ties, spread invariance and algebraic identity,")
    print("peak timing, all ordinary loss finite differences, soft-DTW vs all 13 paths,")
    print("alignment and temporal second derivatives, DILATE finite differences,")
    print("and SPO+ gradient sign/decision-regret bound at all three starting energies.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if args.check:checks()
    else:print("Available losses:",", ".join(LOSSES))
