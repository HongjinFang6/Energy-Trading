"""Predict, then robustly optimize using an enclosing error ellipsoid.

Lossless battery only. Put beside train_profit.py, compare_models.py and the
existing evaluation scripts. Run: python compare_robust.py
The final 20% is never used to fit the predictor or the uncertainty set.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
import warnings

import cvxpy as cp
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.multioutput import MultiOutputRegressor

from battery import daily_schedule, solve
from compare_models import comparison_table
from evaluate import day_inputs, evaluate_week, load_data
from train_profit import build_inputs, predictor_for


def fit_ellipsoid(errors):
    """Minimum-volume enclosing ellipsoid, to conic solver tolerances.

    In scaled error coordinates r, fit ||A r + b|| <= 1 by maximizing
    log_det(A). Convert back to errors e = mu + P u, ||u|| <= 1.
    This encloses the observed calibration errors; it is not a statistical
    guarantee that a chosen percentage of future errors will be covered.
    """
    errors = np.asarray(errors, dtype=float)
    n, d = errors.shape
    if n <= d or not np.isfinite(errors).all():
        raise ValueError("Need more finite calibration days than price dimensions")
    scale = errors.std(axis=0)
    if (scale <= 1e-10).any():
        raise ValueError("Degenerate calibration residuals")
    normalized = errors / scale
    if np.linalg.matrix_rank(normalized - normalized.mean(axis=0)) < d:
        raise ValueError("Calibration errors do not span the 24-dimensional price space")
    A = cp.Variable((d, d), symmetric=True)
    b = cp.Variable(d)
    translated = normalized @ A + np.ones((n, 1)) @ cp.reshape(b, (1, d), order="C")
    problem = cp.Problem(cp.Maximize(cp.log_det(A)),
                         [A >> 1e-8 * np.eye(d), cp.norm(translated, axis=1) <= 1])
    problem.solve(solver="CLARABEL", max_iter=300)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"Ellipsoid fit not optimal: {problem.status}")
    inverse = np.linalg.solve(A.value, np.eye(d))
    mu = -scale * (inverse @ b.value)
    P = scale[:, None] * inverse
    lengths = np.linalg.norm(np.linalg.solve(P, (errors - mu).T), axis=0)
    # Only enlarge for numerical containment, never shrink a fitted axis.
    P *= max(1., lengths.max()) * (1 + 1e-8)
    return mu, P, problem.status


class EllipsoidScheduler:
    def __init__(self, predict, mu, P, radius):
        self.predict, self.mu, self.P, self.radius = predict, mu, P, radius
        if radius > 0:
            self.forecast = cp.Parameter(24)
            self.initial = cp.Parameter(nonneg=True)
            self.p = cp.Variable(24)
            s = cp.Variable(25)
            # max_e (forecast+e) @ p = (forecast+mu) @ p
            #                              + radius * ||P.T @ p||_2.
            cost = (self.forecast + mu) @ self.p + radius * cp.norm(P.T @ self.p, 2)
            self.problem = cp.Problem(cp.Minimize(cost), [
                self.p >= -2.5, self.p <= 2.5, s >= 0, s <= 5,
                s[0] == self.initial, s[1:] == s[:-1] + self.p,
            ])

    def prices(self, month, day, weekday, forecast, past_prices):
        # Log the same RAW predictions for all policies. Bias is handled in
        # the decision objective, not disguised as a different forecaster.
        return self.predict(month, day, weekday, forecast, past_prices)

    def __call__(self, month, day, weekday, initial_energy, days_remaining,
                 net_load_forecast, past_net_load_forecasts,
                 past_realized_net_load, past_realized_da_prices):
        predicted = self.prices(month, day, weekday, net_load_forecast, past_realized_da_prices)
        if self.radius == 0:
            return daily_schedule(predicted + self.mu, initial_energy, 1.)
        self.forecast.value = predicted
        self.initial.value = initial_energy
        self.problem.solve(solver="CLARABEL", warm_start=True,
                           tol_gap_abs=1e-8, tol_gap_rel=1e-8, tol_feas=1e-9)
        if self.problem.status != cp.OPTIMAL or self.p.value is None:
            raise RuntimeError(f"Robust daily optimization failed: {self.problem.status}")
        # Production-side roundoff protection; the evaluator still checks
        # the returned output and never repairs it.
        energy, actions = float(initial_energy), []
        for value in self.p.value:
            action = float(np.clip(value, max(-2.5, -energy), min(2.5, 5 - energy)))
            actions.append(action)
            energy = float(np.clip(energy + action, 0, 5))
        return np.asarray(actions).reshape(24, 1)


def predictions(predict, market, indices):
    rows = []
    for index in indices:
        inputs = day_inputs(market, index, 5., 0)
        rows.append(predict(inputs[0], inputs[1], inputs[2], inputs[5], inputs[8]))
    return np.stack(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--lasso-alpha", type=float, default=.1)
    parser.add_argument("--radii", nargs="+", type=float, default=[1.])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "robust_comparison")
    args = parser.parse_args()
    if "CLARABEL" not in cp.installed_solvers():
        parser.error("CVXPY's CLARABEL solver is required; install cvxpy with its standard solvers")
    if not np.isfinite([args.lasso_alpha, *args.radii]).all() or args.lasso_alpha <= 0 or min(args.radii) <= 0:
        parser.error("alpha and radii must be finite and positive")
    radii = list(dict.fromkeys(args.radii))
    market = load_data(args.data_dir)
    outer_split = int(.8 * market["days"])
    fit_end = int(.8 * outer_split)
    fitting = np.arange(fit_end)
    calibration = np.arange(fit_end, outer_split)
    testing = np.arange(outer_split, market["days"])
    print(f"Chronological: {len(fitting)} predictor-fit / {len(calibration)} calibration / "
          f"{len(testing)} testing days. Lossless; terminal value OFF.", flush=True)
    started = perf_counter()
    x, y, mean, std = build_inputs(market, fitting)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        estimator = MultiOutputRegressor(Lasso(alpha=args.lasso_alpha, max_iter=20000,
                                               tol=1e-3, selection="cyclic")).fit(x, y)
    predict = predictor_for(estimator, mean, std)
    predictor_seconds = perf_counter() - started
    # Sign convention is ACTUAL minus PREDICTED, so actual = predicted + e.
    errors = market["price"][calibration + 7] - predictions(predict, market, calibration)
    print("Fitting a minimum-volume enclosing ellipsoid to calibration errors...", flush=True)
    started = perf_counter()
    mu, P, fit_status = fit_ellipsoid(errors)
    ellipsoid_seconds = perf_counter() - started
    # Diagnostics only: never use these errors to fit mu/P or select a radius.
    test_errors = market["price"][testing + 7] - predictions(predict, market, testing)
    test_lengths = np.linalg.norm(np.linalg.solve(P, (test_errors - mu).T), axis=0)
    calibration_lengths = np.linalg.norm(np.linalg.solve(P, (errors - mu).T), axis=0)
    oracle = solve(market["price"][testing + 7].ravel(), eta=1.)
    if not oracle["certified_optimal"]:
        raise RuntimeError("Testing oracle was not certified optimal")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.csv").unlink(missing_ok=True)
    np.savez(args.output / "ellipsoid.npz", mu=mu, P=P, errors=errors,
             calibration_day_indices=calibration, input_mean=mean, input_std=std)
    policies = [("Nominal", np.zeros(24), 0.), ("Bias_adjusted", mu, 0.)]
    policies += [(f"Robust_radius_{radius:g}", mu, radius) for radius in radii]
    records, actions = [], []
    for name, center, radius in policies:
        scheduler = EllipsoidScheduler(predict, center, P, radius)
        result, rows = evaluate_week(scheduler, market, testing, 1.)
        if result["revenue"] > oracle["revenue_upper_bound"] + 1e-5:
            raise ValueError("Score exceeds matched oracle bound")
        passed = result["status"] == "passed"
        error = np.array([row["predicted_price"] - row["actual_price"] for row in rows])
        records.append(dict(
            model=name, seed=0, radius=radius, eta=1., terminal_value_enabled=False,
            predictor_fit_days=len(fitting), calibration_days=len(calibration),
            testing_days=len(testing), **result,
            oracle_revenue=oracle["revenue"], oracle_certified=True,
            oracle_capture_pct=100*result["revenue"]/oracle["revenue"]
                if passed and oracle["revenue"] > 0 else np.nan,
            regret=oracle["revenue"]-result["revenue"] if passed else np.nan,
            price_mae=np.abs(error).mean() if passed else np.nan,
            price_mse=(error**2).mean() if passed else np.nan,
            fit_seconds=predictor_seconds + (ellipsoid_seconds if name != "Nominal" else 0),
            convergence_warnings=0, ellipsoid_status=fit_status,
            calibration_coverage_pct=100*np.mean(calibration_lengths <= radius+1e-6) if radius else np.nan,
            test_coverage_pct=100*np.mean(test_lengths <= radius+1e-6) if radius else np.nan,
            settings=json.dumps(dict(lasso_alpha=args.lasso_alpha, radius=radius)),
        ))
        for t, row in enumerate(rows):
            row.update(model=name, seed=0, eta=1., radius=radius,
                       oracle_action_mwh=oracle["schedule"][t, 0],
                       oracle_energy_after_mwh=oracle["energy"][t + 1])
        actions.extend(rows)
        pd.DataFrame(records).to_csv(args.output / "runs.csv", index=False)
        pd.DataFrame(actions).to_csv(args.output / "actions.csv", index=False)
        print(f"{name}: {result['status']}, actual revenue ${result['revenue']:,.2f}; "
              f"{result['error']}", flush=True)
    summary = comparison_table(pd.DataFrame(records))
    summary.to_csv(args.output / "comparison.csv", index=False)
    print("\nSame-predictor holdout comparison:")
    print(summary.round(2).to_string(index=False))
    print("\nCoverage diagnostics are in runs.csv; they are not future coverage guarantees.")
    print("Saved comparison.csv, runs.csv, actions.csv and ellipsoid.npz to", args.output)


if __name__ == "__main__":
    main()
