"""Compare five price predictors on the same chronological 80/20 battery run.

Put beside model.py, evaluate.py and battery.py. Run: python compare_models.py
No hyperparameters are selected using the holdout. Terminal value is always zero.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
import warnings

# Avoid excessive OpenMP threads in the 24 histogram boosting regressors.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, Ridge
from sklearn.multioutput import MultiOutputRegressor

from battery import daily_schedule, solve
from evaluate import evaluate_week, load_data
from model import PRICE_LAGS, Scheduler, features, numeric_inputs, train_model

NAMES = ["MLP", "Ridge", "HistGradientBoosting", "LASSO", "RandomForest"]


class ComparisonScheduler:
    """Use the same physical optimizer, with zero terminal value for every model."""
    def __init__(self, predict, eta):
        self.predict, self.eta = predict, eta

    def prices(self, month, day, weekday, forecast, past_prices):
        return self.predict(month, day, weekday, forecast, past_prices)

    def __call__(self, month, day, weekday, initial_energy, days_remaining,
                 net_load_forecast, past_net_load_forecasts,
                 past_realized_net_load, past_realized_da_prices):
        prices = self.prices(month, day, weekday, net_load_forecast,
                             past_realized_da_prices)
        return daily_schedule(prices, initial_energy, self.eta)


def fit_predictor(name, market, training, seed, args):
    if name == "MLP":
        network, mean, std = train_model(market, training, seed, args.epochs, args.lr)
        # Use only its price prediction method: terminal policy is overridden.
        predictor = Scheduler(network, mean, std, args.eta).prices
        return predictor, dict(epochs=args.epochs, learning_rate=args.lr,
                               architecture="194-64-1 shared across hours"), 0

    indices = training + 7
    forecasts = market["forecast"][indices]
    profiles = market["price"][indices[:, None] - PRICE_LAGS]
    numeric = numeric_inputs(forecasts, profiles)
    mean, std = numeric.mean(axis=0), numeric.std(axis=0)
    std[std == 0] = 1
    # The first 170 features are identical for all hours in a day. Predicting
    # 24 output slots supplies hour identity without redundant one-hot inputs.
    # In particular, Ridge/LASSO have distinct coefficients for each hour.
    x = features(market["calendar"][indices], forecasts, profiles, mean, std)[:, 0, :170].numpy()
    y = market["price"][indices]

    if name == "Ridge":
        settings = dict(alpha=args.ridge_alpha, solver="svd")
        estimator = Ridge(**settings)
    elif name == "LASSO":
        settings = dict(alpha=args.lasso_alpha, max_iter=20000, tol=1e-3,
                        selection="cyclic")
        estimator = MultiOutputRegressor(Lasso(**settings))
    elif name == "HistGradientBoosting":
        settings = dict(loss="squared_error", learning_rate=.05,
                        max_iter=args.boost_iterations, max_leaf_nodes=15,
                        min_samples_leaf=20, l2_regularization=1.,
                        early_stopping=False, random_state=seed)
        estimator = MultiOutputRegressor(HistGradientBoostingRegressor(**settings))
    else:
        settings = dict(n_estimators=args.forest_trees, min_samples_leaf=3,
                        max_features=.7, random_state=seed, n_jobs=1)
        estimator = RandomForestRegressor(**settings)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(x, y)
    convergence_warnings = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    for warning in caught:
        print(f"  {warning.category.__name__}: {warning.message}", flush=True)

    def predict(month, day, weekday, forecast, past_prices):
        past = np.asarray(past_prices, dtype=float)
        if past.shape != (24, 7):
            raise ValueError("Expected historical prices with shape (24,7)")
        profiles = past[:, PRICE_LAGS - 1].T[None]
        z = features([[month, day, weekday]], np.asarray(forecast).reshape(1, 24),
                     profiles, mean, std)[:, 0, :170].numpy()
        return estimator.predict(z)[0]

    return predict, settings, convergence_warnings


def comparison_table(runs):
    records = []
    for name, group in runs.groupby("model", sort=False):
        eligible = bool(group.status.eq("passed").all())
        records.append(dict(
            model=name, eligible=eligible, runs=len(group),
            failed_runs=int(group.status.ne("passed").sum()),
            mean_revenue=group.revenue.mean() if eligible else np.nan,
            std_revenue=group.revenue.std() if eligible else np.nan,
            worst_seed_revenue=group.revenue.min() if eligible else np.nan,
            oracle_revenue=group.oracle_revenue.iloc[0],
            oracle_certified=bool(group.oracle_certified.all()),
            oracle_capture_pct=group.oracle_capture_pct.mean() if eligible else np.nan,
            mean_regret=group.regret.mean() if eligible else np.nan,
            price_mae=group.price_mae.mean() if eligible else np.nan,
            price_rmse=np.sqrt(group.price_mse.mean()) if eligible else np.nan,
            mean_fit_seconds=group.fit_seconds.mean(),
            mean_scheduler_seconds=group.seconds.mean(),
            convergence_warnings=int(group.convergence_warnings.sum()),
        ))
    return pd.DataFrame(records).sort_values(
        ["eligible", "mean_revenue"], ascending=[False, False])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--models", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 77, 123])
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--eta", type=float, choices=[1., .95], default=1.)
    parser.add_argument("--ridge-alpha", type=float, default=10.)
    parser.add_argument("--lasso-alpha", type=float, default=.1)
    parser.add_argument("--boost-iterations", type=int, default=200)
    parser.add_argument("--forest-trees", type=int, default=300)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "model_comparison")
    args = parser.parse_args()
    values = [args.lr, args.ridge_alpha, args.lasso_alpha]
    if not np.isfinite(values).all() or min(values) <= 0 or min(
            args.epochs, args.boost_iterations, args.forest_trees) < 1:
        parser.error("Learning rate, regularization strengths and iteration counts must be positive")
    seeds = list(dict.fromkeys(args.seeds))
    names = list(dict.fromkeys(args.models))
    market = load_data(args.data_dir)
    split = int(.8 * market["days"])
    training, testing = np.arange(split), np.arange(split, market["days"])
    print(f"Same chronological split for every model: {len(training)} training / {len(testing)} testing days")
    print("Price lags: 1,2,3,7; terminal value OFF; continuous battery carryover.")
    print("Fixed initial settings, without holdout hyperparameter tuning.", flush=True)
    oracle = solve(market["price"][testing + 7].ravel(), eta=args.eta)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.csv").unlink(missing_ok=True)
    runs, all_actions = [], []
    for name in names:
        for seed in seeds:
            print(f"\n{name}, seed {seed}", flush=True)
            start = perf_counter()
            settings, convergence_warnings, rows = {}, 0, []
            try:
                predict, settings, convergence_warnings = fit_predictor(name, market, training, seed, args)
                fit_seconds = perf_counter() - start
                scheduler = ComparisonScheduler(predict, args.eta)
                result, rows = evaluate_week(scheduler, market, testing, args.eta)
            except Exception as error:
                fit_seconds = perf_counter() - start
                result = dict(status="failed", revenue=np.nan, seconds=np.nan,
                              error=f"{type(error).__name__}: {error}")
            upper = oracle["revenue_upper_bound"]
            if upper is not None and result["revenue"] > upper + 1e-5:
                raise ValueError("Revenue exceeds matched oracle bound")
            errors = np.array([r["predicted_price"] - r["actual_price"] for r in rows])
            passed, certified = result["status"] == "passed", oracle["certified_optimal"]
            runs.append(dict(
                model=name, seed=seed, eta=args.eta, terminal_value_enabled=False,
                training_days=len(training), testing_days=len(testing), **result,
                oracle_revenue=oracle["revenue"], oracle_certified=certified,
                oracle_upper_bound=upper,
                oracle_capture_pct=100*result["revenue"]/oracle["revenue"]
                    if passed and certified and oracle["revenue"] > 0 else np.nan,
                regret=oracle["revenue"]-result["revenue"] if passed and certified else np.nan,
                price_mae=float(np.abs(errors).mean()) if passed else np.nan,
                price_mse=float((errors**2).mean()) if passed else np.nan,
                fit_seconds=fit_seconds, convergence_warnings=convergence_warnings,
                settings=json.dumps(settings, sort_keys=True), sklearn_version=sklearn.__version__,
            ))
            for t, row in enumerate(rows):
                row.update(model=name, seed=seed, eta=args.eta,
                           oracle_action_mwh=oracle["schedule"][t, 0],
                           oracle_energy_after_mwh=oracle["energy"][t + 1])
            all_actions.extend(rows)
            pd.DataFrame(runs).to_csv(args.output / "runs.csv", index=False)
            pd.DataFrame(all_actions).to_csv(args.output / "actions.csv", index=False)
            print(f"  {result['status']}: revenue={result['revenue']:.2f}; {result['error']}", flush=True)
    summary = comparison_table(pd.DataFrame(runs))
    summary.to_csv(args.output / "comparison.csv", index=False)
    print("\nChronological holdout comparison (ranked by actual revenue):")
    print(summary.round(2).to_string(index=False))
    print("\nSaved comparison.csv, runs.csv and actions.csv to", args.output)


if __name__ == "__main__":
    main()
