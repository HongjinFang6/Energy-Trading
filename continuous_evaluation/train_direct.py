import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from scipy.optimize import differential_evolution

from battery import solve
from evaluate import load_data, day_inputs, evaluate_week
from direct_policy import DirectScheduler, market_features

def fit_direct_policy(
    market,
    training_days,
    eta,
    seed,
    maxiter,
):
    cached_features = []

    for index in training_days:
        inputs = day_inputs(
            market,
            index,
            energy=5.0,
            days_remaining=0,
        )

        cached_features.append(
            market_features(
                inputs[5],
                inputs[8],
            )
        )

    actual_prices = market["price"][training_days + 7]

    def objective(theta):
        scheduler = DirectScheduler(theta, eta)

        energy = 5.0
        total_revenue = 0.0

        for features, actual in zip(
            cached_features,
            actual_prices,
        ):
            actions = scheduler.schedule_from_features(
                features,
                energy,
            ).ravel()

            total_revenue += float(
                -actual @ actions
            )

            changes = (
                eta * np.maximum(actions, 0.0)
                + np.minimum(actions, 0.0) / eta
            )

            energy += float(changes.sum())

            # Remove only floating-point boundary drift.
            energy = float(np.clip(energy, 0.0, 5.0))

        return -total_revenue / len(training_days)

    theta_initial = np.array([
        0.0,
        -1.0,
        -0.5,
        0.0,
        0.0,
        -0.5,
    ])

    result = differential_evolution(
        objective,
        bounds=[
            (-3.0, 3.0),  # Bias
            (-3.0, 3.0),  # Forecast load
            (-3.0, 3.0),  # Historical price
            (-3.0, 3.0),  # Hour sine
            (-3.0, 3.0),  # Hour cosine
            (-3.0, 0.0),  # Stored-energy feedback
        ],
        maxiter=maxiter,
        popsize=6,
        rng=np.random.default_rng(seed),
        polish=False,
        x0=theta_initial,
        disp=True,
    )

    print(result.message)

    if not np.isfinite(result.fun):
        raise RuntimeError("Training produced a nonfinite objective.")

    return result.x.copy(), -result.fun

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
    )

    parser.add_argument(
        "--eta",
        type=float,
        choices=[1.0, 0.95],
        default=1.0,
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42],
    )

    parser.add_argument(
        "--maxiter",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("direct_results"),
    )

    args = parser.parse_args()

    if args.maxiter < 1:
        parser.error("maxiter must be positive.")

    market = load_data(args.data_dir)

    split = int(0.8 * market["days"])

    training_days = np.arange(split)
    testing_days = np.arange(
        split,
        market["days"],
    )

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    oracle = solve(
        market["price"][testing_days + 7].ravel(),
        eta=args.eta,
    )

    records = []
    action_records = []

    for seed in dict.fromkeys(args.seeds):
        started = perf_counter()

        theta, training_daily_revenue = fit_direct_policy(
            market,
            training_days,
            args.eta,
            seed,
            args.maxiter,
        )

        fit_seconds = perf_counter() - started

        np.savez(
            args.output / f"theta_seed_{seed}.npz",
            theta=theta,
            eta=args.eta,
            seed=seed,
            training_days=len(training_days),
        )

        scheduler = DirectScheduler(theta, args.eta)

        result, rows = evaluate_week(
            scheduler,
            market,
            testing_days,
            args.eta,
        )

        upper = oracle["revenue_upper_bound"]

        if (
            upper is not None
            and result["status"] == "passed"
            and result["revenue"] > upper + 1e-5
        ):
            raise ValueError("Revenue exceeds the matched oracle bound.")

        certified = oracle["certified_optimal"]

        capture = (
            100 * result["revenue"] / oracle["revenue"]
            if (
                result["status"] == "passed"
                and certified
                and oracle["revenue"] > 0
            )
            else np.nan
        )

        records.append({
            "model": "DirectPolicy",
            "seed": seed,
            "eta": args.eta,
            "training_days": len(training_days),
            "testing_days": len(testing_days),
            "training_mean_daily_revenue": training_daily_revenue,
            "fit_seconds": fit_seconds,
            "oracle_revenue": oracle["revenue"],
            "oracle_certified": certified,
            "oracle_capture_pct": capture,
            **result,
        })

        for row in rows:
            row.update(
                model="DirectPolicy",
                seed=seed,
                eta=args.eta,
            )

        action_records.extend(rows)

        pd.DataFrame(records).to_csv(
            args.output / "runs.csv",
            index=False,
        )

        pd.DataFrame(action_records).to_csv(
            args.output / "actions.csv",
            index=False,
        )

        print(
            f"Seed {seed}: "
            f"{result['status']}, "
            f"revenue = ${result['revenue']:,.2f}"
        )


if __name__ == "__main__":
    main()
