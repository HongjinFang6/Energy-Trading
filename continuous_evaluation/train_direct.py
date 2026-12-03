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
    maxiter=30,
    tol=0.01,
    use_lookahead=True,
    use_price_direction=False,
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
                use_price_direction=use_price_direction,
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
        0.0,   # Bias
        -1.0,  # Relative forecast load
        -0.5,  # Relative historical price
        0.0,   # First sine
        0.0,   # First cosine
        0.0,   # Second sine
        0.0,   # Second cosine
        0.0,   # Future upside
        0.0,   # Future downside
        -0.5,  # Stored energy
    ])

    parameter_bounds = (
        [(-3.0, 3.0)] * 9
        + [(-3.0, 0.0)]
    )

    if use_price_direction:
        # Insert the direction weight immediately before stored energy.
        theta_initial = np.insert(theta_initial, -1, 0.0)
        parameter_bounds.insert(-1, (-3.0, 3.0))

    if not use_lookahead:
        parameter_bounds[7] = (0.0, 0.0)
        parameter_bounds[8] = (0.0, 0.0)

    result = differential_evolution(
        objective,
        bounds=parameter_bounds,
        maxiter=maxiter,
        popsize=6,
        tol=tol,
        rng=np.random.default_rng(seed),
        polish=False,
        x0=theta_initial,
        disp=True,
    )

    print("Generations:", result.nit)
    print("Objective evaluations:", result.nfev)
    print("Termination:", result.message)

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
        "--tol",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("direct_results"),
    )

    parser.add_argument("--use-price-direction", action="store_true")

    args = parser.parse_args()

    feature_version = (
        "lookahead_4h_direction_v1"
        if args.use_price_direction
        else "lookahead_4h_v1"
    )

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
            tol=args.tol,
            use_lookahead=True,
            use_price_direction=args.use_price_direction,
        )

        fit_seconds = perf_counter() - started

        np.savez(
            args.output / f"theta_seed_{seed}.npz",
            theta=theta,
            eta=args.eta,
            seed=seed,
            training_days=len(training_days),
            use_price_direction=args.use_price_direction,
            feature_version=feature_version,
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
            "use_price_direction": args.use_price_direction,
            "feature_version": feature_version,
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
