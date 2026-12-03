import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import load_data, evaluate_week
from direct_policy import DirectScheduler
from train_direct import fit_direct_policy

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
        default=[42, 77, 123],
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("direct_validation"),
    )

    parser.add_argument(
        "--fold",
        choices=["earlier", "later"],
        default="later",
    )

    parser.add_argument(
        "--compare-price-direction",
        action="store_true",
        help="Compare the four-hour policy with and without price direction.",
    )

    args = parser.parse_args()

    seeds = list(dict.fromkeys(args.seeds))

    market = load_data(args.data_dir)

    # Reserve the group's final 74-day comparison period.
    outer_end = int(0.8 * market["days"])

    # For this dataset: 292 - 233 = 59 validation days.
    validation_length = (
        outer_end - int(0.8 * outer_end)
    )

    if args.fold == "earlier":
        development_end = outer_end - validation_length
    else:
        development_end = outer_end

    fitting_end = development_end - validation_length

    fitting_days = np.arange(
        fitting_end
    )

    validation_days = np.arange(
        fitting_end,
        development_end,
    )

    print("Fold:", args.fold)

    print(
        "Fitting indices:",
        0,
        "to",
        fitting_end - 1,
    )

    print(
        "Validation indices:",
        fitting_end,
        "to",
        development_end - 1,
    )

    print(
        "Final comparison period is not evaluated:",
        outer_end,
        "to",
        market["days"] - 1,
    )

    configurations = [
        {
            "name": "baseline",
            "use_lookahead": False,
            "maxiter": 100,
            "tol": 0.01,
        },
        {
            "name": "lookahead_4h",
            "use_lookahead": True,
            "maxiter": 100,
            "tol": 0.01,
        },
    ]

    if args.compare_price_direction:
        configurations = [
            {
                "name": "lookahead_4h",
                "use_lookahead": True,
                "use_price_direction": False,
                "maxiter": 100,
                "tol": 0.01,
            },
            {
                "name": "lookahead_4h_direction",
                "use_lookahead": True,
                "use_price_direction": True,
                "maxiter": 100,
                "tol": 0.01,
            },
        ]

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []

    for configuration in configurations:
        for seed in seeds:

            print(
                "\nConfiguration:",
                configuration["name"],
                "Seed:",
                seed,
            )

            theta, training_daily_revenue = (
                fit_direct_policy(
                    market,
                    fitting_days,
                    args.eta,
                    seed,
                    configuration["maxiter"],
                    tol=configuration["tol"],
                    use_lookahead=configuration["use_lookahead"],
                    use_price_direction=configuration.get("use_price_direction", False),
                )
            )

            name = configuration["name"]

            np.savez(
                args.output / f"theta_{name}_seed_{seed}.npz",
                theta=theta,
                eta=args.eta,
            )

            scheduler = DirectScheduler(
                theta,
                args.eta,
            )

            result, rows = evaluate_week(
                scheduler,
                market,
                validation_days,
                args.eta,
            )

            pd.DataFrame(rows).to_csv(
                args.output / f"actions_{name}_seed_{seed}.csv",
                index=False,
            )

            records.append({
                "configuration": configuration["name"],
                "seed": seed,
                "eta": args.eta,
                "maxiter": configuration["maxiter"],
                "tol": configuration["tol"],
                "fitting_days": len(fitting_days),
                "validation_days": len(validation_days),
                "training_mean_daily_revenue":
                    training_daily_revenue,
                **result,
                "fold": args.fold,
                "use_lookahead": configuration["use_lookahead"],
            })

            pd.DataFrame(records).to_csv(
                args.output / "validation_runs.csv",
                index=False,
            )

            print(
                "Validation status:",
                result["status"],
            )

            print(
                "Validation revenue:",
                result["revenue"],
            )

    runs = pd.DataFrame(records)

    summaries = []

    for name, group in runs.groupby("configuration"):
        eligible = (
            len(group) == len(seeds)
            and group["status"].eq("passed").all()
        )

        summaries.append({
            "configuration": name,
            "eligible": eligible,
            "maxiter": int(group["maxiter"].iloc[0]),
            "tol": float(group["tol"].iloc[0]),
            "mean_validation_revenue":
                group["revenue"].mean()
                if eligible else np.nan,
            "std_validation_revenue":
                group["revenue"].std()
                if eligible else np.nan,
        })

    summary = pd.DataFrame(summaries)

    summary = summary.sort_values(
        ["eligible", "mean_validation_revenue"],
        ascending=[False, False],
    )

    summary.to_csv(
        args.output / "validation_summary.csv",
        index=False,
    )

    print("\nValidation comparison:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()