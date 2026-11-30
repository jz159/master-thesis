# Purpose:
#  Calibrate the Heston model to six synthetic option datasets generated from July 13, 2026 market inputs.
#  Evaluate parameter recovery accuracy by comparing estimated Heston parameters with their known true values.

# Method:
#   Perform least-squares calibration using COS pricing (N=256, L=12) with 15 LHS initial guesses per scenario.
#   Calculate absolute relative parameter errors and summarize mean recovery errors and best-loss calibration results.

# Output:
#   results/synetic_results/all_guess_recovery.csv
#   results/synetic_results/parameter_recovery_summary.csv
#   results/synetic_results/best_loss_recovery_summary.csv
#   results/synetic_results/heston_synthetic_01_guess_recovery.csv
#   ...
#   results/synetic_results/heston_synthetic_06_guess_recovery.csv

# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd

from calibration.least_square import calibrate_heston_lsq
from data_preparing.load_data import (
    load_synthetic_option_data_csv,
    load_heston_params_csv,
)
from pricers.COS import price_dataframe_cos


PARAMETER_NAMES = ["v0", "kappa", "theta", "sigma", "rho"]
CALIBRATION_ORDER = ["kappa", "theta", "sigma", "rho", "v0"]

SCENARIO_LABELS = {
    "01": "Escobar and Gschnaidtner (2016) - Average Case",
    "02": "Dempster and Hong (2000) I",
    "03": "Schoutens et al. (2004)",
    "04": "Aït-Sahalia and Kimmel (2007)",
    "05": "Heston (1993)",
    "06": "Escobar and Gschnaidtner (2016) - Extreme Case",
}

HIGH_LOSS_THRESHOLD = 1e-8  # Diagnostic： not a recovery-success criterion.

ERROR_COLUMNS = [f"{p}_error_percent" for p in PARAMETER_NAMES]
TABLE_COLUMNS = ["scenario", "Parameter_Configuration"] + ERROR_COLUMNS
SUMMARY_COLUMNS = TABLE_COLUMNS + ["total_error_percent"]


def absolute_relative_error_percent(estimated, true_value):
    return abs(estimated - true_value) / abs(true_value) * 100.0


def successful_rows(df):
    """Only finite-loss, optimizer-successful runs are used in summaries."""
    return df.loc[df["success"].fillna(False) & np.isfinite(pd.to_numeric(df["loss"], errors="coerce"))].copy()


def run_one_scenario(data_path, initial_guesses, results_dir):
    """
    Calibrate one synthetic Heston scenario using multiple initial guesses.
    Save individual calibration results and summarize mean and best-loss
    parameter recovery errors.
    """
    scenario = data_path.stem.removeprefix("heston_synthetic_")
    label = SCENARIO_LABELS[scenario]

    df = load_synthetic_option_data_csv(data_path).reset_index(drop=True)
    true_values = {p: float(df[f"true_{p}"].iloc[0]) for p in PARAMETER_NAMES}

    runs = []

    for idx, item in enumerate(initial_guesses, start=1):
        guess_name = item["name"]

        x0 = np.array(
            [getattr(item["params"], p) for p in CALIBRATION_ORDER],
            dtype=float
        )

        print(f"{scenario} ({label}): {idx}/{len(initial_guesses)} - {guess_name}")

        # Run Heston calibration
        result = calibrate_heston_lsq(df, x0, price_dataframe_cos,"COS_N256_L12", {"N": 256, "L": 12})

        run = {
            "scenario": scenario,
            "Parameter_Configuration": label,
            "initial_guess": guess_name,
            "success": bool(result["success"]),
            "loss": float(result["loss"]),
            "message": str(result.get("message", "")),
            "nfev": int(result["nfev"]),
        }

        # Calculate parameter recovery errors
        for p in PARAMETER_NAMES:
            estimate = float(result[p])
            run[f"true_{p}"] = true_values[p]
            run[f"estimated_{p}"] = estimate
            run[f"{p}_error_percent"] = absolute_relative_error_percent(estimate, true_values[p])

        errors = [run[f"{p}_error_percent"] for p in PARAMETER_NAMES]
        run["total_error_percent"] = float(np.sum(errors))

        runs.append(run)

    run_df = pd.DataFrame(runs)
    run_df = run_df.sort_values(["success", "loss"],ascending=[False, True],kind="stable")
    run_df.to_csv(results_dir / f"heston_synthetic_{scenario}_guess_recovery.csv",
        index=False, encoding="utf-8-sig", float_format="%.15g")

    # Summarize mean recovery errors and select the best-loss run
    valid = successful_rows(run_df)
    mean_row = {
        "scenario": scenario,
        "Parameter_Configuration": label,
        "n_runs": len(run_df),
        "n_successful": len(valid),
    }
    best_row = {
        "scenario": scenario,
        "Parameter_Configuration": label,
        "n_runs": len(run_df),
        "n_successful": len(valid),
    }

    for col in ERROR_COLUMNS + ["total_error_percent"]:
        mean_row[col] = valid[col].mean()

    best = valid.sort_values("loss", kind="stable").iloc[0]

    best_row["best_initial_guess"] = best["initial_guess"]
    best_row["best_loss"] = best["loss"]

    for col in ERROR_COLUMNS + ["total_error_percent"]:
        best_row[col] = best[col]

    return run_df, mean_row, best_row


def with_overall_mean(rows, include_best=False):
    df = pd.DataFrame(rows)
    overall = {
        "scenario": "OVERALL_MEAN",
        "Parameter_Configuration": "Overall Mean",
        "n_runs": int(df["n_runs"].sum()),
        "n_successful": int(df["n_successful"].sum()),
    }
    # Equal scenario weighting: mean of six scenario-specific statistics.
    for col in ERROR_COLUMNS + ["total_error_percent"]:
        overall[col] = df[col].mean()
    if include_best:
        overall["best_initial_guess"] = pd.NA
        overall["best_loss"] = np.nan  # no single "best loss" for six scenarios

    result = pd.concat([df, pd.DataFrame([overall])], ignore_index=True)

    if include_best:
        cols = (
            ["scenario", "Parameter_Configuration", "best_initial_guess",
             "best_loss"] + ERROR_COLUMNS +
            ["total_error_percent", "n_runs", "n_successful"]
        )
    else:
        cols = SUMMARY_COLUMNS + ["n_runs", "n_successful"]

    return result[cols]


def main():
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data" / "synetic_data_26.7.13"
    guesses_path = (base_dir / "data" / "initial_guesses" / "initial_guesses_lhs_15.csv")
    results_dir = base_dir / "results" / "synetic_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load synthetic datasets and initial guesses
    input_files = [data_dir / f"heston_synthetic_{scenario}.csv" for scenario in SCENARIO_LABELS]

    guesses = load_heston_params_csv(guesses_path)
    print(f"Loaded {len(guesses)} initial guesses.")

    # Run calibration for all scenarios
    all_runs, mean_rows, best_rows = [], [], []
    for path in input_files:
        runs, mean_row, best_row = run_one_scenario(
            path, guesses, results_dir
        )
        all_runs.append(runs)
        mean_rows.append(mean_row)
        best_rows.append(best_row)

    # Save individual calibration results
    full = pd.concat(all_runs, ignore_index=True)

    # Count high-loss calibration runs
    high_loss = np.isfinite(full["loss"]) & (full["loss"] > HIGH_LOSS_THRESHOLD)
    print(f"HIGH-LOSS RUNS (finite loss > {HIGH_LOSS_THRESHOLD:.0e}; terminal report only)")
    print(f"OVERALL: {high_loss.sum()}/{len(full)} high-loss runs")

    full.to_csv(results_dir / "all_guess_recovery.csv",index=False, encoding="utf-8-sig", float_format="%.15g")

    mean_summary = with_overall_mean(mean_rows, include_best=False)
    best_summary = with_overall_mean(best_rows, include_best=True)

    mean_summary.to_csv(
        results_dir / "parameter_recovery_summary.csv",
        index=False, encoding="utf-8-sig", float_format="%.15g"
    )
    best_summary.to_csv(
        results_dir / "best_loss_recovery_summary.csv",
        index=False, encoding="utf-8-sig", float_format="%.15g"
    )

    print("\nMEAN PARAMETER RECOVERY ERRORS (%)")
    print(mean_summary.to_string(index=False))
    print("\nBEST-LOSS PARAMETER RECOVERY ERRORS (%)")
    print(best_summary.to_string(index=False))
    print(f"\nSaved results to: {results_dir}")


if __name__ == "__main__":
    main()
