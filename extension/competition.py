"""
Purpose:
    Compare the calibration efficiency of three Heston pricing methods (COS, FFT and Original Heston)
    using call option market data from July 13, 2026.

Output path: results/extension/competition/
    market_pricer_comparison_3_guesses.csv
    calibration_efficiency_summary.csv
    calibration_time_by_guess.csv
    calibration_loss_by_guess.csv
"""

import numpy as np
import pandas as pd

from pathlib import Path
from calibration.least_square import calibrate_heston_lsq
from data_preparing.load_data import load_option_data_csv, load_heston_params_csv
from pricers.COS import price_dataframe_cos
from pricers.FFT import price_dataframe_fft
from pricers.original_heston_little import price_dataframe_heston


SELECTED_GUESSES = ["guess_15", "guess_4", "guess_8"]


def params_to_array(params):
    return np.array([params.kappa, params.theta, params.sigma, params.rho, params.v0],dtype=float)


def build_pricers():
    """
    Calibration efficiency comparison among the 3 fourier-based pricing method
    """
    pricers = []
    for N in [64, 96, 128, 256]:
        pricers.append(
            {"name": f"COS_N{N}",
             "label": f"COS, N={N}",
             "method": "COS", "N": N, "U": None,
             "function": price_dataframe_cos,
             "kwargs": {"N": N, "L": 12}}
        )
    for N in [2048, 4096, 8192, 16384]:
        pricers.append(
            {"name": f"FFT_N{N}",
             "label": f"FFT, N={N}",
             "method": "FFT", "N": N, "U": None,
             "function": price_dataframe_fft,
             "kwargs": {"alpha": 0.75, "N": N, "eta": 0.125}}
        )
    for U in [200, 400, 800, 1200]:
        pricers.append(
            {"name": f"Original_Heston_U{U}",
             "label": f"Original Heston, U={U}",
             "method": "Original", "N": None, "U": U,
             "function": price_dataframe_heston,
             "kwargs": {"U": float(U), "eps": 1e-8, "quad_limit": 300, "epsabs": 1e-8, "epsrel": 1e-8}}
        )
    return pricers


def create_summary_tables(calibration_results, pricers, selected_guesses):
    pricer_labels = [p["label"] for p in pricers]
    guess_count = len(selected_guesses)

    summary_rows = []
    time_rows = []
    loss_rows = []

    for label in pricer_labels:
        pricer_results = calibration_results.loc[calibration_results["Pricing Method"] == label]
        results_by_guess = pricer_results.set_index("initial_guess")

        mean_time = pricer_results["time_seconds"].mean()
        mean_loss = pricer_results["loss"].mean()
        mean_nfev = pricer_results["nfev"].mean()

        success_count = ( f"{pricer_results['success'].sum()} of {guess_count}")

        summary_rows.append({"Pricing Method": label, "Mean Time (s)": mean_time, "Mean Loss": mean_loss,
                             "Mean NFEV": mean_nfev, "Success Count": success_count})

        time_row = {"Pricing Method": label}
        loss_row = {"Pricing Method": label}

        for guess in selected_guesses:
            guess_result = results_by_guess.loc[guess]

            time_row[f"{guess} Time (s)"] = guess_result ["time_seconds"]
            loss_row[f"{guess} Loss"] = guess_result ["loss"]

        time_row["Mean Time (s)"] = mean_time
        loss_row["Mean Loss"] = mean_loss

        time_row["Success Count"] = success_count
        loss_row["Success Count"] = success_count

        time_rows.append(time_row)
        loss_rows.append(loss_row)

    return pd.DataFrame(summary_rows), pd.DataFrame(time_rows), pd.DataFrame(loss_rows)


def save_tables(rows, pricers, selected_names, results_dir):
    raw = pd.DataFrame(rows)
    raw.to_csv(results_dir / "market_pricer_comparison_3_guesses.csv", index=False, encoding="utf-8-sig", float_format="%.16g")

    if len(raw) != len(pricers) * len(selected_names): # Calibration runs not complete yet
        return

    # Calibration runs complete, generate summary table
    overall, times, losses = create_summary_tables(raw, pricers, selected_names)

    outputs = [
        ("calibration_efficiency_summary.csv", overall),
        ("calibration_time_by_guess.csv", times),
        ("calibration_loss_by_guess.csv", losses),
    ]

    for filename, table in outputs:
        table.to_csv(results_dir / filename, index=False, encoding="utf-8-sig", float_format="%.16g")
        print(f'{filename}:')
        print(f"saves to: {results_dir / filename}")

    # print("\n" + "=" * 80)
    # print("TABLE 1: OVERALL CALIBRATION EFFICIENCY")
    # print("\nTABLE 2: CALIBRATION TIME BY INITIAL GUESS")
    # print("\nTABLE 3: CALIBRATION LOSS BY INITIAL GUESS")
    # print("=" * 80)
    #
    # for filename, _ in outputs:
    #     print(f"csv saves to: {results_dir / filename}")


def main():
    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / "data" / "26.7.13-call-market.csv"
    initial_guess_path = base_dir / "data" / "initial_guesses" / "initial_guesses_lhs_15.csv"
    results_dir = base_dir / "results" / "extension" / "competition"
    results_dir.mkdir(parents=True, exist_ok=True)

    df = load_option_data_csv(data_path)
    df = df[df["Type"].str.lower() == "call"].copy().reset_index(drop=True)
    print(f"Number of call options: {len(df)}")

    initial_guesses = load_heston_params_csv(initial_guess_path)
    guess_lookup = {str(item["name"]).strip(): params_to_array(item["params"]) for item in initial_guesses}

    print("Selected initial guesses:")
    for name in SELECTED_GUESSES:
        print(f"    {name} | x0 = {guess_lookup[name]}")

    pricers = build_pricers()
    total = len(SELECTED_GUESSES) * len(pricers)
    rows = []
    print(f"\nHESTON CALIBRATION COMPARISON: ALL {total} RUNS")
    print(f"DATASET: {data_path.name}")
    print(f"INITIAL GUESSES: {SELECTED_GUESSES}\n")

    for guess_name in SELECTED_GUESSES:
        # print("="*10 + f"\n{guess_name}" + "="*10 + "\n")
        print(f"{'='*20+' '}{guess_name}{' '+'=' * 20}\n")
        x0 = guess_lookup[guess_name]
        for pricer in pricers:
            run_index = len(rows) + 1
            print(f"START [{run_index}/{total}]"
                  f"\nPricer: {pricer['name']}"
                  f"\nSettings: {pricer['kwargs']}", flush=True)

            row = {"dataset": data_path.stem, "initial_guess": guess_name, "x0_kappa": x0[0], "x0_theta": x0[1],
                   "x0_sigma": x0[2], "x0_rho": x0[3], "x0_v0": x0[4], "pricer": pricer["name"],
                   "Pricing Method": pricer["label"], "method": pricer["method"], "N": pricer["N"], "U": pricer["U"],
                   "pricer_settings": repr(pricer["kwargs"])}
            calibration = calibrate_heston_lsq(df, x0.copy(), pricer["function"], pricer["name"], price_kwargs=pricer["kwargs"])

            row.update({key: calibration[key] for key in ["success", "status", "message", "kappa", "theta", "sigma",
                                                          "rho", "v0", "loss", "feller", "feller_feasible", "nfev",
                                                          "time_seconds"]})
            print(f"==> DONE {guess_name} | {pricer['name']} | " 
                  f"loss={row['loss']:.12g} | " 
                  f"time={row['time_seconds']:.2f}s | "
                  f"nfev={row['nfev']} | success={row['success']}", flush=True)
            print(f"==> status={row['status']} | message={row['message']}\n", flush=True)

            # Save calibration results
            rows.append(row)
            save_tables(rows, pricers, SELECTED_GUESSES, results_dir)

    print(f"Total calibration runs: {len(rows)}")


if __name__ == "__main__":
    main()