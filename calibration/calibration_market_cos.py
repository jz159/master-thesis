"""
This script calibrate the Heston model using call option market data from July 13, 2026, with 15 LHS initial guesses.
Evaluate the best parameter set on two trading dates: July 13 (in-sample) and July 14 (out-of-sample).

Output path:
    results/market_cos/market_cos_results.csv
    results/market_cos/figures/

The calibrated Heston parameters are used for both in-sample and out-of-sample IV fit evaluations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from calibration.least_square import (calibrate_heston_lsq, create_heston_params_obj)
from data_preparing.load_data import (load_option_data_csv, load_heston_params_csv)
from pricers.COS import price_dataframe_cos
from iv.calculate_iv import implied_vol


def params_to_array(params):
    return np.array([params.kappa, params.theta, params.sigma, params.rho, params.v0], dtype=float)


def calculate_model_iv(df, params, evaluation_name):
    result = df.reset_index(drop=True).copy()
    result["Model_Price"] = np.asarray(price_dataframe_cos(result, params, N=256, L=12),dtype=float)
    model_ivs = []

    for row in result.itertuples(index=False):
        iv = implied_vol(float(row.S0), float(row.Strike), float(row.T), float(row.r), float(row.q),
                         target_price=float(row.Model_Price), option_type=str(row.Type).lower())
        model_ivs.append(iv)
    result["Model_IV"] = model_ivs
    result["Evaluation"] = evaluation_name
    return result


# Plot IV fit for every exact expiry
def plot_iv_by_maturity(fit_df, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation_name = fit_df["Evaluation"].iloc[0]

    for expiry, expiry_df in fit_df.groupby("ExpDate"):
        plot_df = expiry_df.dropna(subset=["IV_Web", "Model_IV"]).sort_values("Strike")

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(plot_df["Strike"], plot_df["IV_Web"],marker="o", label="Market IV")

        ax.plot(plot_df["Strike"], plot_df["Model_IV"],marker="x", label="Heston IV")

        ax.set_xlabel("Strike")
        ax.set_ylabel("Implied volatility")
        ax.set_title(f"{evaluation_name}\nExpiry = {expiry}")

        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()

        expiry_text = pd.to_datetime(expiry).strftime("%Y-%m-%d")

        fig.savefig(output_dir / f"iv_fit_{expiry_text}.png", dpi=200)
        plt.close(fig)

def plot_iv_surfaces_3d(fit_df, output_dir):
    import matplotlib.tri as mtri
    from matplotlib.colors import Normalize
    from matplotlib.ticker import PercentFormatter

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluation_name = str(fit_df["Evaluation"].iloc[0])
    columns = ["Strike", "T", "Model_IV", "IV_Web"]
    df = (fit_df[columns] .apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna())
    df = df.loc[(df["Strike"] > 0) & (df["T"] > 0) & (df["Model_IV"] > 0) & (df["IV_Web"] > 0)]

    # Combine duplicate coordinates, if any.
    df = (df.groupby(["Strike", "T"], as_index=False)[["Model_IV", "IV_Web"]] .mean().sort_values(["T", "Strike"]))
    strike = df["Strike"].to_numpy()
    maturity = df["T"].to_numpy()

    # Normalize coordinates only when constructing the mesh.
    # The plotted axes retain the original Strike and T values.
    coordinates = np.column_stack([(strike - strike.min()) / np.ptp(strike), (maturity - maturity.min()) / np.ptp(maturity)])

    mesh = mtri.Triangulation(coordinates[:, 0], coordinates[:, 1])
    triangulation = mtri.Triangulation(strike, maturity, triangles=mesh.triangles)

    # Shared IV limits and color scale for this day's two figures.
    iv_values = df[["Model_IV", "IV_Web"]].to_numpy()
    iv_min = float(iv_values.min())
    iv_max = float(iv_values.max())
    padding = max(0.05 * (iv_max - iv_min), 0.001)

    z_min = max(0.0, iv_min - padding)
    z_max = iv_max + padding
    norm = Normalize(vmin=z_min, vmax=z_max)

    specifications = [("IV_Web", "Market IV"), ("Model_IV", "Heston IV")]

    fig = plt.figure(figsize=(16, 7))

    for position, (column, label) in enumerate(specifications, start=1):
        ax = fig.add_subplot(1, 2, position, projection="3d")

        ax.plot_trisurf(triangulation, df[column].to_numpy(), cmap="Greys", norm=norm, edgecolor="0.45",
            linewidth=0.25, antialiased=True, shade=False, alpha=0.95)

        ax.scatter(strike, maturity, df[column].to_numpy(), color="black", s=5, alpha=0.5)

        ax.set_xlabel("Strike K", labelpad=10)
        ax.set_ylabel("Time to maturity T (years)", labelpad=10)
        ax.set_zlabel("Implied volatility", labelpad=10)

        # Identical axis limits for the two panels.
        ax.set_xlim(strike.min(), strike.max())
        ax.set_ylim(maturity.min(), maturity.max())
        ax.set_zlim(z_min, z_max)

        ax.zaxis.set_major_formatter(PercentFormatter(xmax=1))

        ax.set_title(label, pad=15)
        ax.view_init(elev=25, azim=-125)

   # fig.suptitle(evaluation_name, fontsize=16, y=0.97)

    fig.subplots_adjust(left=0.02, right=0.94, bottom=0.10, top=0.87, wspace=0.18)
    fig.savefig(output_dir / "iv_surfaces_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# Main
def main():
    base_dir = (Path(__file__).resolve().parent .parent)
    data_dir = (base_dir / "data")
    results_dir = (base_dir / "results"/"market_cos")
    results_dir.mkdir(parents=True, exist_ok=True)

    # Input files
    data_13_path = (data_dir / "26.7.13-call-market.csv")
    data_14_path = (data_dir / "26.7.14-call-market.csv")
    initial_guess_path = (data_dir /"initial_guesses"/ "initial_guesses_lhs_15.csv")

    # Calibration output
    calibration_result_path = (results_dir / "market_cos_results.csv")

    # Load market data
    df_13 = load_option_data_csv(data_13_path)
    df_14 = load_option_data_csv(data_14_path)
    df_13 = (df_13[df_13["Type"] .str.lower() == "call"] .reset_index(drop=True).copy())
    df_14 = (df_14[df_14["Type"] .str.lower() == "call"] .reset_index(drop=True).copy())

    # Load initial guesses
    initial_guesses = (load_heston_params_csv(initial_guess_path))
    print("Number of 7.13 options:", len(df_13))
    print("Number of 7.13 maturities:", df_13["T"] .round(8).nunique())
    print("Number of 7.14 options:", len(df_14))
    print("Number of 7.14 maturities:", df_14["T"] .round(8).nunique())
    print("Number of initial guesses:", len(initial_guesses))

    #  Calibrate only on 7.13
    rows = []
    for number, item in enumerate(initial_guesses, start=1):
        guess_name = item["name"]
        x0 = params_to_array(item["params"])
        print(f"\nRunning calibration {number}/{len(initial_guesses)}: {guess_name}")

        calibration = calibrate_heston_lsq(df=df_13, x0=x0, price_function=(price_dataframe_cos),
                    pricer_name="COS_N256", price_kwargs={ "N": 256, "L": 12, }, max_nfev=300)
        row = { "dataset": data_13_path.stem, "initial_guess": guess_name, "pricer": calibration["pricer"],
                "success": bool(calibration["success"]), "message": str(calibration["message"]), "kappa":
                    calibration["kappa"], "theta": calibration["theta"], "sigma": calibration["sigma"], "rho":
                    calibration["rho"], "v0": calibration["v0"], "loss": calibration["loss"], "feller":
                    calibration["feller"], "feller_feasible": calibration["feller_feasible"], "nfev":
                    calibration["nfev"], "time_seconds": calibration["time_seconds"], }
        rows.append(row)


    # Rank calibration results
    summary = pd.DataFrame(rows)
    successful_mask = (summary["success"].fillna(False) & np.isfinite(summary["loss"]))
    summary["loss_rank"] = np.nan
    summary.loc[successful_mask, "loss_rank"] = (summary.loc[successful_mask, "loss"] .rank(method="first", ascending=True))
    summary = (summary .sort_values(by=["success", "loss"], ascending=[False, True], na_position="last",).reset_index(drop=True))
    summary.to_csv(calibration_result_path, index=False)
    successful = (summary[summary["success"].fillna(False) & np.isfinite(summary["loss"])] .copy())

    # Minimum-loss calibration
    best_result = (successful.nsmallest(1,"loss").iloc[0])
    best_parameter_array = np.array([best_result["kappa"], best_result["theta"], best_result["sigma"],best_result["rho"], best_result["v0"]], dtype=float)
    best_params = create_heston_params_obj(best_parameter_array)

    # Evaluate and plot IV fits
    def run_iv_evaluation(df, evaluation_name, figure_dir):
        fit_df = calculate_model_iv(df, best_params, evaluation_name)

        plot_iv_by_maturity(fit_df, figure_dir)
        plot_iv_surfaces_3d(fit_df, figure_dir / "surfaces_3d")

    # 7.13 In-sample
    run_iv_evaluation(df_13,"7.13 in-sample",results_dir / "figures" / "7_13_in_sample")

    # 7.14 Out-of-sample
    run_iv_evaluation(df_14,"7.14 out-of-sample",results_dir / "figures" / "7_14_out_of_sample")

    # Print calibration results
    print("\n=== All Calibration Results ===")
    print(summary.to_string(index=False))
    print("\n=== Best Calibration Result ===")
    print(f"Initial guess: " f"{best_result['initial_guess']}")
    print(f"Loss: " f"{best_result['loss']:.12e}")
    print("Parameters: " f"kappa=" f"{best_result['kappa']}, " f"theta=" f"{best_result['theta']}, " f"sigma="
        f"{best_result['sigma']}, " f"rho=" f"{best_result['rho']}, " f"v0=" f"{best_result['v0']}")
    print(f"Feller feasible: " f"{best_result['feller_feasible']}")

    # Output paths
    print(f"\nCalibration results saved to:\n" f"{calibration_result_path}")

if __name__ == "__main__":
    main()

