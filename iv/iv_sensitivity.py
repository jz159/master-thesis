"""
This script contains 2 experiments:
Experiment 1: One-parameter sensitivity analysis
Experiment 2: Two-parameter sensitivity analisis

Results save paths:
results/heston_sensitivity_from_csv/single_parameter/
results/heston_sensitivity_from_csv/two_parameter/global/
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from types import SimpleNamespace
from iv.calculate_iv import implied_vol_heston
from pricers.COS import price_dataframe_cos

# paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"/"sensitivity_data"
OUTPUT_DIR = PROJECT_DIR / "results" / "heston_sensitivity_from_csv"
CSV_FILES = {
    "equal_current_variance": DATA_DIR / "heston_synthetic_baseline.csv",
    "high_current_variance": DATA_DIR / "heston_synthetic_high_v0.csv",
    "low_current_variance": DATA_DIR / "heston_synthetic_low_v0.csv"
}

"""
=============================================================
Global variables and parameters for one-parameter sensitivity
=============================================================
"""
# Three cases:
# 1. low_current_variance: v0 < theta
# 2. equal_current_variance: v0 = theta
# 3. high_current_variance: v0 > theta
TRUE_PARAMETER_SETS = {
    "low_current_variance": SimpleNamespace(kappa=3.5,theta=0.03,sigma=0.30,rho=-0.40,v0=0.015),
    "equal_current_variance": SimpleNamespace(kappa=3.5,theta=0.03,sigma=0.30,rho=-0.40,v0=0.030),
    "high_current_variance": SimpleNamespace(kappa=3.5,theta=0.03,sigma=0.30,rho=-0.40,v0=0.045),
}

ONE_PARAMETER_SCENARIOS = ["low_current_variance", "equal_current_variance", "high_current_variance"]

# maturities: short, medium, long
TARGET_MATURITIES_YEARS = [0.183561644,0.758904110,1.180821918]


"""
==============================================================
Global variables and parameters for two-parameters sensitivity
==============================================================
"""
# Reference scenario for two-parameter sensitivity analysis
TWO_PARAMETER_SCENARIO = "equal_current_variance"
PARAMETER_PAIRS = [("v0", "kappa"), ("theta", "kappa"), ("sigma", "kappa"), ("sigma", "rho"), ]

# spaced values per axis
GRID_SIZE = 15

# log10(MSE) boundaries for all parameter pairs in different colors
GLOBAL_LOG_MSE_LEVELS = np.linspace(-7.0, -2.0, 15)

MIN_IV_VALID_SHARE = 0.95
PARAMETERS_RANGES = {"kappa": (0.5, 5.0), "v0": (0.01, 0.08), "theta": (0.015, 0.07), "sigma": (0.15, 0.45), "rho": (-0.90, -0.30)}


def params_to_dict(params):
    return {
        "kappa": float(params.kappa),
        "theta": float(params.theta),
        "sigma": float(params.sigma),
        "rho": float(params.rho),
        "v0": float(params.v0),
    }

def dict_to_simple_namespace(values):
    return SimpleNamespace(
        kappa=float(values["kappa"]),
        theta=float(values["theta"]),
        sigma=float(values["sigma"]),
        rho=float(values["rho"]),
        v0=float(values["v0"]),
    )

def load_synthetic_csv(scenario):
    path = CSV_FILES[scenario]
    df = pd.read_csv(path)
    df["Synthetic_IV"] = pd.to_numeric(df["Synthetic_IV"], errors="coerce")
    df = (df[df["Synthetic_IV"].notna()].reset_index(drop=True).copy())
    print(f"{len(df)} valid synthetic IV of " f'"{scenario}" rows loaded.')
    return df

def add_trial_iv(df, params):
    result = df.reset_index(drop=True).copy()
    result["Trial_Price"] = price_dataframe_cos(result, params, N=256, L=12)
    trial_ivs = []
    for row in result.itertuples(index=False):
        iv = implied_vol_heston(float(row.S0), float(row.Strike), float(row.T), float(row.r), float(row.q),
                                float(row.Trial_Price), str(row.Type))
        if iv is None or not np.isfinite(iv) or iv <= 0:
            iv = np.nan
        trial_ivs.append(iv)
    result["Trial_IV"] = trial_ivs
    return result

PARAM_LABELS = {"kappa": r"$\kappa$", "v0": r"$v_0$", "theta": r"$\theta$", "sigma": r"$\sigma$", "rho": r"$\rho$"}


"""
=======================================
Functions for one-parameter sensitivity
=======================================
"""
def one_parameter_values(parameter, ref_value):
    if parameter == "rho":
        return np.array([-0.9, -0.1, 0.3, 0.7])
    if parameter == "sigma":
        return np.array([0.10, 0.20, 0.50, 0.70])
    if parameter == "kappa":
        return np.array([0.5, 1.0, 3.0, 5.0])
    return ref_value * np.array([0.50, 0.75, 1.25, 1.50])


def run_one_parameter_sensitivity(df_reference, scenario, true_params):
    output_dir = OUTPUT_DIR / "single_parameter" / scenario
    output_dir.mkdir(parents=True, exist_ok=True)
    ref = params_to_dict(true_params)

    parameters = ["kappa", "theta", "sigma", "rho", "v0"]
    for param in parameters:
        experiment_reference = ref.copy()
        if param == "sigma":
            experiment_reference["rho"] = 0.0
        fig, axes = plt.subplots(1, 3, figsize=(12, 5.2), sharex=True, sharey=True)

        for ax, target_maturity in zip(axes, TARGET_MATURITIES_YEARS):
            df_maturity = df_reference[df_reference["T"].round(6) == round(target_maturity, 6)].copy()
            x_col = "Moneyness"
            # Reference curve
            if param == "sigma":
                baseline = add_trial_iv(df_maturity, dict_to_simple_namespace(experiment_reference))
                iv_col = "Trial_IV"
            else:
                baseline = df_maturity
                iv_col = "Synthetic_IV"
            baseline = baseline.dropna(subset=[x_col, iv_col]).sort_values(x_col)
            ax.plot(baseline[x_col], baseline[iv_col],linewidth=2.2, label="Reference")

            # Parameter sensitivity
            for value in one_parameter_values(param, experiment_reference[param]):
                trial_values = experiment_reference.copy()
                trial_values[param] = float(value)
                df_trial = add_trial_iv(df_maturity, dict_to_simple_namespace(trial_values))
                plot_df = df_trial.dropna(subset=[x_col, "Trial_IV"]).sort_values(x_col)
                ax.plot(plot_df[x_col], plot_df["Trial_IV"],label=rf"{PARAM_LABELS[param]} = {value:.4g}")

            ax.set_title(f"T ≈ {target_maturity:.2f} years")
            ax.set_xlabel(x_col)
            ax.grid(alpha=0.3)

        axes[0].set_xlim(0.8, 1.2)
        axes[0].set_ylabel("Implied volatility")

        for ax in axes:
            ax.tick_params(axis="y", labelleft=True)
        handles, labels = axes[-1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center",bbox_to_anchor=(0.5, -0.01),ncol=3, fontsize=8)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(output_dir / f"{param}_3_maturities.png", dpi=200)
        plt.close(fig)


"""
========================================
Functions for two-parameters sensitivity
========================================
"""
def make_grid(parameter, reference):
    low, high = PARAMETERS_RANGES[parameter]
    values = np.linspace(low, high, GRID_SIZE)
    return np.unique(np.append(values, reference[parameter]))


def calculate_iv_mse(true_iv,trial_iv):
    true_iv = np.asarray(true_iv,dtype=float)
    trial_iv = np.asarray(trial_iv,dtype=float)
    target_mask = np.isfinite(true_iv)
    n_target = int(target_mask.sum())

    if n_target == 0:
        return np.nan, 0

    valid_mask = (target_mask & np.isfinite(trial_iv))
    n_valid = int(valid_mask.sum())

    if n_valid < MIN_IV_VALID_SHARE * n_target:
        return np.nan, n_valid

    errors = (trial_iv[valid_mask] - true_iv[valid_mask])
    mse = float(np.mean(errors ** 2))
    return mse, n_valid


def run_two_parameter_landscape(df_reference, true_params, parameter_x, parameter_y):
    """# two-parameter MSE landscape"""
    reference = params_to_dict(true_params)
    x_values = make_grid(parameter_x, reference)
    y_values = make_grid(parameter_y, reference)
    rows = []
    total = len(x_values) * len(y_values)
    reference_iv = df_reference["Synthetic_IV"].to_numpy(dtype=float)
    for counter, (y_value, x_value) in enumerate(((y, x) for y in y_values for x in x_values), start=1):
        trial_values = reference.copy()
        trial_values[parameter_x] = float(x_value)
        trial_values[parameter_y] = float(y_value)
        trial_df = add_trial_iv(df_reference, dict_to_simple_namespace(trial_values))
        mse, n_valid = calculate_iv_mse( reference_iv, trial_df["Trial_IV"].to_numpy(dtype=float) )
        rows.append({parameter_x: float(x_value),parameter_y: float(y_value),
            "MSE": mse,"log10_MSE": np.log10(max(mse, 1e-16))
            if np.isfinite(mse) else np.nan,
            "n_valid_iv": n_valid,
            "n_total_options": len(df_reference),
        })
        if counter % 50 == 0:
            print(f"{parameter_x}-{parameter_y}: {counter}/{total}")
    return pd.DataFrame(rows)


# figures for the TWO-PARAMETER experiment
def df_to_landscape_matrix(df, x_axis, y_axis):
    """convert data frame to landscape matrix"""
    pivot = df.pivot(index=y_axis, columns=x_axis, values="log10_MSE")
    x = pivot.columns.to_numpy(dtype=float)
    y = pivot.index.to_numpy(dtype=float)
    z = np.ma.masked_invalid(pivot.to_numpy(dtype=float))
    return x, y, z


def draw_landscape(ax, landscape, x_axis, y_axis, reference):
    x, y, z = df_to_landscape_matrix(landscape, x_axis, y_axis)
    levels = GLOBAL_LOG_MSE_LEVELS
    #filled = ax.contourf(x, y, z, levels=levels, cmap="jet", extend="both")
    filled = ax.contourf(x, y, z,levels=GLOBAL_LOG_MSE_LEVELS,cmap="turbo",extend="both")
    ax.contour(x, y, z, levels=levels[1:-1], colors="black", linewidths=0.42, alpha=0.65)
    ax.plot(reference[x_axis], reference[y_axis], marker="x", linestyle="None", color="crimson", markersize=9,
            markeredgewidth=2.2, zorder=7)
    ax.set_xlabel(PARAM_LABELS[x_axis], fontsize=12)
    ax.set_ylabel(PARAM_LABELS[y_axis], fontsize=12)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(y.min(), y.max())
    ax.tick_params(labelsize=10)
    return filled


def plot_fig_v0_kappa_theta_kappa(v0_landscape, theta_landscape, reference):
    fig = plt.figure(figsize=(15.2, 8.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.055], left=0.075, right=0.96, bottom=0.12, top=0.94, wspace=0.30)
    left_ax = fig.add_subplot(gs[0, 0])
    right_ax = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])

    draw_landscape(left_ax, v0_landscape, "kappa", "v0", reference)
    filled = draw_landscape(right_ax, theta_landscape, "kappa", "theta", reference)

    left_ax.set_ylim(0.015, 0.07)
    right_ax.set_ylim(0.015, 0.07)

    left_ax.set_title(r"(a) $v_0$ vs $\kappa$", fontsize=13)
    right_ax.set_title(r"(b) $\theta$ vs $\kappa$", fontsize=13)

    # cbar = fig.colorbar(filled, cax=cax, ticks=[-7, -6, -5, -4, -3, -2])
    cbar = fig.colorbar(filled,cax=cax,ticks=np.arange(-7.0, -1.5, 0.5),spacing="proportional")
    cbar.set_label(r"$\log_{10}(\mathrm{MSE})$", fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    out = OUTPUT_DIR / "two_parameter" / "global" / "figure_7_kappa_v0_theta.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(out, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_fig_kappa_sigma_rho_sigma(sigma_kappa_landscape, sigma_rho_landscape, reference):
    fig = plt.figure(figsize=(15.2, 8.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.055], left=0.075, right=0.96, bottom=0.12, top=0.94, wspace=0.30)
    left_ax = fig.add_subplot(gs[0, 0])
    right_ax = fig.add_subplot(gs[0, 1], sharey=left_ax)
    cax = fig.add_subplot(gs[0, 2])

    draw_landscape(left_ax, sigma_kappa_landscape, "kappa", "sigma", reference)
    filled = draw_landscape(right_ax, sigma_rho_landscape, "rho", "sigma", reference)

    left_ax.set_title(r"(a) $\sigma$ vs $\kappa$", fontsize=13)
    right_ax.set_title(r"(b) $\sigma$ vs $\rho$", fontsize=13)

    #color_bar = fig.colorbar(filled, cax=cax, ticks=[-7, -6, -5, -4, -3, -2])
    color_bar = fig.colorbar(filled,cax=cax,ticks=np.arange(-7.0, -1.5, 0.5),spacing="proportional")
    color_bar.set_label(r"$\log_{10}(\mathrm{MSE})$", fontsize=12)
    color_bar.ax.tick_params(labelsize=10)

    out = OUTPUT_DIR / "two_parameter" / "global" / "figure_8_sigma_kappa_rho.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def make_figures(landscapes, reference):
    plot_fig_v0_kappa_theta_kappa(landscapes[("v0", "kappa")], landscapes[("theta", "kappa")], reference, )
    plot_fig_kappa_sigma_rho_sigma(landscapes[("sigma", "kappa")], landscapes[("sigma", "rho")], reference, )


"""
==========
== main ==
==========
"""
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Load the three synthetic cases
    scenario_data = {scenario: load_synthetic_csv(scenario) for scenario in ONE_PARAMETER_SCENARIOS}

    # one-parameter sensitivity
    print("\nONE PARAMETER SENSITIVITY STARTS ...")
    for scenario in ONE_PARAMETER_SCENARIOS:
        run_one_parameter_sensitivity(scenario_data[scenario], scenario, TRUE_PARAMETER_SETS[scenario])
        print(f"==> {scenario} finished")

    # two-parameter MSE landscape
    reference_params = TRUE_PARAMETER_SETS[TWO_PARAMETER_SCENARIO]
    df_two_param_scenario = scenario_data[TWO_PARAMETER_SCENARIO]
    output_dir = OUTPUT_DIR / "two_parameter" / "global"
    output_dir.mkdir(parents=True, exist_ok=True)
    print("\nTWO PARAMETERS SENSITIVITY STARTS ...")
    print(f"{len(df_two_param_scenario)} options" f" across {df_two_param_scenario['T'].nunique()} distinct T values")
    landscapes = {}
    for param_x, param_y in PARAMETER_PAIRS:
        print(f"\n=> {param_x} vs {param_y}")
        landscape = run_two_parameter_landscape(df_two_param_scenario, reference_params, param_x, param_y)
        landscapes[(param_x, param_y)] = landscape
        csv_path = output_dir / f"landscape_{param_x}_{param_y}_global.csv"
        landscape.to_csv(csv_path, index=False)
        print(f"csv saves to: {csv_path}")

    make_figures(landscapes, params_to_dict(reference_params))

    print( "Experiments completed." )
    print( f"Results save to: {OUTPUT_DIR}" )

if __name__ == "__main__":
    main()
