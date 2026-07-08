import numpy as np
from types import SimpleNamespace
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import replace

from load_data import HestonParamsQ, load_option_data_csv
from pricers.COS import price_dataframe_cos
from analytics.calculate_iv import implied_vol_heston


# baseline params
params_best = SimpleNamespace(
    kappa_star=4.00627,
    theta_star=0.03782,
    sigma=0.55050,
    rho=-0.69224,
    v0=0.01722
)


# read data
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "cleaned_call_only_heston_data.csv"

df = load_option_data_csv(DATA_PATH)

# only call options
df_call = df[df["Type"].astype(str).str.lower().isin(["call", "c"])].copy()


def heston_iv_from_df(df_sub, params):
    df_sub = df_sub.copy()

    # 1. Heston prices
    heston_prices = price_dataframe_cos(df_sub, params)

    # 2. BS implied vols
    ivs = []
    for i, row in enumerate(df_sub.itertuples(index=False)):
        iv = implied_vol_heston(
            S=row.S0,
            K=row.Strike,
            T=row.T,
            r=row.r,
            q=row.q,
            heston_option_price=heston_prices[i],
            option_type=row.Type
        )
        ivs.append(iv)

    df_sub["HestonPrice"] = heston_prices
    df_sub["HestonIV"] = ivs
    return df_sub


def plot_param_effect_subplots(df_call, param_name, values, title):
    # sort maturities
    # maturities = sorted(df_call["T"].unique())
    # maturities = maturities[:7]
    maturities = [0.164383562, 0.720547945, 1.295890411] # short, median,long maturity

    fig, axes = plt.subplots(1, len(maturities), figsize=(14, 5), sharey=True)

    if len(maturities) == 1:
        axes = [axes]

    base_value = getattr(params_best, param_name)

    # draw non-baseline curves first and baseline curve last
    non_base_values = [v for v in values if not np.isclose(v, base_value)]
    base_values = [v for v in values if np.isclose(v, base_value)]
    plot_values = non_base_values + base_values

    for ax, T_val in zip(axes, maturities):
        # df_T = df_call[df_call["T"] == T_val].copy()
        df_T = df_call[np.isclose(df_call["T"], T_val)].copy()

        if df_T["Strike"].nunique() < 3:
            continue

        for val in plot_values:
            params = SimpleNamespace(**vars(params_best))
            setattr(params, param_name, val)

            df_iv = heston_iv_from_df(df_T, params)
            df_iv = df_iv.sort_values("Strike")

            x = df_iv["Strike"]
            y = df_iv["HestonIV"]

            is_base = np.isclose(val, base_value)

            ax.plot(
                x,
                y,
                linestyle="--" if is_base else "-",
                linewidth=1.6 if is_base else 1.6,
                color="black" if is_base else None,
                label=f"{param_name}={val:.5f} baseline" if is_base else f"{param_name}={val:g}",
                zorder=10 if is_base else 2
            )

        ax.set_title(f"T = {T_val:.4f}")
        ax.set_xlabel("Strike")
        ax.grid(True)

    axes[0].set_ylabel("Implied Volatility")

    fig.suptitle(title, fontsize=14)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")

    plt.tight_layout(rect=[0, 0, 0.95, 0.92])
    plt.show()


# by maturity
plot_param_effect_subplots(
    df_call, "rho", [-0.9, -0.69224, 0.0, 0.25],
    "Effect of Correlation (rho) on IV Smile"
)

plot_param_effect_subplots(
    df_call, "sigma", [0.01, 0.2, 0.55050, 1.0],
    "Effect of Volatility of Volatility (sigma)"
)

plot_param_effect_subplots(
    df_call, "kappa_star", [0.5, 1, 4.00627, 7.0],
    "Effect of Mean Reversion Speed (kappa_star)"
)

plot_param_effect_subplots(
    df_call, "theta_star", [0.01, 0.02, 0.03782, 0.08],
    "Effect of Long-term Variance (theta_star)"
)

plot_param_effect_subplots(
    df_call, "v0", [0.01, 0.01722, 0.04, 0.08],
    "Effect of Initial Variance (v0)"
)
