from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

from iv.COS_density import cos_density_from_cf, heston_cf_log_return, truncation_range_heston, moments_from_density
from iv.calculate_iv import bs_price
from pricers.COS import price_dataframe_cos
from compare_BS_Heston.moment import heston_cumulants


BASE_DIR = Path(__file__).resolve().parent.parent
MARKET_CSV = BASE_DIR / "data" / "26.7.14-call-market.csv"
OUT_DIR = BASE_DIR / "results" / "heston_vs_bs" / "density_price_185d"

TARGET_DAYS = 185
DAYS_PER_YEAR = 365.0

COS_N = 256
COS_L = 12
DENSITY_POINTS = 4000

# Heston parameters calibrated on July 13, 2026
REFERENCE = {"kappa": 4.49119,"theta": 0.04107,"sigma": 0.97564,"rho": -0.67637,"v0": 0.01855}

RHO_SCENARIOS = [0.6, 0.0]
SIGMA_SCENARIOS = [0.001, 0.5]


def load_market_data():
    df = pd.read_csv(MARKET_CSV)
    target_T = TARGET_DAYS / DAYS_PER_YEAR
    market_data = df[np.isclose(df["T"], target_T, atol=1e-6, rtol=0)].copy()
    market_data = market_data[market_data["Type"].astype(str).str.lower() == "call"]
    market_data = market_data.sort_values("Strike").reset_index(drop=True)
    return market_data


def calculate_matched_bs_sigma(market, params):
    S0 = float(market["S0"].iloc[0])
    T = float(market["T"].iloc[0])
    r = float(market["r"].iloc[0])
    q = float(market["q"].iloc[0])

    cumulants = heston_cumulants(S0, T, r, q, params["kappa"], params["theta"], params["sigma"], params["rho"],
                                 params["v0"], h=0.02)

    variance = float(np.real(cumulants["kappa2"]))
    bs_sigma = np.sqrt(variance/T)

    return variance, bs_sigma


def calculate_heston_density(market, params, grid, a, b):
    T = float(market["T"].iloc[0])
    r = float(market["r"].iloc[0])
    q = float(market["q"].iloc[0])

    # cos_density_from_cf requires a function cf and calls it as cf(u)
    # u is defined in cos_density_from_cf: u = k * np.pi / (b - a)
    def cf(u):
        return heston_cf_log_return(u=np.asarray(u),
                                    T=T, r=r, q=q, kappa=params["kappa"], theta=params["theta"],
                                    sigma=params["sigma"], rho=params["rho"], v0=params["v0"])

    density = cos_density_from_cf(cf, grid, a, b, COS_N)

    return np.asarray(density, dtype=float)


def calculate_bs_density(market, bs_sigma, grid):
    T = float(market["T"].iloc[0])
    r = float(market["r"].iloc[0])
    q = float(market["q"].iloc[0])

    mean = (r - q - 0.5 * bs_sigma**2) * T
    std = bs_sigma * np.sqrt(T)
    density = norm.pdf(grid, loc=mean, scale=std)

    return density


def plot_baseline_density(grid, heston_density, bs_density, market, bs_sigma):

    T = float(market["T"].iloc[0])
    r = float(market["r"].iloc[0])
    q = float(market["q"].iloc[0])

    heston_moments = moments_from_density(grid, heston_density)

    mean_heston = float(heston_moments["mean"])
    std_heston = float(heston_moments["std"])

    mean_bs = (r - q - 0.5 * bs_sigma**2) * T
    std_bs = bs_sigma * np.sqrt(T)

    x_lower = min(mean_heston - 4 * std_heston, mean_bs - 4 * std_bs)
    x_upper = max(mean_heston + 4 * std_heston, mean_bs + 4 * std_bs)

    fig, ax = plt.subplots(figsize=(10, 5.7))

    ax.plot(grid, heston_density, label="Heston (calibrated)", lw=2.3)
    ax.plot(grid, bs_density, "--", label="Variance-matched BS (Gaussian log return)", lw=2.3)
    ax.set_xlabel(r"Log return $X_T=\ln(S_T/S_0)$")
    ax.set_ylabel("Risk-neutral PDF")
    ax.set_xlim(x_lower, x_upper)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.set_title(f"Baseline risk-neutral log-return densities (T={TARGET_DAYS} days)")
    ax.axvline(mean_heston, color="C0", ls=":", lw=1.4,label=f"Heston mean = {mean_heston:.4f}")
    ax.axvline(mean_bs, color="C1", ls=":", lw=1.4,label=f"BS mean = {mean_bs:.4f}")
    ax.legend(loc="upper left", fontsize=9)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "figure_1_baseline_density.png", dpi=250, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def calculate_prices(market, params, bs_sigma):
    p = SimpleNamespace(**params)

    heston_prices = np.asarray(price_dataframe_cos(market.copy(), p, N=COS_N, L=COS_L), dtype=float)

    bs_prices = np.asarray([bs_price(float(row.S0), float(row.Strike), float(row.T), float(row.r), float(row.q),
                                     bs_sigma,"call") for row in market.itertuples(index=False)], dtype=float)

    return heston_prices, bs_prices


def create_scenarios():
    baseline = REFERENCE.copy()
    rho_scenarios = [{**REFERENCE, "rho": rho} for rho in RHO_SCENARIOS]
    sigma_reference = {**REFERENCE, "rho": 0.0}
    sigma_scenarios = [{**REFERENCE, "rho": 0.0, "sigma": sigma} for sigma in SIGMA_SCENARIOS]

    return baseline, rho_scenarios, sigma_reference, sigma_scenarios


def prepare_scenarios_input(market):
    """
       Calculate the Heston variance, matched BS volatility
       and COS truncation interval for each scenario.
    """
    baseline, rho_scenarios, sigma_reference, sigma_scenarios = create_scenarios()

    parameter_sets = [("Heston baseline", baseline), ("rho=+0.60", rho_scenarios[0]), ("rho=+0.00", rho_scenarios[1]),
                      ("sigma=0.001, rho=0", sigma_scenarios[0]), ("sigma=0.50, rho=0", sigma_scenarios[1])]

    T = float(market["T"].iloc[0])
    r = float(market["r"].iloc[0])
    q = float(market["q"].iloc[0])

    scenarios = []

    for label, params in parameter_sets:
        variance, bs_sigma = calculate_matched_bs_sigma(market, params)

        if not np.isfinite(variance) or variance <= 0:
            raise ValueError(f"Invalid variance for {label}: {variance}")

        a, b = truncation_range_heston(T, r, q, params["kappa"], params["theta"], params["sigma"], params["rho"],
                                       params["v0"], COS_L)

        scenarios.append({"label": label, "params": params, "variance": variance, "bs_sigma": bs_sigma, "a": float(a),
                          "b": float(b)})

    return scenarios


def create_common_grid(scenarios, market):
    """Create a common grid for density calculations across all scenarios."""
    T = float(market["T"].iloc[0])
    r = float(market["r"].iloc[0])
    q = float(market["q"].iloc[0])

    # Find the common truncation interval for all scenarios under the Heston model.
    a = min(sc["a"] for sc in scenarios)
    b = max(sc["b"] for sc in scenarios)

    # Extend the interval to cover all scenarios under the BS model.
    for sc in scenarios:
        bs_sigma = sc["bs_sigma"]

        mean_bs = (r - q - 0.5 * bs_sigma**2) * T
        std_bs = bs_sigma * np.sqrt(T)

        a = min(a, mean_bs - 8 * std_bs)
        b = max(b, mean_bs + 8 * std_bs)

    # Extend the truncation interval by 5% on each side.
    width = b - a
    a -= 0.05 * width
    b += 0.05 * width

    grid = np.linspace(a, b, DENSITY_POINTS)

    return grid, a, b


def calculate_scenario_results(market, scenarios, grid, a, b):
    """
     Calculate densities, Heston moments, option prices
     and price differences for each scenario.
    """
    for sc in scenarios:
        params = sc["params"]
        bs_sigma = sc["bs_sigma"]

        sc["heston_density"] = calculate_heston_density(market, params, grid, a, b)
        sc["bs_density"] = calculate_bs_density(market, bs_sigma, grid)
        sc["moments"] = moments_from_density(grid, sc["heston_density"])
        sc["heston_prices"], sc["bs_prices"] = calculate_prices(market, params, bs_sigma)
        sc["price_difference"] = (sc["heston_prices"] - sc["bs_prices"])

    return scenarios


def plot_sensitivity(grid, market, scenarios_baseline, reference, varied_scenarios, parameter, filename):

    # Use baseline density to determine the display range
    baseline_moments = moments_from_density(grid, scenarios_baseline["heston_density"])

    T = float(market["T"].iloc[0])
    r = float(market["r"].iloc[0])
    q = float(market["q"].iloc[0])
    S0 = float(market["S0"].iloc[0])

    mean_heston = float(baseline_moments["mean"])
    std_heston = float(baseline_moments["std"])

    sigma_bs = scenarios_baseline["bs_sigma"]
    mean_bs = (r - q - 0.5 * sigma_bs**2) * T
    std_bs = sigma_bs * np.sqrt(T)

    x_lower = min(mean_heston - 4 * std_heston, mean_bs - 4 * std_bs)
    x_upper = max(mean_heston + 4 * std_heston, mean_bs + 4 * std_bs)

    # Forward moneyness
    F = S0 * np.exp((r - q) * T)
    x = market["Strike"].to_numpy(dtype=float) / F

    fig, (ax_density, ax_price) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"wspace": 0.28})

    colors = plt.get_cmap("tab10")
    handles = []
    labels = []

    for i, sc in enumerate([reference] + varied_scenarios):
        p = sc["params"]
        m = sc["moments"]

        is_reference = (i == 0)
        color = "black" if is_reference else colors(i - 1)
        width = 2.8 if is_reference else 2.0

        if parameter == "rho":
            if is_reference:
                label = (
                    rf"Calibrated reference: $\rho$={p['rho']:+.5f}, "
                    rf"$\kappa$={p['kappa']:.5f}, "
                    rf"$\theta$={p['theta']:.5f}, "
                    rf"$\sigma$={p['sigma']:.5f}, "
                    rf"$v_0$={p['v0']:.5f}; "
                    rf"skew={m['skewness']:.2f}, "
                    rf"ex.kurt={m['excess_kurtosis']:.2f}"
                )
            else:
                label = (
                    rf"$\rho$={p['rho']:+.2f} (other params = calibrated); "
                    rf"skew={m['skewness']:.2f}, "
                    rf"ex.kurt={m['excess_kurtosis']:.2f}"
                )
        else:
            if is_reference:
                label = (
                    rf"Sigma-test reference: $\sigma$={p['sigma']:.5f}, "
                    rf"$\rho$={p['rho']:+.2f}, "
                    rf"$\kappa$={p['kappa']:.5f}, "
                    rf"$\theta$={p['theta']:.5f}, "
                    rf"$v_0$={p['v0']:.5f}; "
                    rf"skew={m['skewness']:.2f}, "
                    rf"ex.kurt={m['excess_kurtosis']:.2f}"
                )
            else:
                label = (
                    rf"$\sigma$={p['sigma']:.3f}, $\rho$=0 "
                    rf"(other params = sigma-test reference); "
                    rf"skew={m['skewness']:.2f}, "
                    rf"ex.kurt={m['excess_kurtosis']:.2f}"
                )

        # Left panel: Heston density
        line, = ax_density.plot(grid, sc["heston_density"], color=color, linewidth=width)

        # Right panel: Heston - BS price difference
        ax_price.plot(x, sc["price_difference"], color=color, linewidth=width, marker="o" if is_reference else None,
                      markersize=2.5 if is_reference else 0)

        handles.append(line)
        labels.append(label)

    # Left panel settings
    ax_density.set_title("(a) Risk-neutral density")
    ax_density.set_xlabel(r"Log return $X_T=\ln(S_T/S_0)$")
    ax_density.set_ylabel("Risk-neutral PDF")
    ax_density.set_xlim(x_lower, x_upper)
    ax_density.set_ylim(bottom=0)
    ax_density.grid(alpha=0.25)

    # Right panel settings
    ax_price.set_title("(b) Heston - matched BS price difference")
    ax_price.set_xlabel("Moneyness (K/F)")
    ax_price.set_ylabel("Call price difference")
    ax_price.axhline(0, color="gray", linestyle="--", linewidth=1)

    atm_line = ax_price.axvline(1.0, color="gray", linestyle=":", linewidth=1.5)

    ax_price.grid(alpha=0.25)

    handles.append(atm_line)
    labels.append("Forward ATM (K/F = 1; right panel only)")

    if parameter == "rho":
        title = (f"Correlation sensitivity of Heston density and" 
                 f"price differences (T={TARGET_DAYS} days)")
    else:
        title = (f"Vol-of-vol sensitivity of Heston density and "
                 f"price differences (rho=0, T={TARGET_DAYS} days)")

    fig.suptitle(title, fontsize=14, y=0.97)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015), fontsize=9, ncol=1, frameon=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.33)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / filename, dpi=250, bbox_inches="tight", pad_inches=0.15)

    plt.close(fig)


def main():
    market_data = load_market_data()
    scenarios = prepare_scenarios_input(market_data)
    grid, a, b = create_common_grid(scenarios, market_data)

    scenarios = calculate_scenario_results(market_data, scenarios, grid, a, b)

    # Baseline
    baseline = scenarios[0]
    plot_baseline_density(grid, baseline["heston_density"], baseline["bs_density"], market_data, baseline["bs_sigma"])

    # Figures of Correlation sensitivity
    plot_sensitivity(grid, market_data, scenarios[0], scenarios[0],[scenarios[1], scenarios[2]],
                     "rho","figure_2_3_rho_density_price_combined.png")

    # Figures of Vol-of-vol sensitivity
    plot_sensitivity(grid,market_data,scenarios[0],scenarios[2],[scenarios[3], scenarios[4]],
                     "sigma","figure_4_5_sigma_density_price_combined.png")

    print("Number of options:", len(market_data))

    for sc in scenarios:
        print()
        print("Scenario:", sc["label"])
        print("Heston variance:", sc["variance"])
        print("Matched BS sigma:", sc["bs_sigma"])
        print("Heston density integral:",np.trapezoid(sc["heston_density"], grid))
        print("BS density integral:",np.trapezoid(sc["bs_density"], grid))
        print("Heston - BS:",sc["price_difference"][:5])

    print("\nSaved figures:")
    for path in sorted(OUT_DIR.glob("*.png")):
        print(path)


if __name__ == "__main__":
    main()





