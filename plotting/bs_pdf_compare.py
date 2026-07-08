import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from types import SimpleNamespace

from analytics.COS_density import (
    cos_density_from_cf,
    heston_cf_log_return,
    truncation_range_heston,
    moments_from_density
)

from analytics.BS_benchmark import load_bs_sigma_from_heston_moments


# ------------------------------------------------------------
# Best calibration parameters
# ------------------------------------------------------------
params_best = SimpleNamespace(
    kappa_star=4.00627,
    theta_star=0.03782,
    sigma=0.55050,
    rho=-0.69224,
    v0=0.01722
)


# ------------------------------------------------------------
# Spot price used in calibration
# IMPORTANT: replace this by the S&P 500 spot level used in calibration
# ------------------------------------------------------------
S0 = 7612.45
lnS0 = np.log(S0)


# ------------------------------------------------------------
# Input maturities and rates
# ------------------------------------------------------------
maturities = [0.082192, 0.164384, 0.249315, 0.720548, 0.969863, 1.295890, 1.545205]

rates = [0.037200, 0.037289, 0.037796, 0.038076, 0.038276, 0.038951, 0.039499]

q_values = [0.005951, 0.002344, 0.005105, 0.003240, 0.003360, 0.003720, 0.004421]


# ------------------------------------------------------------
# COS settings
# ------------------------------------------------------------
N = 256
L = 12


# ------------------------------------------------------------
# Load matched BS sigma
# ------------------------------------------------------------
moments_path = r"C:\Users\urein\Desktop\master arbeit\Pycharmprojekt\results\heston_cumulants_moments_results.csv"

df_sigma = load_bs_sigma_from_heston_moments(moments_path)
df_sigma["T"] = df_sigma["T"].astype(float)
df_sigma["sigma_bs_matched"] = df_sigma["sigma_bs_matched"].astype(float)


def get_bs_sigma_for_T(T, df_sigma):
    idx = np.argmin(np.abs(df_sigma["T"].values - T))
    return float(df_sigma.iloc[idx]["sigma_bs_matched"])


def bs_lnst_density(lnst_grid, S0, T, r, q, sigma_bs):
    """
    BS / GBM density of ln(S_T).

    Under Black-Scholes:
        ln(S_T) ~ N(
            ln(S0) + (r - q - 0.5 * sigma^2) * T,
            sigma^2 * T
        )
    """
    mean_bs = np.log(S0) + (r - q - 0.5 * sigma_bs**2) * T
    std_bs = sigma_bs * np.sqrt(T)

    return norm.pdf(lnst_grid, loc=mean_bs, scale=std_bs), mean_bs, std_bs


# ------------------------------------------------------------
# Plot: one figure per maturity
# ------------------------------------------------------------
for T, r_T, q_T in zip(maturities, rates, q_values):

    # --------------------------------------------------------
    # Heston CF for log-return: X_T = ln(S_T / S0)
    # --------------------------------------------------------
    cf_log_return = lambda u, T=T, r_T=r_T, q_T=q_T: heston_cf_log_return(
        u=u,
        T=T,
        r=r_T,
        q=q_T,
        kappa=params_best.kappa_star,
        theta=params_best.theta_star,
        sigma=params_best.sigma,
        rho=params_best.rho,
        v0=params_best.v0
    )

    # --------------------------------------------------------
    # Convert CF of log-return to CF of ln(S_T)
    #
    # ln(S_T) = ln(S0) + ln(S_T / S0)
    # Therefore:
    # phi_lnST(u) = exp(iu lnS0) * phi_log_return(u)
    # --------------------------------------------------------
    cf_lnst = lambda u, cf_log_return=cf_log_return: (
        np.exp(1j * u * lnS0) * cf_log_return(u)
    )

    # --------------------------------------------------------
    # Truncation range for log-return, then shift to ln(S_T)
    # --------------------------------------------------------
    a_logret, b_logret = truncation_range_heston(
        T=T,
        r=r_T,
        q=q_T,
        kappa_star=params_best.kappa_star,
        theta_star=params_best.theta_star,
        sigma=params_best.sigma,
        rho=params_best.rho,
        v0=params_best.v0,
        L=L
    )

    a_lnst = a_logret + lnS0
    b_lnst = b_logret + lnS0

    lnst_grid = np.linspace(a_lnst, b_lnst, 4000)

    # --------------------------------------------------------
    # Heston density of ln(S_T)
    # --------------------------------------------------------
    heston_density = cos_density_from_cf(
        cf=cf_lnst,
        x_grid=lnst_grid,
        a=a_lnst,
        b=b_lnst,
        N=N
    )

    heston_stats = moments_from_density(lnst_grid, heston_density)

    mu_heston = heston_stats["mean"]
    std_heston = heston_stats["std"]

    # --------------------------------------------------------
    # BS matched volatility for this maturity
    # --------------------------------------------------------
    sigma_bs = get_bs_sigma_for_T(T, df_sigma)

    bs_density, mu_bs, std_bs = bs_lnst_density(
        lnst_grid=lnst_grid,
        S0=S0,
        T=T,
        r=r_T,
        q=q_T,
        sigma_bs=sigma_bs
    )

    print(
        f"T={T:.6f}, "
        f"sigma_BS={sigma_bs:.6f}, "
        f"mean_BS_lnST={mu_bs:.6f}, "
        f"mean_Heston_lnST={mu_heston:.6f}, "
        f"std_BS={std_bs:.6f}, "
        f"std_Heston={std_heston:.6f}, "
        f"skew_Heston={heston_stats['skewness']:.6f}, "
        f"excess_kurt_Heston={heston_stats['excess_kurtosis']:.6f}"
    )

    # --------------------------------------------------------
    # Dynamic x-limits
    # --------------------------------------------------------
    max_std = max(std_heston, std_bs)

    x_min = min(mu_heston, mu_bs) - 5 * max_std
    x_max = max(mu_heston, mu_bs) + 5 * max_std

    # Avoid too narrow plots
    min_width = 0.30
    if x_max - x_min < min_width:
        center = 0.5 * (x_min + x_max)
        x_min = center - min_width / 2
        x_max = center + min_width / 2

    # --------------------------------------------------------
    # Plot density of ln(S_T)
    # --------------------------------------------------------
    plt.figure(figsize=(8, 5))

    plt.plot(
        lnst_grid,
        bs_density,
        "r--",
        linewidth=1.8,
        label="BS / GBM"
    )

    plt.plot(
        lnst_grid,
        heston_density,
        "b-",
        linewidth=1.8,
        label="Heston"
    )

    plt.xlim(x_min, x_max)
    plt.ylim(bottom=0)

    plt.xlabel(r"$\ln S_T$")
    plt.ylabel("PDF")
    plt.title(f"Risk-neutral density of $\\ln S_T$, T={T:.3f} years")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()