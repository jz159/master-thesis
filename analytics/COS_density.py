import numpy as np
import matplotlib.pyplot as plt
from types import SimpleNamespace


# ------------------------------------------------------------
# Heston characteristic function for X_T = log(S_T / S0)
# ------------------------------------------------------------
def heston_cf_log_return(u, T, r, q, kappa, theta, sigma, rho, v0):
    """
    Characteristic function of X_T = log(S_T / S0)
    under the risk-neutral measure.
    """

    i = 1j
    u = np.asarray(u, dtype=complex)

    d = np.sqrt(
        (rho * sigma * i * u - kappa) ** 2 + sigma ** 2 * (i * u + u ** 2))

    # Little Heston trap
    g = ((kappa - rho * sigma * i * u - d)/(kappa - rho * sigma * i * u + d))

    exp_dt = np.exp(-d * T)

    C = (i * u * (r - q) * T + (kappa * theta / sigma ** 2) * (
            (kappa - rho * sigma * i * u - d) * T
            - 2.0 * np.log((1.0 - g * exp_dt) / (1.0 - g))))

    D = ((kappa - rho * sigma * i * u - d) / sigma ** 2 * ((1.0 - exp_dt) / (1.0 - g * exp_dt)))

    return np.exp(C + D * v0)


# ------------------------------------------------------------
# Truncation range for log-return density
# ------------------------------------------------------------
def truncation_range_heston(
    T, r, q, kappa_star, theta_star, sigma, rho, v0, L=12
):
    mu = r - q

    c1 = (
        mu * T
        + (1.0 - np.exp(-kappa_star * T))
        * (theta_star - v0)
        / (2.0 * kappa_star)
        - 0.5 * theta_star * T
    )

    c2 = (
        1.0 / (8.0 * kappa_star ** 3) * (sigma* T * kappa_star * np.exp(-kappa_star * T)
        * (v0 - theta_star) * (8.0 * kappa_star * rho - 4.0 * sigma) + kappa_star * rho
        * sigma * (1.0 - np.exp(-kappa_star * T)) * (16.0 * theta_star - 8.0 * v0) + 2.0
        * theta_star * kappa_star * T * (-4.0 * kappa_star * rho * sigma + sigma ** 2 + 4.0 * kappa_star ** 2)
        + sigma ** 2 * ((theta_star - 2.0 * v0) * np.exp(-2.0 * kappa_star * T)
        + theta_star * (6.0 * np.exp(-kappa_star * T) - 7.0) + 2.0 * v0) + 8.0
        * kappa_star ** 2 * (v0 - theta_star) * (1.0 - np.exp(-kappa_star * T))))

    a = c1 - L * np.sqrt(abs(c2))
    b = c1 + L * np.sqrt(abs(c2))

    return a, b


# ------------------------------------------------------------
# Recover density from characteristic function using COS method
# ------------------------------------------------------------
def cos_density_from_cf(cf, x_grid, a, b, N=256):
    i = 1j

    k = np.arange(N)
    u = k * np.pi / (b - a)

    F_k = 2.0 / (b - a) * np.real(cf(u) * np.exp(-i * u * a))
    F_k[0] *= 0.5

    cos_matrix = np.cos(np.outer(u, x_grid - a))
    density = F_k @ cos_matrix

    return density


# ------------------------------------------------------------
# Moments from recovered density
# ------------------------------------------------------------
def moments_from_density(x, density):
    density = np.maximum(density, 0.0)

    integral = np.trapezoid(density, x)

    if integral <= 0:
        return {
            "integral": np.nan,
            "mean": np.nan,
            "std": np.nan,
            "skewness": np.nan,
            "kurtosis": np.nan,
            "excess_kurtosis": np.nan,
        }

    density = density / integral

    mean = np.trapezoid(x * density, x)
    variance = np.trapezoid((x - mean) ** 2 * density, x)
    std = np.sqrt(variance)

    if std > 0:
        skewness = np.trapezoid(((x - mean) / std) ** 3 * density, x)
        kurtosis = np.trapezoid(((x - mean) / std) ** 4 * density, x)
        excess_kurtosis = kurtosis - 3.0
    else:
        skewness = np.nan
        kurtosis = np.nan
        excess_kurtosis = np.nan

    return {
        "integral": integral,
        "mean": mean,
        "std": std,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "excess_kurtosis": excess_kurtosis,
    }






