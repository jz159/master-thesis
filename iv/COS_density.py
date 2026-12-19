import numpy as np


def heston_cf_log_return(u, T, r, q, kappa, theta, sigma, rho, v0):
    """Heston characteristic function for X_T = log(S_T / S0) """
    i = 1j
    u = np.asarray(u, dtype=complex)
    d = np.sqrt((rho * sigma * i * u - kappa) ** 2 + sigma ** 2 * (i * u + u ** 2))

    # Little Heston trap
    g = ((kappa - rho * sigma * i * u - d)/(kappa - rho * sigma * i * u + d))
    exp_dt = np.exp(-d * T)

    C = (i * u * (r - q) * T + (kappa * theta / sigma ** 2) * ((kappa - rho * sigma * i * u - d) * T
                                                               - 2.0 * np.log((1.0 - g * exp_dt) / (1.0 - g))))

    D = ((kappa - rho * sigma * i * u - d) / sigma ** 2 * ((1.0 - exp_dt) / (1.0 - g * exp_dt)))

    return np.exp(C + D * v0)


def truncation_range_heston(T, r, q, kappa, theta, sigma, rho, v0, L=12):
    """Truncation range for log-return density """
    mu = r - q

    c1 = mu * T + (1.0 - np.exp(-kappa * T)) * (theta - v0) / (2.0 * kappa) - 0.5 * theta * T
    c2 = 1.0 / (8.0 * kappa ** 3) * (sigma * T * kappa * np.exp(-kappa * T) * (v0 - theta) * (8.0 * kappa * rho - 4.0 * sigma) + kappa * rho
                                     * sigma * (1.0 - np.exp(-kappa * T)) * (16.0 * theta - 8.0 * v0) + 2.0
                                     * theta * kappa * T * (-4.0 * kappa * rho * sigma + sigma ** 2 + 4.0 * kappa ** 2)
                                     + sigma ** 2 * ((theta - 2.0 * v0) * np.exp(-2.0 * kappa * T)
                                                     + theta * (6.0 * np.exp(-kappa * T) - 7.0) + 2.0 * v0) + 8.0
                                     * kappa ** 2 * (v0 - theta) * (1.0 - np.exp(-kappa * T)))

    a = c1 - L * np.sqrt(abs(c2))
    b = c1 + L * np.sqrt(abs(c2))

    return a, b


def cos_density_from_cf(cf, x_grid, a, b, N=256):
    """Recover density from characteristic function using COS method"""
    i = 1j

    k = np.arange(N)
    u = k * np.pi / (b - a)

    F_k = 2.0 / (b - a) * np.real(cf(u) * np.exp(-i * u * a))
    F_k[0] *= 0.5

    cos_matrix = np.cos(np.outer(u, x_grid - a))
    density = np.matmul(F_k, cos_matrix)

    return density


def moments_from_density(x, density):
    """Moments from recovered density"""

    # Remove negative density values calculated by numerical COS
    density = np.maximum(density, 0.0)

    # Integration of PDF must be 1, normalize the density
    integral = np.trapezoid(density, x)
    density = density / integral

    mean = np.trapezoid(x * density, x)
    variance = np.trapezoid((x - mean) ** 2 * density, x)
    std = np.sqrt(variance)

    skewness = np.trapezoid(((x - mean) / std) ** 3 * density, x)
    kurtosis = np.trapezoid(((x - mean) / std) ** 4 * density, x)
    excess_kurtosis = kurtosis - 3.0

    return {"integral": integral, "mean": mean, "std": std, "skewness": skewness, "kurtosis": kurtosis,
            "excess_kurtosis": excess_kurtosis}
