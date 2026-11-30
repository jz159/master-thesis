import numpy as np
from numpy.fft import fft
from pricers import original_heston_little as ohl



def carr_madan_psi(w, S0, T, r, q, kappa, theta, sigma, rho, v0, alpha):
    """ damped Fourier transform psi(u) """
    i = 1j
    shifted_w = w - (alpha + 1.0) * i
    phi = ohl.heston_cf_logST_little_trap(shifted_w, S0, T, r, q, kappa, theta, sigma, rho, v0)
    denom = (alpha**2 + alpha - w**2) + i * (2.0 * alpha + 1.0) * w
    return np.exp(-r * T) * phi / denom


def call_prices_fft(S0, T, r, q, kappa, theta, sigma, rho, v0, alpha, N, eta):
    """ calculate call price with fft, """
    i = 1j
    j = np.arange(1, N + 1)     #j = 1, ..., N
    w = (j - 1) * eta

    # lambda * eta = 2*pi/N
    lam = 2.0 * np.pi / (N * eta)
    b = N * lam / 2.0

    u = np.arange(1, N + 1)
    k = -b + (u - 1) * lam
    K = np.exp(k)
    psi = carr_madan_psi(w, S0, T, r, q, kappa, theta, sigma, rho, v0, alpha)

    # Simpson weights: eta/3 * [3 + (-1)^j - delta_{j-1}]
    delta = np.zeros(N)
    delta[0] = 1.0
    s = (eta / 3.0) * (3.0 + (-1.0)**j - delta)

    x = np.exp(i * b * w)* psi * s
    y = fft(x)
    C = np.exp(-alpha * k) * np.real(y) / np.pi

    return K, C


def call_price_fft_interpolated( K_query, S0, T, r, q, kappa, theta, sigma, rho, v0, alpha, N, eta):
    """ Price one call by linear interpolation in ln(K) """
    K_grid, C_grid = call_prices_fft( S0, T, r, q, kappa, theta, sigma, rho, v0, alpha, N, eta)
    return float(np.interp(np.log(K_query), np.log(K_grid), C_grid))


def price_group_fft(group_df, params_q, alpha, N, eta):
    """ Price call options with the same S0, T, r and q using a single FFT."""
    S0 = float(group_df["S0"].iloc[0])
    T = float(group_df["T"].iloc[0])
    r = float(group_df["r"].iloc[0])
    q = float(group_df["q"].iloc[0])

    K_grid, C_grid = call_prices_fft(S0, T, r, q, params_q.kappa, params_q.theta, params_q.sigma, params_q.rho,
                                     params_q.v0, alpha, N, eta)
    strikes = group_df["Strike"].to_numpy(dtype=float)

    return np.interp(np.log(strikes), np.log(K_grid), C_grid)


def price_dataframe_fft(df, params_q, alpha, N, eta):
    """ Price all call options in the dataset by grouping them by S0, T, r and q. """
    work = df.reset_index(drop=True)
    result = np.empty(len(work), dtype=float)
    for _, group in work.groupby(["S0", "T", "r", "q"], sort=False):
        result[group.index.to_numpy()] = price_group_fft(group, params_q, alpha, N, eta)

    return result


