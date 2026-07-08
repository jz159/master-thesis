import numpy as np
import pandas as pd
from numpy.fft import fft

#define  Characteristic function of log(S_T) under Heston model using Little Heston Trap formulation.
def heston_cf_logST_little_trap(u, S0, T, r, q, kappa_star, theta_star, sigma, rho, v0):
    i = 1j
    x0 = np.log(S0)

    a = kappa_star * theta_star
    beta = kappa_star - rho * sigma * i * u
    d = np.sqrt(beta**2 + sigma**2 * (u**2 + i * u))

    # branch choice: enforce Re(d) >= 0
    d = np.where(np.real(d) < 0, -d, d)

    # little trap form
    g = (beta - d) / (beta + d)
    exp_minus_dT = np.exp(-d * T)

    C = (r - q) * i * u * T + (a / sigma ** 2) * (
            (beta - d) * T - 2.0 * np.log((1.0 - g * exp_minus_dT) / (1.0 - g))
    )

    D = ((beta - d) / sigma ** 2) * (
            (1.0 - exp_minus_dT) / (1.0 - g * exp_minus_dT)
    )

    return np.exp(C + D * v0 + i * u * x0)

# define damped Fourier transform psi(u) in Carr-Madan formula.
def carr_madan_psi(u, S0, T, r, q, kappa_star, theta_star, sigma, rho, v0, alpha):
    i = 1j
    shifted_u = u - (alpha + 1.0) * i

    phi = heston_cf_logST_little_trap(
        shifted_u, S0, T, r, q, kappa_star, theta_star, sigma, rho, v0
    )

    denom = (alpha**2 + alpha - u**2) + i * (2.0 * alpha + 1.0) * u
    return np.exp(-r * T) * phi / denom

# calculate call price with fft
def call_prices_fft(
    S0, T, r, q,
    kappa_star, theta_star, sigma, rho, v0,
    alpha=1.5, N=4096, eta=0.25
):
    i = 1j
    v = np.arange(N) * eta
    lam = 2.0 * np.pi / (N * eta)
    b = 0.5 * N * lam
    k = -b + np.arange(N) * lam
    K = np.exp(k)

    psi = carr_madan_psi(
        v, S0, T, r, q,
        kappa_star, theta_star, sigma, rho, v0, alpha
    )

    # Simpson weights: eta/3 * [3 + (-1)^j - delta_{j-1}]
    j = np.arange(1, N + 1)
    delta = np.zeros(N)
    delta[0] = 1.0
    w = (eta / 3.0) * (3.0 + (-1.0)**j - delta)

    x = np.exp(i * b * v) * psi * w
    y = fft(x)

    C = np.exp(-alpha * k) * np.real(y) / np.pi
    return K, C


def call_price_fft_interpolated(
    K_query,
    S0, T, r, q,
    kappa_star, theta_star, sigma, rho, v0,
    alpha=1.25, N=1024, eta=0.05
):
    K_grid, C_grid, _ = call_prices_fft(
        S0, T, r, q,
        kappa_star, theta_star, sigma, rho, v0,
        alpha=alpha, N=N, eta=eta
    )
    return float(np.interp(K_query, K_grid, C_grid))


def put_from_call_parity(C, S0, K, T, r, q):
    return C - S0 * np.exp(-q * T) + K * np.exp(-r * T)

def price_group_fft(group_df, params_q, alpha=1.5, N=1024, eta=0.05):
    S0 = float(group_df["S0"].iloc[0])
    T  = float(group_df["T"].iloc[0])
    r  = float(group_df["r"].iloc[0])
    q  = float(group_df["q"].iloc[0])

    K_grid, C_grid = call_prices_fft(
        S0, T, r, q,
        params_q.kappa_star,
        params_q.theta_star,
        params_q.sigma,
        params_q.rho,
        params_q.v0,
        alpha=alpha, N=N, eta=eta
    )

    strikes = group_df["Strike"].to_numpy()
    types = group_df["Type"].astype(str).str.strip().str.upper().to_numpy()

    model_call = np.interp(strikes, K_grid, C_grid)
    model_price = model_call.copy()

    is_put = np.isin(types, ["P", "PUT"])
    model_price[is_put] = (
        model_call[is_put]
        - S0 * np.exp(-q * T)
        + strikes[is_put] * np.exp(-r * T)
    )

    return model_price

def price_dataframe_fft(df, params_q, alpha=1.5, N=1024, eta=0.05):
    result = pd.Series(index=df.index, dtype=float)

    for exp_date, g in df.groupby("T"):
        prices = price_group_fft(g, params_q, alpha=alpha, N=N, eta=eta)
        result.loc[g.index] = prices

    return result.sort_index().to_numpy()



