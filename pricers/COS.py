import numpy as np

# define Characteristic function of log-return part under Heston
# ϕhes(ω;u0)=exp(iωrτ+D(τ,ω)v+C(τ,ω))
def heston_cf(u, T, r, q, kappa_star, theta_star, sigma, rho, v0):
    i = 1j

    d = np.sqrt((rho * sigma * i * u - kappa_star)**2 + sigma**2 * (i * u + u**2))
    # use g2 the little heston trip
    g = (kappa_star - rho * sigma * i * u - d) / (kappa_star - rho * sigma * i * u + d)

    exp_dT = np.exp(-d * T)

    C = (kappa_star * theta_star / sigma**2) * (
        (kappa_star - rho * sigma * i * u - d) * T
        - 2.0 * np.log((1 - g * exp_dT) / (1 - g))
    )

    D = ((kappa_star - rho * sigma * i * u - d) / sigma**2) * (
        (1 - exp_dT) / (1 - g * exp_dT)
    )

    # risk-neutral drift part for x = ln(S0/K)
    return np.exp(i * u * (r - q) * T + C + D * v0)


# define Chi_k(c,d) and Psi_k(c,d) used in COS payoff coefficients.
def ChiPsi_simple(a, b, c, d, N):
    chi = np.zeros(N)
    psi = np.zeros(N)

    for k in range(N):
        u = k * np.pi / (b - a)

        # psi_k
        if k == 0:
            psi[k] = d - c
        else:
            psi[k] = (np.sin(u * (d - a)) - np.sin(u * (c - a))) / u

        # chi_k
        term_d = np.exp(d) * (np.cos(u * (d - a)) + u * np.sin(u * (d - a)))
        term_c = np.exp(c) * (np.cos(u * (c - a)) + u * np.sin(u * (c - a)))
        chi[k] = (term_d - term_c) / (1 + u**2)

    return chi, psi


# payoff coefficient Uk for put
def Uk_put(a, b, N):
    if a >= 0.0:
        return np.zeros(N)

    c = a
    d = min(0.0, b)

    chi, psi = ChiPsi_simple(a, b, c, d, N)

    return 2.0 / (b - a) * (-chi + psi)



# Uk for call
def Uk_call(a, b, N):
    if b <= 0.0:
        return np.zeros(N)

    c = max(0.0, a)
    d = b

    chi, psi = ChiPsi_simple(a, b, c, d, N)

    return 2.0 / (b - a) * (chi - psi)


# define cumulants c1, c2 for Heston model
# this follows the paper's Heston-specific truncation:
# [a,b] = [c1 - 12*sqrt(|c2|), c1 + 12*sqrt(|c2|)]
def truncation_range_heston(T, r, q, kappa_star, theta_star, sigma, rho, v0,L=12):
    mu = r - q

    c1 = (
        mu * T
        + (1 - np.exp(-kappa_star * T)) * (theta_star - v0) / (2 * kappa_star)
        - 0.5 * theta_star * T
    )

    c2 = (
        1.0 / (8 * kappa_star**3)
        * (
            sigma * T * kappa_star * np.exp(-kappa_star * T) * (v0 - theta_star) * (8 * kappa_star * rho - 4 * sigma)
            + kappa_star * rho * sigma * (1 - np.exp(-kappa_star * T)) * (16 * theta_star - 8 * v0)
            + 2 * theta_star * kappa_star * T * (-4 * kappa_star * rho * sigma + sigma**2 + 4 * kappa_star**2)
            + sigma**2 * (
                (theta_star - 2 * v0) * np.exp(-2 * kappa_star * T)
                + theta_star * (6 * np.exp(-kappa_star * T) - 7)
                + 2 * v0
            )
            + 8 * kappa_star**2 * (v0 - theta_star) * (1 - np.exp(-kappa_star * T))
        )
    )

    a = c1 - L * np.sqrt(abs(c2))
    b = c1 + L * np.sqrt(abs(c2))
    return a, b


# define pricing function
def cos_price_heston_put(S0, K, T, r, q, kappa_star, theta_star, sigma, rho, v0, N=256,L=12):
    i = 1j
    x = np.log(S0 / K)

    # use the Heston truncation range from the paper
    a, b = truncation_range_heston(T, r, q, kappa_star, theta_star, sigma, rho, v0,L=L)

    # frequency grid
    k = np.arange(N)
    u = k * np.pi / (b - a)

    # characteristic function values
    phi = heston_cf(u, T, r, q, kappa_star, theta_star, sigma, rho, v0)

    # payoff coefficients
    Uk = Uk_put(a, b, N)

    # first term adjustment
    Uk[0] *= 0.5

    # COS summation
    mat = phi * Uk * np.exp(i * u * (x - a))
    price = K * np.exp(-r * T) * np.real(np.sum(mat))

    return price


# define pricing function for call
# direct COS call pricing
def cos_price_heston_call_direct(S0, K, T, r, q, kappa_star, theta_star, sigma, rho, v0, N=256,L=12):
    i = 1j
    x = np.log(S0 / K)

    # use the Heston truncation range from the paper
    a, b = truncation_range_heston(T, r, q, kappa_star, theta_star, sigma, rho, v0,L=L)

    # frequency grid
    k = np.arange(N)
    u = k * np.pi / (b - a)

    # characteristic function values
    phi = heston_cf(u, T, r, q, kappa_star, theta_star, sigma, rho, v0)

    # payoff coefficients
    Uk = Uk_call(a, b, N)

    # first term adjustment
    Uk[0] *= 0.5

    # COS summation
    mat = phi * Uk * np.exp(i * u * (x - a))
    price = K * np.exp(-r * T) * np.real(np.sum(mat))

    return price

def price_dataframe_cos(df, params,N=256, L=12):
    prices = []

    for _, row in df.iterrows():
        S0 = row["S0"]
        K = row["Strike"]
        T = row["T"]
        r = row["r"]
        q = row["q"]
        option_type = row["Type"]

        if option_type.lower() == "put":
            price = cos_price_heston_put(
                S0, K, T, r, q,
                params.kappa_star,
                params.theta_star,
                params.sigma,
                params.rho,
                params.v0,
                N=N
            )
        else:
            price = cos_price_heston_call_direct(
                S0, K, T, r, q,
                params.kappa_star,
                params.theta_star,
                params.sigma,
                params.rho,
                params.v0,
                N=N
            )

        prices.append(price)

    return np.array(prices)


