import numpy as np


def heston_cf(w, T, r, q, kappa, theta, sigma, rho, v0):
    """
    Characteristic function of log-return part under Heston
    ϕhes(ω;u0)=exp(iωrτ+D(τ,ω)v+C(τ,ω))
    """
    i = 1j
    d = np.sqrt((rho * sigma * i * w - kappa)**2 + sigma**2 * (i * w + w**2))
    # use g2 the little heston trip
    g = (kappa - rho * sigma * i * w - d) / (kappa - rho * sigma * i * w + d)
    exp_dT = np.exp(-d * T)

    C = (kappa * theta / sigma**2) * ((kappa - rho * sigma * i * w - d) * T - 2.0 * np.log((1 - g * exp_dT) / (1 - g)))

    D = ((kappa - rho * sigma * i * w - d) / sigma**2) * ((1 - exp_dT) / (1 - g * exp_dT))

    # risk-neutral drift part for x = ln(S0/K)
    return np.exp(i * w * (r - q) * T + C + D * v0)


def ChiPsi_simple(a, b, c, d, N):
    """define Chi_k(c,d) and Psi_k(c,d) used in COS payoff coefficients"""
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


def Uk_put(a, b, N):
    """ payoff coefficient Uk for put """
    if a >= 0.0:
        return np.zeros(N)

    c = a
    d = min(0.0, b)

    chi, psi = ChiPsi_simple(a, b, c, d, N)

    return 2.0 / (b - a) * (-chi + psi)


def Uk_call(a, b, N):
    """ Uk for call """
    if b <= 0.0:
        return np.zeros(N)

    c = max(0.0, a)
    d = b

    chi, psi = ChiPsi_simple(a, b, c, d, N)

    return 2.0 / (b - a) * (chi - psi)


def truncation_range_heston(T, r, q, kappa, theta, sigma, rho, v0, L=12):
    """  cumulants c1, c2 for Heston model """
    mu = r - q
    c1 = mu * T + (1 - np.exp(-kappa * T)) * (theta - v0) / (2 * kappa) - 0.5 * theta * T
    c2 = 1.0 / (8 * kappa**3)* (sigma * T * kappa * np.exp(-kappa * T) * (v0 - theta) * (8 * kappa * rho - 4 * sigma) +
                                kappa * rho * sigma * (1 - np.exp(-kappa * T)) * (16 * theta - 8 * v0) +
                                2 * theta * kappa * T * (-4 * kappa * rho * sigma + sigma**2 + 4 * kappa**2) +
                                sigma**2 * ((theta - 2 * v0) * np.exp(-2 * kappa * T) + theta * (6 * np.exp(-kappa * T) - 7) + 2 * v0) +
                                8 * kappa**2 * (v0 - theta) * (1 - np.exp(-kappa * T)))

    a = c1 - L * np.sqrt(abs(c2))
    b = c1 + L * np.sqrt(abs(c2))
    return a, b


def cos_price_heston_put(S0, K, T, r, q, kappa, theta, sigma, rho, v0, N=256, L=12):
    """ pricing function """
    i = 1j
    x = np.log(S0 / K)

    # use the Heston truncation range from the paper
    a, b = truncation_range_heston(T, r, q, kappa, theta, sigma, rho, v0,L=L)

    # frequency grid
    k = np.arange(N)
    u = k * np.pi / (b - a)

    # characteristic function values
    phi = heston_cf(u, T, r, q, kappa, theta, sigma, rho, v0)

    # payoff coefficients
    Uk = Uk_put(a, b, N)

    # first term adjustment
    Uk[0] *= 0.5

    # COS summation
    mat = phi * Uk * np.exp(i * u * (x - a))
    price = K * np.exp(-r * T) * np.real(np.sum(mat))

    return price


def cos_price_heston_call(S0, K, T, r, q, kappa, theta, sigma, rho, v0, N=256, L=12):
    """
    define pricing function for call
    direct COS call pricing
    """
    i = 1j
    x = np.log(S0 / K)

    # use the Heston truncation range from the paper
    a, b = truncation_range_heston(T, r, q, kappa, theta, sigma, rho, v0, L)

    # frequency grid
    k = np.arange(N)
    u = k * np.pi / (b - a)

    # characteristic function values
    phi = heston_cf(u, T, r, q, kappa, theta, sigma, rho, v0)

    # payoff coefficients
    Uk = Uk_call(a, b, N)

    # first term adjustment
    Uk[0] *= 0.5

    # COS summation
    mat = phi * Uk * np.exp(i * u * (x - a))
    price = K * np.exp(-r * T) * np.real(np.sum(mat))

    return price


def price_dataframe_cos(df, params, N=256, L=12):
    prices = []
    for _, row in df.iterrows():
        S0 = row["S0"]
        K = row["Strike"]
        T = row["T"]
        r = row["r"]
        q = row["q"]

        option_type = str(row["Type"]).strip().lower()

        if option_type == "put":
            pricing_function = cos_price_heston_put
        elif option_type == "call":
            pricing_function = cos_price_heston_call
        else:
            raise ValueError(f"Unknown option type: {row['Type']!r}")

        price = pricing_function( S0, K, T, r, q, params.kappa,params.theta, params.sigma, params.rho, params.v0, N, L)
        prices.append(price)

    return np.asarray(prices, dtype=float)