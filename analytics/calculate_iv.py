import numpy as np
from scipy.stats import norm
import pandas as pd


def bs_price(S, K, T, r, q, sigma, option_type):

    S, K, T, r, q, sigma = map(float, (S, K, T, r, q, sigma))

    # d1, d2
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    # price
    if option_type == "call":
        option_price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        option_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    # calculate vega
    option_vega = S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)

    return option_price, option_vega


# Compute the Black-Scholes implied volatility for a given target option price
# using the Newton-Raphson method.
def implied_vol_newton(S, K, T, r, q, target_price, option_type,sigma0=0.2, tol=1e-8, max_iter=100):
    sigma = sigma0

    for i in range(max_iter):
        option_price, option_vega = bs_price(S, K, T, r, q, sigma, option_type)

        price_diff = option_price - target_price
        if abs(price_diff) < tol:
            return sigma

        if option_vega <= 0:
            return None
        else:
            sigma = sigma - price_diff / option_vega

    return np.nan

# Compute the market implied volatility from the observed market option price.
def implied_vol_market(S, K, T, r, q, market_option_price,option_type,sigma0=0.2, tol=1e-8, max_iter=100):
    return implied_vol_newton(
        S, K, T, r, q,
        target_price=market_option_price,
        option_type=option_type,
        sigma0=sigma0, tol=tol, max_iter=max_iter
    )

# Compute the Heston-implied volatility from the Heston model option price.
def implied_vol_heston(S, K, T, r, q, heston_option_price,option_type, sigma0=0.2, tol=1e-8, max_iter=100):
    return implied_vol_newton(
        S, K, T, r, q,
        target_price=heston_option_price,
        option_type=option_type,
        sigma0=sigma0, tol=tol, max_iter=max_iter
    )


