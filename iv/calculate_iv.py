"""Black-Scholes pricing and implied volatility inversion using Brent's method."""
from logging import exception

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def bs_price(S, K, T, r, q, sigma, option_type):
    S, K, T, r, q, sigma = map(float, (S, K, T, r, q, sigma))
    option_type = str(option_type).lower()
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        option_price = (S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    elif option_type == "put":
        option_price = (K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1))
    else:
        raise ValueError("option_type must be 'call' or 'put'.")

    return option_price


def price_error(sigma, S, K, T, r, q, target_price, option_type):
    price = bs_price(S, K, T, r, q, sigma, option_type)
    error = price - target_price
    return error


def implied_vol(S, K, T, r, q, target_price, option_type,tol=1e-8, max_iter=100):
    S, K, T, r, q, target_price = map(float, (S, K, T, r, q, target_price))

    sigma_min = 1e-8
    sigma_max = 5.0

    if not np.all(np.isfinite([S, K, T, r, q, target_price])):
        return np.nan

    f_low = price_error(sigma_min, S, K, T, r, q, target_price, option_type)
    f_high = price_error(sigma_max, S, K, T, r, q, target_price, option_type)

    if not np.isfinite(f_low) or not np.isfinite(f_high):
        return np.nan

    if f_low == 0:
        return sigma_min

    if f_high == 0:
        return sigma_max

    if f_low > 0 or f_high < 0:
        return np.nan

    try:
        return brentq(price_error, sigma_min, sigma_max, args=(S, K, T, r, q, target_price, option_type),
                      xtol=tol, rtol=tol, maxiter=max_iter,)
    except (ValueError, RuntimeError):
        return np.nan


def implied_vol_market(S, K, T, r, q, market_option_price, option_type, tol=1e-8, max_iter=100):
    """Calculate market IV from a market option price."""
    return implied_vol(S, K, T, r, q, market_option_price, option_type, tol, max_iter)


def implied_vol_heston(S, K, T, r, q, heston_option_price,option_type, tol=1e-8, max_iter=100):
    """Calculate Black-Scholes IV from a Heston model option price."""
    return implied_vol(S, K, T, r, q, heston_option_price, option_type, tol, max_iter)
