import numpy as np
from scipy.integrate import quad


def heston_cf_logST_little_trap(w, S0, T, r, q, kappa, theta, sigma, rho, v0):
    """
    Characteristic function for ln(S_T)
    Little Heston Trap representation
    """
    i = 1j
    d = np.sqrt((rho * sigma * i * w - kappa)**2 + sigma**2 * (i * w + w**2))

    # Choose the branch with Re(d) >= 0
    d = np.where(np.real(d) < 0, -d, d)

    # Little Heston Trap
    g = ((kappa - rho * sigma * i * w - d) / (kappa - rho * sigma * i * w + d))

    exp_dT = np.exp(-d * T)

    C = (i * w * (r-q) * T + (kappa * theta / sigma**2) *
        ((kappa - rho * sigma * i * w - d) * T - 2.0 * np.log((1.0 - g * exp_dT) / (1.0 - g))))

    D = ((kappa - rho * sigma * i * w - d) / sigma**2) * ((1.0 - exp_dT) / (1.0 - g * exp_dT))

    # Characteristic function of ln(S_T)
    return np.exp(C + D * v0 + i * w * np.log(S0))


def integrand_P1(w, S0, K, T, r, q, kappa, theta, sigma, rho, v0):
    i = 1j
    lnK = np.log(K)

    phi = heston_cf_logST_little_trap(w - i, S0, T, r, q, kappa, theta, sigma, rho, v0)
    phi_minus_i = S0 * np.exp((r - q) * T)

    result = np.real(np.exp(-i * w * lnK) * phi / (i * w * phi_minus_i))

    return result


def integrand_P2(w, S0, K, T, r, q, kappa, theta, sigma, rho, v0):
    i = 1j
    lnK = np.log(K)

    phi = heston_cf_logST_little_trap(w, S0, T, r, q, kappa, theta, sigma, rho, v0)

    result = np.real(np.exp(-i * w * lnK) * phi / (i * w))

    return result


def heston_call_price(S0, K, T, r, q, kappa, theta, sigma, rho, v0, U, eps, quad_limit, epsabs, epsrel):
    """Heston semi-closed-form call price."""

    # Numerical integration for P1
    integral_P1, _ = quad(integrand_P1, eps, U, args=(S0, K, T, r, q, kappa, theta, sigma, rho, v0), epsabs=epsabs,
                          epsrel=epsrel, limit=quad_limit)
    # Numerical integration for P2
    integral_P2, _ = quad(integrand_P2, eps, U, args=(S0, K, T, r, q, kappa, theta, sigma, rho, v0), epsabs=epsabs,
                          epsrel=epsrel, limit=quad_limit)

    P1 = 0.5 + integral_P1 / np.pi
    P2 = 0.5 + integral_P2 / np.pi
    # Call option price
    C0 = (S0 * np.exp(-q * T) * P1 - K * np.exp(-r * T) * P2)
    return C0


def price_dataframe_heston(df,params_q,U,eps, quad_limit, epsabs, epsrel):
    """ Price one observation from the dataset """
    # Call options only.
    return np.array([heston_call_price(float(row.S0), float(row.Strike), float(row.T), float(row.r), float(row.q),
                                       params_q.kappa, params_q.theta, params_q.sigma, params_q.rho, params_q.v0,
                                       U, eps, quad_limit, epsabs, epsrel) for row in df.itertuples(index=False)], dtype=float)