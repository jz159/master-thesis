import numpy as np
from scipy.integrate import quad

def original_heston(u,S0,T,r,q,kappa_star,theta_star,sigma,rho,v0):
    i=1j
    x0=np.log(S0)
    a = kappa_star * theta_star
    
    beta = kappa_star - rho * sigma * i * u
    d = np.sqrt(beta ** 2 + sigma ** 2 * (u ** 2 + i * u))

    # branch choice: enforce Re(d) >= 0 elementwise
    d = np.where(np.real(d) < 0, -d, d)

    g = (beta + d) / (beta - d)
    exp_dT = np.exp(d * T)

    C = (r - q) * i * u * T + (a / sigma ** 2) * (
            (beta + d) * T
            - 2.0 * np.log((1.0 - g * exp_dT) / (1.0 - g))
    )

    D = ((beta + d) / sigma ** 2) * (
            (1.0 - exp_dT) / (1.0 - g * exp_dT)
    )

    return np.exp(C + D * v0 + i * u * x0)


## the little heston trip
def heston_cf_logST_little_trap(u, S0, T, r, q, kappa_star, theta_star, sigma, rho, v0):
    i = 1j
    x0 = np.log(S0)
    a = kappa_star * theta_star

    beta = kappa_star - rho * sigma * i * u
    d = np.sqrt(beta**2 + sigma**2 * (u**2 + i * u))

    # branch choice: enforce Re(d) >= 0 elementwise
    d = np.where(np.real(d) < 0, -d, d)

    g = (beta - d) / (beta + d)
    exp_minus_dT = np.exp(-d * T)

    C = (r - q) * i * u * T + (a / sigma**2) * (
        (beta - d) * T
        - 2.0 * np.log((1.0 - g * exp_minus_dT) / (1.0 - g))
    )

    D = ((beta - d) / sigma**2) * (
        (1.0 - exp_minus_dT) / (1.0 - g * exp_minus_dT)
    )

    return np.exp(C + D * v0 + i * u * x0)

# define P1, P2
def heston_call_price_from_cf(cf_func, S0, K, T, r, q, kappa_star, theta_star, sigma, rho, v0, U=200.0, eps=1e-8, quad_limit=200):
    i = 1j
    lnK = np.log(K)

    phi = lambda z: cf_func(z, S0, T, r, q,kappa_star, theta_star, sigma, rho, v0)

    phi_minus_i = S0 * np.exp((r - q) * T)

    def integrand_P2(u):
        return np.real(np.exp(-i * u * lnK) * phi(u) / (i * u))

    def integrand_P1(u):
        return np.real(np.exp(-i * u * lnK) * phi(u - i) / (i * u * phi_minus_i))

    P1 = 0.5 + (1.0 / np.pi) * quad(integrand_P1, eps, U, limit=quad_limit)[0]

    P2 = 0.5 + (1.0 / np.pi) * quad(integrand_P2, eps, U, limit=quad_limit)[0]

    call = S0 * np.exp(-q * T) * P1 - K * np.exp(-r * T) * P2

    return float(np.real(call))


def heston_call_price_original(S0, K, T, r, q,kappa_star, theta_star, sigma, rho, v0,U=200.0, eps=1e-8, quad_limit=200):
    return heston_call_price_from_cf(
        original_heston,
        S0, K, T, r, q,
        kappa_star, theta_star, sigma, rho, v0,
        U=U, eps=eps, quad_limit=quad_limit
    )


def heston_call_price_little_trap(S0, K, T, r, q,kappa_star, theta_star, sigma, rho, v0,U=200.0, eps=1e-8, quad_limit=200):
    return heston_call_price_from_cf(
        heston_cf_logST_little_trap,
        S0, K, T, r, q,
        kappa_star, theta_star, sigma, rho, v0,
        U=U, eps=eps, quad_limit=quad_limit
    )

## compute pirce with original heston
def price_one_row_original_heston(row, params_q, U=200.0, eps=1e-8, quad_limit=200):
    S0 = float(row["S0"])
    K = float(row["Strike"])
    T = float(row["T"])
    r = float(row["r"])
    q = float(row["q"])

    C = heston_call_price_original(
        S0=S0, K=K, T=T, r=r, q=q,
        kappa_star=params_q.kappa_star,
        theta_star=params_q.theta_star,
        sigma=params_q.sigma,
        rho=params_q.rho,
        v0=params_q.v0,
        U=U,
        eps=eps,
        quad_limit=quad_limit
    )

    return C

## compute price with the little heston trip
def price_one_row_little_trap(row, params_q, U=200.0, eps=1e-8, quad_limit=200):
    S0 = float(row["S0"])
    K = float(row["Strike"])
    T = float(row["T"])
    r = float(row["r"])
    q = float(row["q"])

    C = heston_call_price_little_trap(
        S0=S0, K=K, T=T, r=r, q=q,
        kappa_star=params_q.kappa_star,
        theta_star=params_q.theta_star,
        sigma=params_q.sigma,
        rho=params_q.rho,
        v0=params_q.v0,
        U=U,
        eps=eps,
        quad_limit=quad_limit
    )

    return C