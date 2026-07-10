# recover Moment from heston cf
import numpy as np
from pricers.original_heston_little import heston_cf_logST_little_trap
import pandas as pd


# Cumulant generating function: K(z) = log E[e^{z X_T}] = log(phi(-i z))
# X_T = log(S_T)
def cgf(z, S0, T, r, q, kappa_star, theta_star, sigma, rho, v0):
    u = -1j * z
    cf_val = heston_cf_logST_little_trap(u, S0, T, r, q, kappa_star, theta_star, sigma, rho, v0)
    return np.log(cf_val)


# Compute first four cumulants of X_T = log(S_T) using finite differences.
def heston_cumulants(S0,T, r, q, kappa_star, theta_star, sigma, rho, v0, h=1e-5):

# Five points were selected near z=0: −2h,−h,0,h,2h to approximate the first, second, third, and fourth derivatives
    K0   = cgf(0.0,     S0,T, r, q, kappa_star, theta_star, sigma, rho, v0)
    Kp   = cgf(h,       S0,T, r, q, kappa_star, theta_star, sigma, rho, v0)
    Km   = cgf(-h,      S0,T, r, q, kappa_star, theta_star, sigma, rho, v0)
    Kpp  = cgf(2*h,     S0,T, r, q, kappa_star, theta_star, sigma, rho, v0)
    Kmm  = cgf(-2*h,    S0,T, r, q, kappa_star, theta_star, sigma, rho, v0)

    # 1st derivative
    kappa1 = (Kp - Km) / (2*h)

    # 2nd derivative
    kappa2 = (Kp - 2*K0 + Km) / (h**2)

    # 3rd derivative
    kappa3 = (Kpp - 2*Kp + 2*Km - Kmm) / (2*h**3)

    # 4th derivative
    kappa4 = (Kmm - 4*Km + 6*K0 - 4*Kp + Kpp) / (h**4)

    # These should be real up to numerical noise
    return {
        "kappa1": np.real_if_close(kappa1),
        "kappa2": np.real_if_close(kappa2),
        "kappa3": np.real_if_close(kappa3),
        "kappa4": np.real_if_close(kappa4),
    }


def cumulants_to_moments(cumulants):

    k1 = float(np.real(cumulants["kappa1"]))
    k2 = float(np.real(cumulants["kappa2"]))
    k3 = float(np.real(cumulants["kappa3"]))
    k4 = float(np.real(cumulants["kappa4"]))

    variance = k2
    std_dev = np.sqrt(max(k2, 0.0))

    skewness = np.nan
    excess_kurtosis = np.nan
    kurtosis = np.nan

    if k2 > 0:
        skewness = k3 / (k2 ** 1.5)
        excess_kurtosis = k4 / (k2 ** 2)
        kurtosis = excess_kurtosis + 3.0


    return {
        "mean": k1,
        "variance": variance,
        "std_dev": std_dev,
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
        "kurtosis": kurtosis,
    }


from types import SimpleNamespace
import numpy as np
import pandas as pd

params_best = SimpleNamespace(
    kappa_star=4.00627,
    theta_star=0.03782,
    sigma=0.55050,
    rho=-0.69224,
    v0=0.01722
)


from load_data import load_option_data_csv
path = r"C:\Users\urein\Desktop\master arbeit\Pycharmprojekt\data\cleaned_call_only_heston_data.csv"
df = load_option_data_csv(path)

maturity_inputs = (
    df[["S0", "T", "r", "q"]]
    .drop_duplicates()
    .sort_values("T")
    .reset_index(drop=True)
)

print(maturity_inputs)


rows = []

for _, item in maturity_inputs.iterrows():
    S0 = float(item["S0"])
    T = float(item["T"])
    r = float(item["r"])
    q = float(item["q"])

    cums = heston_cumulants(
        S0=S0,
        T=T,
        r=r,
        q=q,
        kappa_star=params_best.kappa_star,
        theta_star=params_best.theta_star,
        sigma=params_best.sigma,
        rho=params_best.rho,
        v0=params_best.v0,
        h=0.02,
    )

    stats = cumulants_to_moments(cums)

    # Your current cumulants are for log(S_T), so shift mean to log-return
    mean_logST = stats["mean"]
    mean_log_return = mean_logST - np.log(S0)

    row = {
        "S0": S0,
        "T": T,
        "r": r,
        "q": q,
        "mean_logST": mean_logST,
        "mean_log_return": mean_log_return,
        "variance": stats["variance"],
        "std_dev": stats["std_dev"],
        "skewness": stats["skewness"],
        "excess_kurtosis": stats["excess_kurtosis"],
        "kurtosis": stats["kurtosis"],
    }

    row.update(cums)

    rows.append(row)

df_results = pd.DataFrame(rows)

# Save cumulant/moment results to CSV
output_path = r"C:\Users\urein\Desktop\master arbeit\Pycharmprojekt\results\heston_cumulants_moments_results.csv"

df_results.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"Results saved to: {output_path}")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print(df_results)

for h_test in [1e-2, 5e-3, 1e-3, 5e-4]:
    cums = heston_cumulants(
        S0=S0,
        T=T,
        r=r,
        q=q,
        kappa_star=params_best.kappa_star,
        theta_star=params_best.theta_star,
        sigma=params_best.sigma,
        rho=params_best.rho,
        v0=params_best.v0,
        h=h_test
    )

    print("h =", h_test, cums)
