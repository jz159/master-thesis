"""
This script calculates the first four cumulants of log(S_T) of July 14, 2026, using Heston parameters calibrated on July 13, 2026.
The calculated variance can be used to construct a variance-matched Black-Scholes model
"""

import numpy as np
import pandas as pd

from pathlib import Path
from types import SimpleNamespace

from data_preparing.load_data import load_option_data_csv
from pricers.original_heston_little import heston_cf_logST_little_trap


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results" / "heston_vs_bs" / "moment"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OPTION_DATA_PATH = DATA_DIR / "26.7.14-call-market.csv"  # option market data on July 14
OUTPUT_PATH = RESULTS_DIR / "heston_0714_cumulants_moments_results.csv"

# Heston parameters calibrated on July 13
params_best = SimpleNamespace(kappa=4.49119, theta=0.04107, sigma=0.97564, rho=-0.67637, v0=0.01855)


def cumulant_gen_func(z, S0, T, r, q, kappa, theta, sigma, rho, v0):
    """Cumulant generating function"""
    w = -1j * z
    cf_val = heston_cf_logST_little_trap(w, S0, T, r, q, kappa, theta, sigma, rho, v0)
    return np.log(cf_val)


def heston_cumulants(S0, T, r, q, kappa, theta, sigma, rho, v0, h=0.02):
    """First four Heston cumulants"""
    K0 = cumulant_gen_func(0.0, S0, T, r, q, kappa, theta, sigma, rho, v0)
    Kp = cumulant_gen_func(h, S0, T, r, q, kappa, theta, sigma, rho, v0)
    Km = cumulant_gen_func(-h, S0, T, r, q, kappa, theta, sigma, rho, v0)
    Kpp = cumulant_gen_func(2.0 * h, S0, T, r, q, kappa, theta, sigma, rho, v0)
    Kmm = cumulant_gen_func(-2.0 * h, S0, T, r, q, kappa, theta, sigma, rho, v0)

    kappa1 = (Kp - Km) / (2.0 * h)  # 1st cumulant
    kappa2 = (Kp - 2.0 * K0 + Km) / (h ** 2)  # 2nd cumulant
    kappa3 = (Kpp - 2.0 * Kp + 2.0 * Km - Kmm) / (2.0 * h ** 3)  # 3rd cumulant
    kappa4 = (Kmm - 4.0 * Km + 6.0 * K0 - 4.0 * Kp + Kpp) / (h ** 4)  # 4th cumulant
    return {"kappa1": np.real_if_close(kappa1), "kappa2": np.real_if_close(kappa2),
        "kappa3": np.real_if_close(kappa3), "kappa4": np.real_if_close(kappa4),}


def cumulants_to_moments(cumulants):
    """Convert cumulants to moments"""
    k1 = float(np.real(cumulants["kappa1"]))
    k2 = float(np.real(cumulants["kappa2"]))
    k3 = float(np.real(cumulants["kappa3"]))
    k4 = float(np.real(cumulants["kappa4"]))

    mean = k1
    variance = k2
    std_dev = np.sqrt(variance)

    skewness = k3 / (k2 ** 1.5)
    excess_kurtosis = k4 / (k2 ** 2)
    kurtosis = excess_kurtosis + 3.0

    return {"mean": mean, "variance": variance, "std_dev": std_dev, "skewness": skewness,
            "excess_kurtosis": excess_kurtosis, "kurtosis": kurtosis}


def calculate_moments_for_0714(input_path, output_path, params, h=0.02):
    """Calculate moments for July 14"""
    input_path = Path(input_path)
    output_path = Path(output_path)
    print()
    print("Calculating Heston moments for July 14 ... \n")
    print(f"July 14 input file: {input_path}")
    print("Calibrated Heston parameters (from July 13): ")
    print(f"- kappa = {params.kappa}")
    print(f"- theta = {params.theta}")
    print(f"- sigma = {params.sigma}")
    print(f"- rho = {params.rho}")
    print(f"- v0 = {params.v0}")

    df = load_option_data_csv(str(input_path))  # data of July 14

    # Convert required columns to numeric
    required_columns = ["S0", "T", "r", "q"]
    for col in required_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Calculate each unique (S0, T, r, q) combination once
    maturity_inputs = df[required_columns].drop_duplicates().sort_values(by=["T", "S0", "r", "q"]).reset_index(drop=True)
    print("Number of unique: " f"(S0, T, r, q) combinations: " f"{len(maturity_inputs)}")

    # Calculate Heston moments
    rows = []
    for _, item in maturity_inputs.iterrows():
        S0 = float(item["S0"])
        T = float(item["T"])
        r = float(item["r"])
        q = float(item["q"])
        cumulants = heston_cumulants(S0, T, r, q, params.kappa, params.theta, params.sigma, params.rho, params.v0, h)
        moments = cumulants_to_moments(cumulants)
        mean_logST = moments["mean"]
        mean_log_return = mean_logST - np.log(S0)  # log(S_T / S0) = log(S_T) - log(S0)

        row = {"calibration_date": "0713", "pricing_date": "0714",  # Dates
               "S0": S0, "T": T, "r": r, "q": q,  # Market inputs
               "finite_difference_h": h,  # Numerical setting
               # Moments
               "mean_logST": mean_logST, "mean_log_return": mean_log_return,
               "variance": moments["variance"], "std_dev": moments["std_dev"],
               "skewness": moments["skewness"],
               "excess_kurtosis": moments["excess_kurtosis"],
               "kurtosis": moments["kurtosis"],
               # Cumulants
               "kappa1": float(np.real(cumulants["kappa1"])),
               "kappa2": float(np.real(cumulants["kappa2"])),
               "kappa3": float(np.real(cumulants["kappa3"])),
               "kappa4": float(np.real(cumulants["kappa4"])),
        }
        rows.append(row)

    df_results = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(output_path, index=False, encoding="utf-8-sig")
    print("\nJuly 14 Heston moments saved to: " f'{output_path}')

    return df_results


def main():
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)

    # Calculate moments for July 14
    calculate_moments_for_0714(OPTION_DATA_PATH, OUTPUT_PATH, params=params_best, h=0.02)
    print("Results: Please check the saved csv")


if __name__ == "__main__":
    main()
