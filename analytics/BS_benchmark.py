import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from types import SimpleNamespace
from analytics.calculate_iv import bs_price

from load_data import load_option_data_csv
from pricers.COS import cos_price_heston_call_direct


# =========================
# 1. Define functions
# =========================

def compute_sigma_bs_from_variance(variance, T):
    """
    Match Black-Scholes total variance to Heston log-return variance:
        sigma_BS^2 * T = Var_Heston(log S_T)
    """
    variance = float(variance)
    T = float(T)

    if T <= 0:
        raise ValueError(f"T must be positive. Got T={T}")

    if variance <= 0:
        raise ValueError(f"Variance must be positive. Got variance={variance}")

    return np.sqrt(variance / T)


def load_bs_sigma_from_heston_moments(csv_path):
    """
    Read saved Heston moments CSV and add matched BS sigma.
    The CSV should contain columns: S0, T, r, q, variance.
    """
    df_sigma = pd.read_csv(csv_path)

    required_cols = ["S0", "T", "r", "q", "variance"]
    missing_cols = [col for col in required_cols if col not in df_sigma.columns]

    if missing_cols:
        raise ValueError(f"Missing columns in moments CSV: {missing_cols}")

    df_sigma["variance"] = pd.to_numeric(df_sigma["variance"], errors="coerce")
    df_sigma["T"] = pd.to_numeric(df_sigma["T"], errors="coerce")

    df_sigma["sigma_bs_matched"] = df_sigma.apply(
        lambda row: compute_sigma_bs_from_variance(
            variance=row["variance"],
            T=row["T"]
        ),
        axis=1
    )

    return df_sigma


def bs_call_price(S0, K, T, r, q, sigma):
    price, _ = bs_price(S0, K, T, r, q, sigma, "call")
    return price

def price_dataframe_cos(df, params, N=256):
    """
    Price call options under Heston using COS.
    Your data appears to be call-only, so this uses cos_price_heston_call_direct.
    """
    prices = []

    for _, row in df.iterrows():
        S0 = row["S0"]
        K = row["Strike"]
        T = row["T"]
        r = row["r"]
        q = row["q"]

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


def add_bs_sigma_to_options(df_options, df_sigma):
    """
    Merge matched BS sigma into option dataframe.
    """
    df_compare = df_options.merge(
        df_sigma[["S0", "T", "r", "q", "variance", "sigma_bs_matched"]],
        on=["S0", "T", "r", "q"],how="left")

    if df_compare["sigma_bs_matched"].isna().any():
        print("Warning: Some rows did not match by S0, T, r, q.")
        print(
            df_compare[df_compare["sigma_bs_matched"].isna()]
            [["S0", "T", "r", "q"]]
            .drop_duplicates()
        )

    return df_compare


def price_dataframe_bs_matched(df):
    """
    Price call options using matched BS sigma.
    """
    prices = []

    for _, row in df.iterrows():
        price = bs_call_price(
            S0=row["S0"],
            K=row["Strike"],
            T=row["T"],
            r=row["r"],
            q=row["q"],
            sigma=row["sigma_bs_matched"]
        )
        prices.append(price)

    return np.array(prices)


def plot_heston_minus_bs_by_strike(df_compare, save_dir=None):
    """
    Plot Heston price minus matched BS price by strike for each maturity.
    """
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    for T in sorted(df_compare["T"].unique()):
        temp = df_compare[df_compare["T"] == T].sort_values("Strike")

        plt.figure(figsize=(8, 5))
        plt.axhline(0.0, linestyle="--", linewidth=1)

        plt.plot(temp["Strike"],temp["heston_minus_bs"],marker="o",linestyle="-",label="Heston price - matched BS price")

        plt.xlabel("Strike")
        plt.ylabel("Price difference")
        plt.title(f"Heston minus matched BS price, T = {T:.4f}")
        plt.legend()
        plt.grid(True)

        if save_dir is not None:
            filename = f"heston_minus_bs_T_{T:.4f}.png".replace(".", "_")
            plt.savefig(os.path.join(save_dir, filename),dpi=300,bbox_inches="tight")

        plt.show()

##compute risk neutral moment of bs model

def compute_bs_logST_moments(df_sigma):
    """
    Compute Black-Scholes risk-neutral moments for X_T = ln(S_T).

    sigma_BS is matched by:
        sigma_BS^2 * T = Var_Heston(ln S_T)

    Under Black-Scholes:
        ln(S_T) ~ N(
            ln(S0) + (r - q - 0.5 * sigma_BS^2) * T,
            sigma_BS^2 * T
        )
    """

    df_bs = df_sigma.copy()

    for col in ["S0", "T", "r", "q", "variance", "sigma_bs_matched"]:
        df_bs[col] = pd.to_numeric(df_bs[col], errors="coerce")

    # Mean of X_T = ln(S_T)
    df_bs["bs_mean_logST"] = (np.log(df_bs["S0"]) + (df_bs["r"] - df_bs["q"] - 0.5 * df_bs["sigma_bs_matched"] ** 2) * df_bs["T"])

    # Variance of X_T = ln(S_T)
    df_bs["bs_variance_logST"] = (df_bs["sigma_bs_matched"] ** 2 * df_bs["T"])

    # Standard deviation
    df_bs["bs_std_dev_logST"] = np.sqrt(df_bs["bs_variance_logST"])

    # Central moments of ln(S_T)
    df_bs["bs_central_moment_2_logST"] = df_bs["bs_variance_logST"]
    df_bs["bs_central_moment_3_logST"] = 0.0
    df_bs["bs_central_moment_4_logST"] = (
        3.0 * df_bs["bs_variance_logST"] ** 2
    )

    # Standardized moments
    df_bs["bs_skewness_logST"] = 0.0
    df_bs["bs_kurtosis_logST"] = 3.0
    df_bs["bs_excess_kurtosis_logST"] = 0.0

    bs_cols = ["S0","T","r","q","sigma_bs_matched","bs_mean_logST","bs_variance_logST","bs_std_dev_logST","bs_central_moment_2_logST",
        "bs_central_moment_3_logST","bs_central_moment_4_logST","bs_skewness_logST","bs_kurtosis_logST","bs_excess_kurtosis_logST",]

    return df_bs[bs_cols].copy()



def main():
    # =========================
    # 2. Inputs
    # =========================

    params_best = SimpleNamespace(
        kappa_star=2.99742,
        theta_star=0.04520,
        sigma=0.52052,
        rho=-0.84539,
        v0=0.01769
    )

    option_path = r"C:\Users\urein\Desktop\master arbeit\Pycharmprojekt\data\cleaned_call_only_heston_data.csv"
    moments_path = r"C:\Users\urein\Desktop\master arbeit\Pycharmprojekt\results\heston_cumulants_moments_results.csv"



    output_compare_path = r"C:\Users\urein\Desktop\master arbeit\Pycharmprojekt\data\price_comparison_market_heston_bs.csv"
    summary_path = r"C:\Users\urein\Desktop\master arbeit\Pycharmprojekt\data\price_error_summary_heston_bs.csv"
    plot_dir = r"C:\Users\urein\Desktop\master arbeit\Pycharmprojekt\figures\heston_bs_price_difference"
    bs_moments_path = r"C:\Users\urein\Desktop\master arbeit\Pycharmprojekt\results\bs_logST_moments_results.csv"

    # =========================
    # Load data
    # =========================

    df_options = load_option_data_csv(option_path)
    df_sigma = load_bs_sigma_from_heston_moments(moments_path)

    # =========================
    # Compute BS moments for ln(S_T)
    # =========================

    df_bs_moments = compute_bs_logST_moments(df_sigma)

    df_bs_moments.to_csv(
        bs_moments_path,
        index=False,
        encoding="utf-8-sig"
    )

    df_compare = add_bs_sigma_to_options(df_options, df_sigma)
    # =========================
    # Compute prices
    # =========================

    df_compare["heston_price"] = price_dataframe_cos(df_compare,params_best,N=256)

    df_compare["bs_price_matched"] = price_dataframe_bs_matched(df_compare)

    # =========================
    # Price comparison table
    # =========================

    market_col = "Mid"

    df_compare["heston_error"] = df_compare["heston_price"] - df_compare[market_col]
    df_compare["bs_error"] = df_compare["bs_price_matched"] - df_compare[market_col]

    df_compare["heston_abs_error"] = df_compare["heston_error"].abs()
    df_compare["bs_abs_error"] = df_compare["bs_error"].abs()

    df_compare["heston_minus_bs"] = (
        df_compare["heston_price"] - df_compare["bs_price_matched"]
    )

    price_comparison_cols = [
        "Strike",
        "T",
        market_col,
        "heston_price",
        "bs_price_matched",
        "heston_error",
        "bs_error",
        "heston_abs_error",
        "bs_abs_error",
        "sigma_bs_matched",
    ]

    price_comparison = df_compare[price_comparison_cols].copy()

    price_comparison = price_comparison.rename(columns={
        market_col: "market_price",
        "bs_price_matched": "bs_price",
        "heston_error": "heston_error_vs_market",
        "bs_error": "bs_error_vs_market",
        "heston_abs_error": "heston_abs_error_vs_market",
        "bs_abs_error": "bs_abs_error_vs_market",
    })

    price_comparison.to_csv(output_compare_path, index=False, encoding="utf-8-sig")

    print(price_comparison.head())
    print(f"Saved price comparison table to: {output_compare_path}")

    # =========================
    # 6. Summary table
    # =========================

    summary = pd.DataFrame({
        "Model": ["Heston COS", "Matched Black-Scholes"],
        "RMSE vs Market": [
            np.sqrt(np.nanmean(df_compare["heston_error"] ** 2)),
            np.sqrt(np.nanmean(df_compare["bs_error"] ** 2)),
        ],
        "MAE vs Market": [
            np.nanmean(df_compare["heston_abs_error"]),
            np.nanmean(df_compare["bs_abs_error"]),
        ],
        "Mean Error vs Market": [
            np.nanmean(df_compare["heston_error"]),
            np.nanmean(df_compare["bs_error"]),
        ],
        "Max Absolute Error": [
            np.nanmax(df_compare["heston_abs_error"]),
            np.nanmax(df_compare["bs_abs_error"]),
        ],
    })

    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(summary)
    print(f"Saved summary to: {summary_path}")

    # =========================
    # 7. Plot Heston - BS price difference
    # =========================

    plot_heston_minus_bs_by_strike(df_compare, save_dir=plot_dir)

if __name__ == "__main__":
    main()