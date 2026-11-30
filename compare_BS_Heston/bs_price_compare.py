""""
This script compare Heston and variance-matched Black-Scholes models using market call from July 14, 2026.
Apply Heston parameters calibrated on July 13, 2026.
Evaluate pricing errors (MAE, MAPE, MPE) across different moneyness ranges and maturities.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from iv.calculate_iv import bs_price
from data_preparing.load_data import load_option_data_csv
from pricers.COS import price_dataframe_cos


def load_bs_sigma_from_heston_moments(csv_path):
    df_sigma = pd.read_csv(csv_path)
    df_sigma["sigma_bs_matched"] = np.sqrt(df_sigma["variance"] / df_sigma["T"])
    return df_sigma


def add_bs_sigma_to_options(df_options, df_sigma):
    df_options = df_options.copy()
    df_sigma = df_sigma.copy()

    df_options["T_key"] = np.rint(df_options["T"] * 365).astype(int)
    df_sigma["T_key"] = np.rint(df_sigma["T"] * 365).astype(int)

    df_compare = df_options.merge(df_sigma[["T_key", "variance", "sigma_bs_matched"]],
        on="T_key", how="left",validate="many_to_one")

    return df_compare.drop(columns="T_key")


def price_dataframe_bs_matched(df):
    prices = []

    for _, row in df.iterrows():
        price = bs_price(row["S0"],row["Strike"],row["T"],row["r"],row["q"],row["sigma_bs_matched"],"call")
        prices.append(price)

    return np.array(prices)


def compute_bs_logST_moments(df_sigma):
    df_bs = df_sigma.copy()

    numeric_cols = ["S0","T","r","q","variance","sigma_bs_matched"]

    for col in numeric_cols:
        df_bs[col] = pd.to_numeric(df_bs[col],errors="coerce")

    sigma_squared = df_bs["sigma_bs_matched"] ** 2

    df_bs["bs_mean_logST"] = ( np.log(df_bs["S0"])+ (df_bs["r"] - df_bs["q"] - 0.5 * sigma_squared) * df_bs["T"])

    df_bs["bs_variance_logST"] = (sigma_squared * df_bs["T"])

    df_bs["bs_std_dev_logST"] = np.sqrt(df_bs["bs_variance_logST"])

    df_bs["bs_central_moment_2_logST"] = (df_bs["bs_variance_logST"])

    df_bs["bs_central_moment_3_logST"] = 0.0

    df_bs["bs_central_moment_4_logST"] = (3.0 * df_bs["bs_variance_logST"] ** 2)

    df_bs["bs_skewness_logST"] = 0.0
    df_bs["bs_kurtosis_logST"] = 3.0
    df_bs["bs_excess_kurtosis_logST"] = 0.0

    bs_cols = ["S0","T","r","q","sigma_bs_matched","bs_mean_logST","bs_variance_logST","bs_std_dev_logST","bs_central_moment_2_logST",
"bs_central_moment_3_logST","bs_central_moment_4_logST","bs_skewness_logST","bs_kurtosis_logST","bs_excess_kurtosis_logST"]

    return df_bs[bs_cols].copy()



def build_risk_neutral_moments_table(df_sigma, df_bs_moments):
    """"Risk-neutral log(S_T) moments comparison"""

    h = df_sigma.sort_values("T").reset_index(drop=True).copy()
    b = df_bs_moments.sort_values("T").reset_index(drop=True).copy()

    skew = h["skewness"].to_numpy(dtype=float)
    excess = h["excess_kurtosis"].to_numpy(dtype=float)

    h_var = h["variance"].to_numpy(dtype=float)
    b_var = b["bs_variance_logST"].to_numpy(dtype=float)

    table = pd.DataFrame({"Maturity (days)": np.rint(h["T"].to_numpy(dtype=float) * 365).astype(int),
        "Variance Heston (BS)": [f"{x:.5f} ({y:.5f})" for x, y in zip(h_var, b_var)],
        "Skewness Heston (BS)": [f"{x:.3f} ({y:.3f})" for x, y in zip(skew, b["bs_skewness_logST"].to_numpy(dtype=float))],
        "Excess kurtosis Heston (BS)": [f"{x:.3f} ({y:.3f})" for x, y in zip(excess, b["bs_excess_kurtosis_logST"].to_numpy(dtype=float))],})
    return table


# Equal-weight metrics. Positive PE means model price > market price.
MONEYNESS_LABELS = ["K/F < 0.975", "0.975 <= K/F < 1", "1 <= K/F < 1.025", "1.025 <= K/F < 1.075", "K/F >= 1.075",]
MONEYNESS_BINS = [-np.inf, 0.975, 1.0, 1.025, 1.075, np.inf]



def prepare_comparison(df):
    df = df.copy()
    numeric = ["Mid", "bs_price_matched", "heston_price", "Moneyness"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Moneyness group"] = pd.cut(df["Moneyness"], bins=MONEYNESS_BINS, labels=MONEYNESS_LABELS, right=False)
    for model, col in [("BS", "bs_price_matched"), ("Heston", "heston_price")]:
        df[f"{model}_PE_pct"] = 100 * (df[col] - df["Mid"]) / df["Mid"]
        df[f"{model}_APE_pct"] = df[f"{model}_PE_pct"].abs()
    return df


def summarize_errors(df):
    stats = {"No. of records": len(df)}
    for metric in ("MAPE", "MPE"):
        for model in ("BS", "Heston"):
            errors = df[f"{model}_PE_pct"]
            stats[f"{metric} {model}"] = (errors.abs().mean() if metric == "MAPE"
                                          else errors.mean())
    return stats


def build_error_table(df, group_col, groups, label_col):
    rows = []
    for group in groups:
        part = df.loc[df[group_col] == group]
        rows.append({label_col: str(group), **summarize_errors(part)})
    # Recompute pooled metrics: do not sum or equally average group metrics.
    rows.append({label_col: "Overall", **summarize_errors(df)})
    return pd.DataFrame(rows)


def build_mae_table(df, group_col, groups, label_col):
    rows = []
    for group in groups:
        subset = df.loc[df[group_col] == group]
        rows.append({
            label_col: str(group),
            "No. of records": len(subset),
            "MAE BS": subset["bs_abs_error"].mean(),
            "MAE Heston": subset["heston_abs_error"].mean(),
            "Mean market Mid": subset["Mid"].mean(),
        })
    # Overall is calculated from all individual options, not group means.
    rows.append({
        label_col: "Overall",
        "No. of records": len(df),
        "MAE BS": df["bs_abs_error"].mean(),
        "MAE Heston": df["heston_abs_error"].mean(),
        "Mean market Mid": df["Mid"].mean(),
    })
    return pd.DataFrame(rows)


def main():
    params_best = SimpleNamespace(kappa=4.49119, theta=0.04107, sigma=0.97564, rho=-0.67637, v0=0.01855)

    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR / "data"
    RESULTS_DIR = BASE_DIR / "results"

    option_path = (DATA_DIR/"26.7.14-call-market.csv")
    moments_path = (RESULTS_DIR/ "heston_vs_bs"/"moment"/ "heston_0714_cumulants_moments_results.csv")
    bs_moments_path = (RESULTS_DIR/ "heston_vs_bs"/"moment"/ "bs_logST_moments_results.csv")
    output_compare_path = (RESULTS_DIR/"heston_vs_bs"/ "price_comparison_market_heston_bs.csv")
    bs_moments_path.parent.mkdir(parents=True, exist_ok=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not option_path.is_file():
        raise FileNotFoundError(f"Option data file not found:\n{option_path}")

    if not moments_path.is_file():
        raise FileNotFoundError(f"Heston moments file not found:\n{moments_path}")

    # Load data
    df_options = load_option_data_csv(str(option_path))
    df_sigma = load_bs_sigma_from_heston_moments(moments_path)

    # Compute and save BS moments
    df_bs_moments = compute_bs_logST_moments(df_sigma)

    df_bs_moments.to_csv(bs_moments_path,index=False,encoding="utf-8-sig")

    print(f"Saved BS moments to: {bs_moments_path}")

    # New comparison table: mean, matched variance, skewness, excess kurtosis
    moments_table = build_risk_neutral_moments_table(df_sigma, df_bs_moments)
    moments_table_path = bs_moments_path.parent / "heston_vs_bs_rn_moments_table"
    moments_table.to_csv(moments_table_path.with_suffix(".csv"), index=False, encoding="utf-8-sig", float_format="%.8f")
    print("Saved risk-neutral moments comparison:", moments_table_path)

    # Add matched BS volatility
    df_compare = add_bs_sigma_to_options(df_options,df_sigma)


    # Calculate prices
    df_compare["heston_price"] = price_dataframe_cos(df_compare,params_best,N=256,L=12)

    df_compare["bs_price_matched"] = (price_dataframe_bs_matched(df_compare))

    # Pricing errors
    df_compare["heston_error"] = df_compare["heston_price"] - df_compare["Mid"]
    df_compare["bs_error"] = df_compare["bs_price_matched"] - df_compare["Mid"]

    df_compare["heston_abs_error"] = (df_compare["heston_error"].abs())
    df_compare["bs_abs_error"] = (df_compare["bs_error"].abs())

    df_compare["heston_minus_bs"] = (df_compare["heston_price"]  - df_compare["bs_price_matched"])

    # Call-only percentage-error tables: same observations for both models.
    df_compare = prepare_comparison(df_compare)
    # Pricing errors by moneyness and maturity
    table_mny = build_error_table(df_compare, "Moneyness group", MONEYNESS_LABELS, "Moneyness range")
    df_compare["Days_to_expiration"] = np.rint(pd.to_numeric(df_compare["T"], errors="raise") * 365).astype(int)

    days = sorted(df_compare["Days_to_expiration"].unique())

    table_expiry = build_error_table(df_compare,"Days_to_expiration",days,"Time to expiration\n(days)",)
    for name, table, title in [
        ("errors_by_moneyness", table_mny, "Pricing errors by moneyness"),
        ("errors_by_expiry", table_expiry, "Pricing errors by time to expiration"),
    ]:
        target = RESULTS_DIR / "heston_vs_bs" / name
        table.to_csv(target.with_suffix(".csv"), index=False, encoding="utf-8-sig")
        print(title)
        print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    # Additional absolute-price-error check (MAE), without changing MAPE/MPE tables.
    # Uses bs_abs_error / heston_abs_error already computed above.
    mae_mny = build_mae_table(df_compare, "Moneyness group", MONEYNESS_LABELS,"Moneyness range")
    mae_expiry = build_mae_table(df_compare, "Days_to_expiration", days,"Time to expiration (days)")
    for stem, mae_table, heading in [
        ("mae_by_moneyness", mae_mny, "Mean absolute pricing errors by moneyness"),
        ("mae_by_expiry", mae_expiry, "Mean absolute pricing errors by time to expiration"),
    ]:
        target = RESULTS_DIR / "heston_vs_bs" / stem
        mae_table.to_csv(target.with_suffix(".csv"), index=False, encoding="utf-8-sig", float_format="%.8f")
        print("\n" + heading)
        print(mae_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    df_compare.to_csv(output_compare_path, index=False, encoding="utf-8-sig")
    print("Tables and per-option percentage errors saved in:", output_compare_path.parent)



if __name__ == "__main__":
    main()


