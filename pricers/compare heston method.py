import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pricers.original_heston_little import (price_one_row_original_heston,price_one_row_little_trap)
from pricers.Carr_Madan_FFT import price_dataframe_fft
from pricers.COS import price_dataframe_cos


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "cleaned_call_only_heston_data.csv"

OUT_DIR = BASE_DIR / "results" / "fourier_comparison"

OUT_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_MATURITIES = [0.249315068, 0.720547945, 1.295890411]


@dataclass
class HestonParams:
    kappa_star: float
    theta_star: float
    sigma: float
    rho: float
    v0: float


params_q = HestonParams(
    kappa_star=4.00627,
    theta_star=0.03782,
    sigma=0.55050,
    rho=-0.69224,
    v0=0.01722
)


# ============================================================
# Pricing helpers
# ============================================================

def price_rowwise(df, params, method_func):
    prices = pd.Series(index=df.index, dtype=float)
    errors = pd.Series(index=df.index, dtype=object)

    start_total = time.perf_counter()

    for idx, row in df.iterrows():
        try:
            price = method_func(row, params)
            prices.loc[idx] = float(np.real(price))
            errors.loc[idx] = None

        except Exception as e:
            prices.loc[idx] = np.nan
            errors.loc[idx] = str(e)

    total_runtime = time.perf_counter() - start_total

    return prices, errors, total_runtime


def select_maturities(df: pd.DataFrame, selected_maturities, tol=1e-8) -> pd.DataFrame:
    selected_maturities = np.asarray(selected_maturities, dtype=float)

    mask = np.zeros(len(df), dtype=bool)
    for T in selected_maturities:
        mask |= np.isclose(df["T"].astype(float), T, atol=tol, rtol=0)

    out = df.loc[mask].copy()

    if out.empty:
        raise ValueError(
            f"No rows matched selected maturities: {selected_maturities}. "
            f"Available T examples: {sorted(df['T'].dropna().unique())[:10]}"
        )

    return out
# ============================================================
# Main comparison
# ============================================================

def build_long_results(df: pd.DataFrame) -> pd.DataFrame:
    methods = {
        "Original_Heston": {
            "price": "Price_Original_Heston",
            "error_msg": "Error_Original_Heston",
        },
        "Little_Trap": {
            "price": "Price_Little_Trap",
            "error_msg": "Error_Little_Trap",
        },
        "FFT": {
            "price": "Price_FFT",
            "error_msg": "Error_FFT",
        },
    }

    rows = []

    for idx, row in df.iterrows():
        for method_name, cols in methods.items():
            price = row[cols["price"]]
            ref_price = row["Price_COS_reference"]

            if np.isfinite(price) and np.isfinite(ref_price):
                abs_err = abs(price - ref_price)
            else:
                abs_err = np.nan

            result = {
                "row_id": idx,
                "ExpDate": row["ExpDate"],
                "method": method_name,
                "S0": row["S0"],
                "Strike": row["Strike"],
                "T": row["T"],
                "r": row["r"],
                "q": row["q"],
                "price": price,
                "reference_price": ref_price,
                "abs_err_vs_ref": abs_err,
                "error_msg": row[cols["error_msg"]],
            }

            if "Mid" in row.index:
                result["Mid"] = row["Mid"]

            rows.append(result)

    return pd.DataFrame(rows)

def price_batch_by_expdate(df, params, batch_func, **kwargs):
    prices = pd.Series(index=df.index, dtype=float)
    errors = pd.Series(index=df.index, dtype=object)

    start_total = time.perf_counter()

    for expdate, g in df.groupby("ExpDate", sort=True):
        try:
            group_prices = batch_func(g, params, **kwargs)
            group_prices = np.asarray(group_prices)

            group_prices = np.real(group_prices).astype(float)

            if len(group_prices) != len(g):
                raise ValueError(
                    f"{batch_func.__name__} returned {len(group_prices)} prices "
                    f"for {len(g)} rows."
                )

            prices.loc[g.index] = group_prices
            errors.loc[g.index] = None

        except Exception as e:
            prices.loc[g.index] = np.nan
            errors.loc[g.index] = str(e)

    total_runtime = time.perf_counter() - start_total

    return prices, errors, total_runtime

def summarize_mae(results_long: pd.DataFrame, time_summary: pd.DataFrame):
    results_long = results_long.copy()

    results_long["valid_price"] = (
        np.isfinite(results_long["price"])
        & np.isfinite(results_long["reference_price"])
        & np.isfinite(results_long["abs_err_vs_ref"])
        & results_long["error_msg"].isna()
    )

    summary = (
        results_long
        .groupby("method", dropna=False)
        .agg(
            N_total=("price", "size"),
            N_valid=("valid_price", "sum"),
            N_failed=("valid_price", lambda x: (~x).sum()),
            MAE_vs_Ref=("abs_err_vs_ref", "mean"),
        )
        .reset_index()
    )

    summary = summary.merge(time_summary, on="method", how="left")

    return summary

def main():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)

    df = select_maturities(df, SELECTED_MATURITIES)

    df = df.sort_values(["ExpDate", "Strike"]).reset_index(drop=True)

    print("\nSelected maturities:")
    print(df["T"].value_counts().sort_index())

    print("\nSelected ExpDates:")
    print(df["ExpDate"].value_counts().sort_index())

    print(f"\nNumber of option data points: {len(df)}")

    print("\nPricing reference: high-accuracy COS...")
    (
        df["Price_COS_reference"],
        df["Error_COS_reference"],
        time_cos_reference,
    ) = price_batch_by_expdate(
        df,
        params_q,
        price_dataframe_cos,
        N=4096,
        L=12,
    )

    print("\nPricing Original Heston...")
    (
        df["Price_Original_Heston"],
        df["Error_Original_Heston"],
        time_original_heston,
    ) = price_rowwise(
        df,
        params_q,
        price_one_row_original_heston,
    )

    print("\nPricing Little Trap...")
    (
        df["Price_Little_Trap"],
        df["Error_Little_Trap"],
        time_little_trap,
    ) = price_rowwise(
        df,
        params_q,
        price_one_row_little_trap,
    )

    print("\nPricing FFT...")
    (df["Price_FFT"],df["Error_FFT"],time_fft,) = price_batch_by_expdate(df,params_q,price_dataframe_fft,alpha=1.5,N=1024,eta=0.05,)

    print("\nBuilding comparison table...")
    results_long = build_long_results(df)

    time_summary = pd.DataFrame({
        "method": ["COS_reference", "Original_Heston", "Little_Trap", "FFT"],
        "Total_Time_sec": [
            time_cos_reference,
            time_original_heston,
            time_little_trap,
            time_fft,
        ],
    })

    time_summary["Total_Time_ms"] = (
            time_summary["Total_Time_sec"] * 1000.0
    )
    time_summary["Time_per_option_ms"] = (
            time_summary["Total_Time_ms"] / len(df)
    )

    # ============================================================
    # Build accuracy summary
    # ============================================================

    accuracy_summary = summarize_mae(
        results_long=results_long,
        time_summary=time_summary,
    )

    # ============================================================
    # Check pricing errors
    # ============================================================

    error_columns = [
        "Error_COS_reference",
        "Error_Original_Heston",
        "Error_Little_Trap",
        "Error_FFT",
    ]

    print("\nPricing error counts:")

    for col in error_columns:
        n_errors = df[col].notna().sum()
        print(f"{col}: {n_errors}")

        if n_errors > 0:
            print(df.loc[df[col].notna(), ["ExpDate", "Strike", "T", col]].head())

    # ============================================================
    # Print results
    # ============================================================

    print("\nRuntime summary:")
    print(time_summary.to_string(index=False))

    print("\nAccuracy summary:")
    print(accuracy_summary.to_string(index=False))

    print("\nLong results preview:")
    print(results_long.head(10).to_string(index=False))

    # ============================================================
    # Save results
    # ============================================================

    priced_data_path = OUT_DIR / "priced_options.csv"
    long_results_path = OUT_DIR / "fourier_comparison_long.csv"
    accuracy_summary_path = OUT_DIR / "accuracy_summary.csv"
    time_summary_path = OUT_DIR / "time_summary.csv"

    df.to_csv(priced_data_path, index=False)
    results_long.to_csv(long_results_path, index=False)
    accuracy_summary.to_csv(accuracy_summary_path, index=False)
    time_summary.to_csv(time_summary_path, index=False)

    print("\nResults saved:")
    print(f"Priced options:   {priced_data_path}")
    print(f"Long comparison:  {long_results_path}")
    print(f"Accuracy summary: {accuracy_summary_path}")
    print(f"Runtime summary:  {time_summary_path}")


if __name__ == "__main__":
    main()