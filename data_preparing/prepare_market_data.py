"""Read and clean call option market data from Excel files"""
import pandas as pd
import numpy as np
from pathlib import Path


# Input and output paths for each date
BASE_DIR = Path(__file__).resolve().parent.parent
file_configs = [(BASE_DIR / "original data" / "July" / "26.7.13" / "input", BASE_DIR / "data" / "26.7.13-call-market.csv"),
                (BASE_DIR / "original data" / "July" / "26.7.14" / "input", BASE_DIR / "data" / "26.7.14-call-market.csv")]
mny_min = 0.7
mny_max = 1.3


# Only keep F_median among F-related columns
output_columns = ["Strike", "Type", "Bid", "Mid", "Ask", "Volume", "Open Int", "IV_Web", "ExpDate", "S0", "T",
                  "Delta_Web", "r", "F_median", "q", "Moneyness", "MN"]


def standardize_columns(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def read_excel(file_path):
    sheet_name = pd.ExcelFile(file_path, engine="openpyxl").sheet_names[0]

    df = pd.read_excel(file_path, sheet_name=sheet_name, engine="openpyxl")
    df = standardize_columns(df)

    exp_date = file_path.name[:10]  # expiry date from file name
    df["ExpDate"] = exp_date

    return df


def clean_call_only(df):
    df = df.copy()  # keep original data

    # These columns should be (converted to) numeric
    numeric_cols = ["Strike", "Bid", "Mid", "Ask", "Volume", "Open Int", "IV_Web", "S0", "T", "Delta_Web", "r",
                    "F_median", "q", "Moneyness"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    # Standardize categorical columns
    df["Type"] = df["Type"].astype(str).str.lower().str.strip()
    df["MN"] = df["MN"].astype(str).str.upper().str.strip()

    # No-arbitrage bounds
    df["Discount"] = np.exp(-df["r"] * df["T"])
    df["Call_Lower_Bound"] = (df["Discount"] * np.maximum(df["F_median"] - df["Strike"], 0))
    df["Call_Upper_Bound"] = (df["Discount"] * df["F_median"])

    tol = 1e-8
    cleaned = df[(df["Type"] == "call") & (df["Volume"] > 0) & (df["Open Int"] > 0) & (df["Bid"] > 0) &
                 (df["IV_Web"] > 0) & (df["Moneyness"].between(mny_min, mny_max)) &
                 (df["Mid"] >= df["Call_Lower_Bound"] - tol) & (df["Mid"] <= df["Call_Upper_Bound"] + tol)].copy()

    return cleaned


def main():
    for input_dir, output_csv in file_configs:
        all_files = sorted(input_dir.glob("*.xlsx"))
        folder_name = input_dir.parts[-2]
        print(f"\nProcessing {folder_name} ...")

        raw_list = []
        for file in all_files:
            df_one = read_excel(file)
            print(f"Read {file.name}, rows = {len(df_one)}")
            raw_list.append(df_one)

        # Combine all Excel files
        raw_data = pd.concat(raw_list, ignore_index=True)
        print(f"==> Raw data combined, combined total: {len(raw_data)}")

        # Clean call option data
        final_data = clean_call_only(raw_data)
        print("Final observations by expiry:")
        print(final_data.groupby("ExpDate").size().sort_index())
        print(f"==> Final data cleaned, total after cleaning: {len(final_data)}")

        # Sort data
        final_data = final_data.sort_values(["ExpDate", "T", "Moneyness", "Strike"]).reset_index(drop=True)
        # Select output columns
        final_data = final_data[output_columns]
        # Save to CSV
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        final_data.to_csv(output_csv, index=False, encoding="utf-8-sig")
        print("Save to:", output_csv)


if __name__ == "__main__":
    main()
