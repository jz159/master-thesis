import os
import glob
import pandas as pd


# =========================
# User settings
# =========================

input_folder = r"C:\Users\urein\Desktop\master arbeit\data\26.6.1\input"
output_csv = r"C:\Users\urein\Desktop\master arbeit\data\26.6.1\cleaned_call_only_heston_data.csv"

mny_min = 0.7
mny_max = 1.3


# =========================
# Output column structure
# Only keep F_median among F-related columns
# =========================

output_columns = [
    "Strike", "Type", "Bid", "Mid", "Ask", "Volume", "Open Int", "IV_Web",
    "ExpDate", "S0", "T", "Delta_Web", "r",
    "F_median", "q", "Moneyness", "MN"
]


# =========================
# Helper functions
# =========================

def standardize_columns(df):
    """
    Strip spaces from column names.
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def read_one_excel(file_path):
    """
    Read the first sheet of one Excel file.
    Each Excel file corresponds to one maturity.
    ExpDate is extracted from the file name.
    Example: 2026-07-31_2M.xlsx -> 2026-07-31
    """
    xls = pd.ExcelFile(file_path, engine="openpyxl")
    sheet_name = xls.sheet_names[0]

    df = pd.read_excel(file_path, sheet_name=sheet_name, engine="openpyxl")
    df = standardize_columns(df)

    # Use expiry date from file name
    exp_date_from_file = os.path.basename(file_path)[:10]
    df["ExpDate"] = exp_date_from_file

    return df


def clean_put_only(df):
    """
    Clean data and keep put options only.
    """
    df = df.copy()

    required_cols = [
        "Strike", "Type", "Bid", "Volume", "Open Int",
        "IV_Web", "ExpDate", "Moneyness", "F_median"
    ]

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    numeric_cols = [
        "Strike", "Bid", "Mid", "Ask", "Volume", "Open Int",
        "IV_Web", "S0", "T", "Delta_Web", "r",
        "F_median", "q", "Moneyness"
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Type is categorical
    df["Type"] = df["Type"].astype(str).str.lower().str.strip()

    # MN is categorical, e.g. ATM / OTM / ITM
    if "MN" in df.columns:
        df["MN"] = df["MN"].astype(str).str.upper().str.strip()

    cleaned = df[
        (df["Type"] == "call") &
        (df["Volume"] > 0) &
        (df["Open Int"] > 0) &
        (df["Bid"] >= 0) &
        (df["IV_Web"] > 0) &
        (df["Moneyness"] >= mny_min) &
        (df["Moneyness"] <= mny_max)
    ].copy()

    return cleaned


# =========================
# Main script
# =========================

all_files = sorted(glob.glob(os.path.join(input_folder, "*.xlsx")))

if not all_files:
    raise FileNotFoundError(f"No .xlsx files found in folder: {input_folder}")

raw_list = []

for file in all_files:
    try:
        df_one = read_one_excel(file)
        raw_list.append(df_one)
        print(f"Read successfully: {os.path.basename(file)}, rows = {len(df_one)}")
    except Exception as e:
        print(f"Skipped file: {os.path.basename(file)}")
        print(f"Reason: {e}")

if not raw_list:
    raise ValueError("No Excel files were read successfully.")

raw_data = pd.concat(raw_list, ignore_index=True)

print("\nRaw combined rows:", len(raw_data))

final_data = clean_put_only(raw_data)

print("After call-only cleaning:", len(final_data))

# Sort final data
sort_cols = [col for col in ["ExpDate", "T", "Moneyness", "Strike"] if col in final_data.columns]

if sort_cols:
    final_data = final_data.sort_values(sort_cols).reset_index(drop=True)

# Keep only selected output columns
missing_output_cols = [col for col in output_columns if col not in final_data.columns]

if missing_output_cols:
    raise ValueError(f"These output columns are missing from final data: {missing_output_cols}")

final_data = final_data[output_columns]

# Save to CSV
final_data.to_csv(output_csv, index=False, encoding="utf-8-sig")

print("\nFinal selected call rows:", len(final_data))
print("Saved to:", output_csv)