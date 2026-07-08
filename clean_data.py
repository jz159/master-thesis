import os
import glob
import pandas as pd


# =========================
# User settings
# =========================

input_folder = r"C:\Users\urein\Desktop\master arbeit\data\26.6.1\input"
output_csv = r"C:\Users\urein\Desktop\master arbeit\data\26.6.1\cleaned_heston_data.csv"

mny_min = 0.7
mny_max = 1.3


# =========================
# Original column structure
# =========================

original_columns = [
    "Strike", "Type", "Bid", "Mid", "Ask", "Volume", "Open Int", "IV_Web",
    "ExpDate", "S0", "T", "Delta_Web", "r",
    "F_median", "q", "Moneyness", "MN"
]

# =========================
# Helper functions
# =========================

def standardize_columns(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def read_one_excel(file_path):
    xls = pd.ExcelFile(file_path, engine="openpyxl")
    sheet_name = xls.sheet_names[0]

    df = pd.read_excel(file_path, sheet_name=sheet_name, engine="openpyxl")
    df = standardize_columns(df)

    if "ExpDate" in df.columns:
        df["ExpDate"] = pd.to_datetime(df["ExpDate"], errors="coerce").dt.strftime("%Y-%m-%d")

    df["source_file"] = os.path.basename(file_path)

    return df

def clean_basic_filters(df):
    """
    Apply liquidity, bid, IV and moneyness filters.
    """
    df = df.copy()

    required_cols = [
        "Strike", "Type", "Bid", "Volume", "Open Int",
        "IV_Web", "ExpDate", "Moneyness"
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    numeric_cols = [
        "Strike", "Bid", "Mid", "Ask", "Volume", "Open Int",
        "IV_Web", "S0", "T", "Delta_Web", "r", "F_median",
        "q", "Moneyness"]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Type"] = df["Type"].astype(str).str.lower().str.strip()

    df = df[
        (df["Volume"] > 0) &
        (df["Open Int"] > 0) &
        (df["Bid"] >= 0) &
        (df["IV_Web"] > 0) &
        (df["Moneyness"] >= mny_min) &
        (df["Moneyness"] <= mny_max) &
        (df["Type"].isin(["call", "put"]))
    ].copy()

    return df


def select_otm_and_atm_put(df):
    """
    Select:
    - OTM puts:  Moneyness < 1 and Type = put
    - OTM calls: Moneyness > 1 and Type = call
    - one ATM put per maturity: the put option closest to Moneyness = 1

    The ATM representative is always a put.
    """
    selected_parts = []

    for t, group in df.groupby("T"):
        group = group.copy()

        otm_puts = group[
            (group["Type"] == "put") &
            (group["Moneyness"] < 1)
        ]

        otm_calls = group[
            (group["Type"] == "call") &
            (group["Moneyness"] > 1)
        ]

        selected = pd.concat([otm_puts, otm_calls], ignore_index=True)

        # Select one ATM put, closest to Moneyness = 1
        atm_put_candidates = group[group["Type"] == "put"].copy()

        if len(atm_put_candidates) > 0:
            atm_put_candidates["atm_distance"] = (
                atm_put_candidates["Moneyness"] - 1
            ).abs()

            atm_put = (
                atm_put_candidates
                .sort_values(
                    by=["atm_distance", "Volume", "Open Int"],
                    ascending=[True, False, False]
                )
                .head(1)
            )

            selected = pd.concat([selected, atm_put], ignore_index=True)

        selected = selected.drop_duplicates(
            subset=["T", "Strike", "Type"],
            keep="first"
        )

        selected_parts.append(selected)

    if selected_parts:
        result = pd.concat(selected_parts, ignore_index=True)
    else:
        result = pd.DataFrame(columns=df.columns)

    if "atm_distance" in result.columns:
        result = result.drop(columns=["atm_distance"])

    return result


# =========================
# Main script
# =========================

all_files = glob.glob(os.path.join(input_folder, "*.xlsx"))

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

raw_data = pd.concat(raw_list, ignore_index=True)

print("\nRaw combined rows:", len(raw_data))

cleaned_basic = clean_basic_filters(raw_data)

print("After basic filters:", len(cleaned_basic))

final_data = select_otm_and_atm_put(cleaned_basic)

# Sort final dataset
sort_cols = [col for col in ["ExpDate", "T", "Moneyness", "Type", "Strike"] if col in final_data.columns]

if sort_cols:
    final_data = final_data.sort_values(sort_cols).reset_index(drop=True)

# Keep exactly the same column structure as the original Excel files
missing_output_cols = [col for col in original_columns if col not in final_data.columns]

if missing_output_cols:
    raise ValueError(f"These original columns are missing from final data: {missing_output_cols}")

final_data = final_data[original_columns]

# Save to CSV
final_data.to_csv(output_csv, index=False, encoding="utf-8-sig")

print("\nFinal selected rows:", len(final_data))
print("Saved to:", output_csv)