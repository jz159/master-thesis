import numpy as np
import pandas as pd
from pathlib import Path

# 1) point to your priced results
RESULT_PATH = Path(r"C:\Users\leajz\Desktop\Masterarbeit\coding\IV_Calibration\data\priced_original_heston.csv")
df = pd.read_csv(RESULT_PATH)

# --- safety: ensure numeric columns ---
num_cols = ["Strike", "T", "S0", "r", "q", "Mid", "ModelPrice_OriginalHeston", "Err_ModelMinusMid", "AbsErr"]
for c in num_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# 2) Table A: by ExpDate summary (term-structure + error)
group_cols = ["ExpDate"] if "ExpDate" in df.columns else []

def agg_iv(x):
    # prefer IV_Web if exists, else try IV or ImpliedVol
    for col in ["IV_Web", "IV", "ImpliedVol", "impvol"]:
        if col in x.columns:
            return x[col]
    return None

iv_col = None
for col in ["IV_Web", "IV", "ImpliedVol", "impvol"]:
    if col in df.columns:
        iv_col = col
        break

agg_dict = {
    "Mid": ["mean"],
    "ModelPrice_OriginalHeston": ["mean"],
    "Err_ModelMinusMid": ["mean"],
    "AbsErr": ["mean", "max"],
    "Strike": ["count"],
    "T": ["mean", "min", "max"],
}

if iv_col is not None:
    agg_dict[iv_col] = ["mean", "min", "max"]

by_exp = (
    df.groupby(group_cols, dropna=False)
      .agg(agg_dict)
)

# flatten columns
by_exp.columns = ["_".join([c for c in col if c]) for col in by_exp.columns.to_flat_index()]
by_exp = by_exp.rename(columns={"Strike_count": "N"}).sort_index()

print("\n=== A) Summary by ExpDate ===")
print(by_exp)

# 3) Table B: worst errors (top 20 absolute error)
keep_cols = [c for c in [
    "ExpDate", "OptType", "Strike", "T", "S0", "r", "q",
    "mny", iv_col, "Bid", "Ask", "Mid",
    "ModelPrice_OriginalHeston", "Err_ModelMinusMid", "AbsErr"
] if c is not None and c in df.columns]

worst20 = df.sort_values("AbsErr", ascending=False).head(20)[keep_cols]

print("\n=== B) Worst 20 by AbsErr ===")
print(worst20.to_string(index=False))

# 4) (Optional) sanity: how often model is below market
below = np.nanmean((df["Err_ModelMinusMid"] < 0).astype(float)) * 100.0
print(f"\nModel below Mid in {below:.1f}% of rows")

# 5) Save the tables for your thesis notes
out_dir = RESULT_PATH.parent
by_exp.to_csv(out_dir / "summary_by_expdate.csv")
worst20.to_csv(out_dir / "worst20_abs_error.csv", index=False)
print("\nSaved:")
print(" -", out_dir / "summary_by_expdate.csv")
print(" -", out_dir / "worst20_abs_error.csv")