# Purpose:
#   Evaluate the numerical accuracy and convergence of the Heston COS pricing method against published reference prices
#   from Fang and Oosterlee (2009), Tables 4-5.

# Method:
# Test two maturities (T=1 and T=10 years)，vary L with N=256.
# Compare direct COS call prices and put-call parity prices

# Output: results/extension/COS_L/

# Results include pricing error tables and convergence plots for both maturities and pricing approaches.


from pathlib import Path
from types import SimpleNamespace
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
from pricers.COS import price_dataframe_cos

PARAMS = SimpleNamespace(kappa=1.5768,theta=0.0398,sigma=0.5751,rho=-0.5711,v0=0.0175,)
S0 = 100.0
K = 100.0
R = 0.0
Q = 0.0
MATURITIES = (1.0, 10.0)
REFERENCE_PRICES = {1.0: 5.785155450, 10.0: 22.318945791}
REFERENCE_SOURCE = "Fang and Oosterlee (2009), Tables 4-5"

N_FIXED = 256

L_PLOT_VALUES = (8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0)

OUT_DIR = BASE_DIR / "results" / "extension" / "COS_L"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_option(T, option_type):
    forward = S0 * np.exp((R - Q) * T)
    return pd.DataFrame([{"S0": S0, "Strike": K, "T": T, "r": R, "q": Q, "Type": option_type, "ExpDate": f"T={T:g}",
        "F": forward, "Moneyness": K / forward,"spot_moneyness": "ATM",}])

#===========
# direct cos
#===========
def cos_price(option_df, N, L):
    result = price_dataframe_cos(option_df.copy(), PARAMS, N=int(N), L=float(L))
    result = float(np.asarray(result).reshape(-1)[0])
    if not np.isfinite(result):
        raise ValueError(f"Non-finite COS price: N={N}, L={L}")
    return result

#================
# put-call-parity
#================
def compute_prices(call_df, put_df, T, N, L):
    direct_call = cos_price(call_df, N, L)
    put_price = cos_price(put_df, N, L)
    parity_call = put_price + S0 * np.exp(-Q * T) - K * np.exp(-R * T)
    return direct_call, parity_call


def plot_l_convergence(T):
    call_df = make_option(T, "call")
    put_df = make_option(T, "put")
    reference = REFERENCE_PRICES[T]
    direct_errors, parity_errors = [], []

    for L in L_PLOT_VALUES:
        direct_call, parity_call = compute_prices(call_df, put_df, T, N_FIXED, L)
        direct_errors.append(abs(direct_call - reference))
        parity_errors.append(abs(parity_call - reference))

    direct_errors = np.asarray(direct_errors, dtype=float)
    parity_errors = np.asarray(parity_errors, dtype=float)
    plot_data = pd.DataFrame({
        "L": L_PLOT_VALUES,
        "Direct Call Absolute Error": direct_errors,
        "Put-Call Parity Absolute Error": parity_errors,
    })
    stem = f"L_absolute_error_convergence_T{T:g}"
    plot_data.to_csv(OUT_DIR / f"{stem}.csv", index=False, float_format="%.12e")

    # Values exactly equal to zero cannot be shown on a logarithmic axis.
    direct_for_plot = np.where(direct_errors > 0, direct_errors, np.nan)
    parity_for_plot = np.where(parity_errors > 0, parity_errors, np.nan)

    fig, ax = plt.subplots(figsize=(7.3, 4.8))
    ax.semilogy(L_PLOT_VALUES, direct_for_plot, "-s", color="black",
                linewidth=1.2, markersize=5, label="Direct COS Call")
    ax.semilogy(L_PLOT_VALUES, parity_for_plot, "--x", color="black",
                linewidth=1.2, markersize=6, label="COS Put + Parity")
    ax.set_xlabel(r"$L$", fontsize=12)
    ax.set_ylabel("Absolute Error", fontsize=12)
    ax.set_title(rf"Heston COS: $T={T:g}$, $N={N_FIXED}$", fontsize=12)
    # Use the same axis ranges for both maturities
    ax.set_xlim(min(L_PLOT_VALUES), max(L_PLOT_VALUES))
    ax.set_ylim(1e-10, 1e-1)
    ax.set_xticks(L_PLOT_VALUES[::2])
    ax.grid(True, which="major", linestyle=":", alpha=0.35)
    ax.legend(loc="best", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved absolute-error convergence plot: T={T:g}")


def main():
    for T in MATURITIES:
        plot_l_convergence(T)

    print(f"Results saved to: {OUT_DIR}")
    print("Reference prices are rounded to 9 decimal places; sub-1e-9 accuracy cannot be validated.")


if __name__ == "__main__":
    main()
