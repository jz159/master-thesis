"""
Generate synthetic call option datasets for sensitivity analysis using the strikes and maturities
from the market data observed on July 13, 2026.

Reference Parameters:
  Baseline: kappa=3.5, theta=0.03, sigma=0.30, rho=-0.40, v0=0.030
  Low v0:   kappa=3.5, theta=0.03, sigma=0.30, rho=-0.40, v0=0.015
  High v0:  kappa=3.5, theta=0.03, sigma=0.30, rho=-0.40, v0=0.045
  Generate Heston option prices using COS (N=256, L=12) and calculate Black-Scholes implied volatilities.
"""

from pathlib import Path
from types import SimpleNamespace
from iv.calculate_iv import implied_vol_heston
from load_data import load_option_data_csv
from pricers.COS import price_dataframe_cos


# Three reference parameter sets for sensitivity analysis
TRUE_PARAMETER_SETS = {
    "baseline": SimpleNamespace(kappa=3.5,theta=0.03,sigma=0.30,rho=-0.40,v0=0.0300),
    "low_v0": SimpleNamespace(kappa=3.5,theta=0.03,sigma=0.30,rho=-0.40,v0=0.015),
    "high_v0": SimpleNamespace(kappa=3.5,theta=0.03,sigma=0.30,rho=-0.40,v0=0.045)
}


def add_synthetic_iv(df):
    """Convert Heston-COS prices into Black-Scholes implied IV"""
    iv_values = []
    for _, row in df.iterrows():
        iv = implied_vol_heston(row["S0"], row["Strike"], row["T"], row["r"], row["q"],
                                row["Synthetic_Price"], row["Type"], tol=1e-8, max_iter=100)
        iv_values.append(iv)
    df["Synthetic_IV"] = iv_values
    return df


def generate_scenario(df_base, scenario_name, params):
    print(f"\nRunning scenario: {scenario_name}")
    df_scenario = df_base.copy()  # Copy original option grid

    # Add true Heston parameters
    df_scenario.insert(0,"Scenario",scenario_name)
    df_scenario["True_v0"] = params.v0
    df_scenario["True_kappa"] = params.kappa
    df_scenario["True_theta"] = params.theta
    df_scenario["True_sigma"] = params.sigma
    df_scenario["True_rho"] = params.rho

    # Heston COS prices
    print("Calculating synthetic Heston prices...")
    df_scenario["Synthetic_Price"] = price_dataframe_cos(df_scenario,params,N=256,L=12,)

    # Black-Scholes implied volatility
    print("Calculating synthetic implied volatility...")

    df_scenario = add_synthetic_iv(df_scenario)
    valid_iv = df_scenario["Synthetic_IV"].notna().sum()
    print(f"{scenario_name}: " f"{valid_iv}/{len(df_scenario)} IV values calculated")

    return df_scenario


def main():
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data"
    input_path = data_dir / "26.7.13-call-market.csv"
    df_original = load_option_data_csv(str(input_path))

    columns_to_keep = ["Strike", "Type", "ExpDate", "S0","T", "r", "q", "F_median","Moneyness", "MN",]
    columns_to_keep = [col for col in columns_to_keep if col in df_original.columns]

    df_base = df_original[columns_to_keep].copy()

    output_dir = data_dir / "sensitivity_data"
    output_dir.mkdir(parents=True, exist_ok=True)

    for scenario_name, params in TRUE_PARAMETER_SETS.items():
        df_scenario = generate_scenario(df_base,scenario_name,params,)
        output_path = (output_dir / f"heston_synthetic_{scenario_name}.csv")
        df_scenario.to_csv(output_path,index=False,encoding="utf-8-sig",)
        print(f"Save to: {output_path}")

    print("\nAll scenarios completed.")


if __name__ == "__main__":
    main()