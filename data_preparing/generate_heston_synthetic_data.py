"""
Generate six synthetic call option datasets using 6 true parameter configurations and real market data structure.
Calculate option prices using the COS method (N=256, L=12)
"""

from pathlib import Path
from types import SimpleNamespace

from iv.calculate_iv import implied_vol_heston
from load_data import load_option_data_csv
from pricers.COS import price_dataframe_cos


TRUE_PARAMETER_SETS = {
    "01": {"label": "Escobar and Gschnaidtner (2016) - Average Case",
           "params": SimpleNamespace(kappa=3.5, theta=0.03, sigma=0.30,rho=-0.40, v0=0.0300)},
    "02": {"label": "Dempster and Hong (2000) I",
           "params": SimpleNamespace(kappa=1.0, theta=0.04, sigma=0.05,rho=0.25, v0=0.0400)},
    "03": {"label": "Schoutens et al. (2004)",
           "params": SimpleNamespace(kappa=0.6067, theta=0.0707, sigma=0.2928,rho=-0.7571, v0=0.0654)},
    "04": {"label": "Aït-Sahalia and Kimmel (2007)",
           "params": SimpleNamespace(kappa=5.0, theta=0.05, sigma=0.50,rho=-0.80, v0=0.0500)},
    "05": {"label": "Heston (1993)",
           "params": SimpleNamespace(kappa=2.0, theta=0.01, sigma=0.10,rho=0.01, v0=0.0100)},
    "06": {"label": "Escobar and Gschnaidtner (2016) - Extreme Case",
           "params": SimpleNamespace(kappa=6.0, theta=0.15, sigma=0.60,rho=0.30, v0=0.1500)}
}


def add_synthetic_iv(df):
    """Convert generated COS option prices into Black-Scholes implied IV."""
    iv_values = []
    for _, row in df.iterrows():
        iv = implied_vol_heston(row["S0"], row["Strike"], row["T"], row["r"], row["q"], row["Synthetic_Price"],
                                row["Type"],tol=1e-8, max_iter=100)
        iv_values.append(iv)
    df["Synthetic_IV"] = iv_values

    return df


def generate_scenario(df_base, scenario_id, label, params):
    """Generate synthetic option prices and implied volatilities."""
    print(f"Running scenario: {scenario_id} ({label})")
    feller_margin = (2.0 * params.kappa * params.theta - params.sigma ** 2)

    if feller_margin <= 0:
        raise ValueError(f"Scenario {scenario_id} violates the Feller condition: "f"margin={feller_margin}")

    print(f"Feller margin = {feller_margin:.6f}")

    df_scenario = df_base.copy()

    # identify Scenario
    df_scenario.insert(0, "Scenario", scenario_id)
    df_scenario.insert(1, "Parameter_Configuration", label)

    # True Heston parameters
    df_scenario["True_v0"] = params.v0
    df_scenario["True_kappa"] = params.kappa
    df_scenario["True_theta"] = params.theta
    df_scenario["True_sigma"] = params.sigma
    df_scenario["True_rho"] = params.rho

    # COS pricing
    print("Calculating Heston COS prices...")
    df_scenario["Synthetic_Price"] = price_dataframe_cos(df_scenario, params, N=256, L=12)

    # Implied volatility calculation
    print("Calculating synthetic implied volatility...")
    df_scenario = add_synthetic_iv(df_scenario)

    valid_iv = int(df_scenario["Synthetic_IV"].notna().sum())

    print(f"Scenario {scenario_id}: " f"{valid_iv}/{len(df_scenario)} IV values calculated")

    return df_scenario



def main():
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data"
    input_path = data_dir / "26.7.13-call-market.csv"

    output_dir = data_dir / "synetic_data_26.7.13"
    output_dir.mkdir(parents=True, exist_ok=True)

    df_original = load_option_data_csv(str(input_path))
    columns_to_keep = ["Strike", "Type", "ExpDate", "S0", "T", "r", "q", "F_median", "Moneyness", "MN"]
    columns_to_keep = [col for col in columns_to_keep if col in df_original.columns]
    df_base = df_original[columns_to_keep].copy()

    for scenario_id, config in TRUE_PARAMETER_SETS.items():
        label = config["label"]
        params = config["params"]
        print("=" * 115)

        df_scenario = generate_scenario(df_base, scenario_id, label, params)
        output_path = (output_dir / f"heston_synthetic_{scenario_id}.csv")
        df_scenario.to_csv(output_path,index=False,encoding="utf-8-sig")
        print(f"Saved to: {output_path}")
    print("\nAll scenarios completed.")


if __name__ == "__main__":
    main()