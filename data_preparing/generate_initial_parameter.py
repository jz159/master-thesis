"""Generate 15 initial parameter guesses for Heston model calibration using Latin Hypercube Sampling (LHS)"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import qmc


SEED = 42
N_STARTS = 15
initial_bounds = {"kappa": (0.25, 10.0), "theta": (0.005, 0.50), "sigma": (0.025, 0.95), "rho": (-0.99, 0.99), "v0": (0.005, 0.50)}
BASE_DIR = Path(__file__).resolve().parent.parent


def generate_lhs_initial_guesses(n_starts=15, seed=42):
    """Generate LHS initial guesses"""
    parameters = [ "kappa","theta","sigma","rho","v0"]
    lower_bounds = np.array([initial_bounds[param][0]for param in parameters])
    upper_bounds = np.array([initial_bounds[param][1]for param in parameters])

    # Latin Hypercube in [0, 1]
    sampler = qmc.LatinHypercube(d=len(parameters),seed=seed)
    sample_unit = sampler.random(n=n_starts)

    # Transform to actual Heston parameter bounds
    samples = qmc.scale(sample_unit,lower_bounds,upper_bounds)
    df = pd.DataFrame(samples, columns=["kappa","theta","sigma","rho","v0"])
    df.insert(0,"name",[f"guess_{i + 1}"for i in range(n_starts)])

    # Do not remove initial guesses violating Feller condition，only record whether they satisfy it
    df["feller_margin"] = (2.0* df["kappa"] * df["theta"] - df["sigma"] ** 2)
    df["feller_ok"] = (df["feller_margin"] > 0)
    return df


def main():
    df_initial = generate_lhs_initial_guesses(n_starts=N_STARTS,seed=SEED)

    n_feller = df_initial["feller_ok"].sum()
    print(f"\nTotal: {N_STARTS}")
    print(f"Feller-satisfied initial guesses: " f"{n_feller}")
    print(f"Feller-violated initial guesses: " f"{N_STARTS - n_feller}")

    output_path = (BASE_DIR / "data" / "initial_guesses" / "initial_guesses_lhs_15.csv")
    output_path.parent.mkdir(parents=True,exist_ok=True)
    df_initial.to_csv(output_path,index=False,float_format="%.6f",)
    print(f"\nRefer to csv saved in: {output_path}")


if __name__ == "__main__":
    main()