import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(seed=42)

initial_bounds = {
    "kappa_star": (0.5, 5.0),
    "theta_star": (0.01, 0.5),
    "sigma": (0.05, 0.95),
    "rho": (-0.90, -0.1),
    "v0": (0.01, 0.5)
}

def feller_ok(kappa_star, theta_star, sigma):
    return 2.0 * kappa_star * theta_star - sigma**2 >= 0

n_starts = 30
rows = []

attempts = 0
max_attempts = 10000

while len(rows) < n_starts and attempts < max_attempts:
    attempts += 1

    kappa_star = round(rng.uniform(*initial_bounds["kappa_star"]), 3)
    theta_star = round(rng.uniform(*initial_bounds["theta_star"]), 3)
    sigma = round(rng.uniform(*initial_bounds["sigma"]), 3)
    rho = round(rng.uniform(*initial_bounds["rho"]), 3)
    v0 = round(rng.uniform(*initial_bounds["v0"]), 3)

    if not feller_ok(kappa_star, theta_star, sigma):
        continue

    row = {
        "name": f"guess_{len(rows) + 1}",
        "kappa_star": kappa_star,
        "theta_star": theta_star,
        "sigma": sigma,
        "rho": rho,
        "v0": v0
    }

    rows.append(row)

df_initial = pd.DataFrame(rows)
# save results as csv
output_path = Path("data") / "generate_params.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

df_initial.to_csv(output_path, index=False, float_format="%.3f")

print(df_initial)
print(f"\nInitial parameters saved to: {output_path}")