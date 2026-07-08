from dataclasses import dataclass
import pandas as pd

@dataclass
class HestonParamsQ:
    kappa_star: float
    theta_star: float
    sigma: float
    rho: float
    v0: float

def load_heston_params_csv(path):
    df = pd.read_csv(path)

    params_list = []

    for _, p in df.iterrows():
        name = p["name"] if "name" in df.columns else f"guess_{len(params_list)}"

        params_list.append(
            {
                "name": name,
                "params": HestonParamsQ(
                    kappa_star=float(p["kappa_star"]),
                    theta_star=float(p["theta_star"]),
                    sigma=float(p["sigma"]),
                    rho=float(p["rho"]),
                    v0=float(p["v0"]),
                )
            }
        )

    return params_list

def load_option_data_csv(path):
    df = pd.read_csv(path)
    df = df[["S0", "Strike", "T", "r", "q", "Mid", "Type", "IV_Web"]].copy()
    return df

