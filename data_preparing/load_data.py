import pandas as pd


class HestonParamsQ:
    """# Heston parameter under risk-neutral measure Q"""
    def __init__(self, kappa, theta, sigma, rho, v0):
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.rho = rho
        self.v0 = v0

def load_heston_params_csv(path):
    df = pd.read_csv(path)
    params_list = []
    for _, row_data in df.iterrows():
        name = row_data["name"] if "name" in df.columns else f"guess_{len(params_list)}"
        params_list.append(
            {"name": name,
             "params": HestonParamsQ(float(row_data["kappa"]), float(row_data["theta"]), float(row_data["sigma"]),
                                     float(row_data["rho"]), float(row_data["v0"]))
             }
        )
    return params_list

def load_option_data_csv(path):
    df = pd.read_csv(path)
    df = df[["S0", "Strike","ExpDate", "T", "r", "q", "Mid", "Type", "IV_Web","Moneyness"]].copy()
    return df

def load_synthetic_option_data_csv(path):
    df = pd.read_csv(path)
    # unify column names for calibration
    df["scenario"] = df["Scenario"]
    df["Mid"] = df["Synthetic_Price"]
    df["IV_Web"] = df["Synthetic_IV"]
    df["true_kappa"] = df["True_kappa"]
    df["true_theta"] = df["True_theta"]
    df["true_sigma"] = df["True_sigma"]
    df["true_rho"] = df["True_rho"]
    df["true_v0"] = df["True_v0"]
    return df