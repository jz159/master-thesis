# calibration with cos method
import numpy as np
import pandas as pd
from pathlib import Path
import time
from scipy.optimize import minimize

from load_data import HestonParamsQ, load_option_data_csv, load_heston_params_csv
from pricers.COS import price_dataframe_cos
from analytics.calculate_iv import bs_price, implied_vol_newton


# ----------------------------
# Residuals for price calibration
# ----------------------------

def feller_constraint(x):
    kappa_star, theta_star, sigma, rho, v0 = x
    return 2.0 * kappa_star * theta_star - sigma**2   # >= 0


bounds = [
    (1e-6, 100.0),      # kappa_star > 0
    (1e-6, 1.0),      # theta_star > 0
    (1e-6, 5.0),      # sigma > 0
    (-0.999, 0.999),   # -1 < rho < 1
    (1e-6, 1.0)       # v0 > 0
]

constraints = [
    {"type": "ineq", "fun": feller_constraint}
]


# ----------------------------
# helpers
# ----------------------------

def make_params(x):
    return HestonParamsQ(
        kappa_star=float(x[0]),
        theta_star=float(x[1]),
        sigma=float(x[2]),
        rho=float(x[3]),
        v0=float(x[4])
    )





def project_initial_guess(x0):
    """Project initial guess into bounds and softly enforce Feller."""
    x = np.array(x0, dtype=float).copy()

    # enforce simple bounds
    x[0] = max(x[0], 1e-6)                  # kappa_star
    x[1] = max(x[1], 1e-6)                  # theta_star
    x[2] = max(x[2], 1e-6)                  # sigma
    x[3] = min(max(x[3], -0.999), 0.999)    # rho
    x[4] = max(x[4], 1e-6)                  # v0

    # softly enforce Feller by shrinking sigma if needed
    if feller_constraint(x) < 0:
        x[2] = 0.95 * np.sqrt(2.0 * x[0] * x[1])

    return x


def safe_model_prices(x, df):
    """Return model prices or raise."""
    if not is_valid_parameter_vector(x):
        raise ValueError(f"Invalid parameter vector: {x}")

    params = make_params(x)
    model_prices = price_dataframe_cos(df, params)
    model_prices = np.asarray(model_prices, dtype=float)

    if len(model_prices) != len(df):
        raise ValueError(
            f"Model price length mismatch: got {len(model_prices)}, expected {len(df)}"
        )

    if not np.all(np.isfinite(model_prices)):
        raise ValueError("Model prices contain NaN or inf.")

    return model_prices


# ----------------------------
# calibration with L1 (Price MSE)
# ----------------------------

def loss_L1(x, df):
    try:
        params = make_params(x)
        model_prices = price_dataframe_cos(df, params)
        market_prices = df["Mid"].to_numpy(dtype=float)
        err = market_prices - model_prices
        return np.mean(err ** 2)
    except Exception as e:
        print("L1 error:", e)
        return 1e10


# ----------------------------
# calibration with L2 (Relative Price MSE)
# ----------------------------

def loss_L2(x, df):
    try:
        params = make_params(x)
        model_prices = price_dataframe_cos(df, params)
        market_prices = df["Mid"].to_numpy(dtype=float)

        mask = market_prices > 1e-6
        if not np.any(mask):
            return 1e10

        err = market_prices[mask] - model_prices[mask]
        return np.mean((err / market_prices[mask]) ** 2)
    except Exception as e:
        print("L2 error:", e)
        return 1e10


# ----------------------------
# calibration with L3 (IV MSE)
# ----------------------------

def loss_L3(x, df):
    params = HestonParamsQ(*x)
    error = 0.0
    n = 0

    try:
        model_prices = price_dataframe_cos(df, params)
    except Exception as e:
        print("L3 pricing error:", e)
        return 1e10

    for i, row in enumerate(df.itertuples(index=False)):
        try:
            model_price = model_prices[i]

            iv_model = implied_vol_newton(
                row.S0, row.Strike, row.T,
                row.r, row.q,
                target_price=model_price,
                option_type=row.Type
            )

            if iv_model is not None and np.isfinite(iv_model) and np.isfinite(row.IV_Web):
                error += (row.IV_Web - iv_model) ** 2
                n += 1

        except Exception as e:
            print(f"L3 error at row {i}: {e}")
            return 1e10

    return error / n if n > 0 else 1e10

# ----------------------------
# calibration with L4 (Vega-weighted Price MSE)
# ----------------------------

def loss_L4(x, df):
    params = HestonParamsQ(*x)
    error = 0.0
    n = 0

    try:
        model_prices = price_dataframe_cos(df, params)
    except Exception as e:
        print("L4 pricing error:", e)
        return 1e10

    for i, row in enumerate(df.itertuples(index=False)):
        try:
            if row.IV_Web <= 1e-6 or row.T <= 1e-6:  # Skip observations with zero or invalid implied volatility / time to maturity,
                continue

            model_price = model_prices[i]

            _, vega = bs_price(
                row.S0, row.Strike, row.T,
                row.r, row.q,
                row.IV_Web,
                row.Type
            )

            if np.isfinite(vega) and vega > 1e-6:
                error += ((row.Mid - model_price) ** 2) / (vega ** 2)
                n += 1

        except Exception as e:
            print(f"L4 error at row {i}: {e}")
            return 1e10

    return error / n if n > 0 else 1e10

def compute_iv_mse(df, params):
    error = 0.0
    count = 0

    try:
        model_prices = price_dataframe_cos(df, params)
        model_prices = np.asarray(model_prices, dtype=float)
    except Exception as e:
        print("IV-MSE pricing error:", e)
        return np.nan

    for i, row in enumerate(df.itertuples(index=False)):
        try:
            model_price = model_prices[i]

            iv_model = implied_vol_newton(
                row.S0,
                row.Strike,
                row.T,
                row.r,
                row.q,
                target_price=model_price,
                option_type=row.Type
            )

            iv_market = row.IV_Web

            if iv_model is not None and np.isfinite(iv_model) and np.isfinite(iv_market):
                error += (iv_market - iv_model) ** 2
                count += 1

        except Exception:
            continue

    return error / count if count > 0 else np.nan


# ----------------------------
# calibration runner
# ----------------------------

def run_calibration(loss_func, name, x0, bounds, df, maxiter=300):
    print(f"\n=== Running {name} Calibration ===")
    print("Initial x0:", x0)

    start_time = time.time()

    result = minimize(
        loss_func,
        x0,
        args=(df,),
        bounds=bounds,
        constraints=constraints,
        method="SLSQP",
        options={
            "maxiter": maxiter,
            "disp": False
        }
    )

    elapsed = time.time() - start_time

    best_params = make_params(result.x)

    print(f"{name} Results:")
    print("Success:", result.success)
    print("Message:", result.message)
    print("Params :", best_params)
    print("Loss   :", result.fun)
    print("Time   :", round(elapsed, 3), "seconds")

    return best_params, result.fun, elapsed, result


# ----------------------------
# Main
# ----------------------------

if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_PATH = BASE_DIR / "data" / "option.csv"
    PARAM_PATH = BASE_DIR / "data" / "heston_params.csv"

    df = load_option_data_csv(DATA_PATH)

    # Use call options only for calibration.
    df = df[df["Type"].str.lower() == "call"].copy()

    print("Number of options used for calibration:", len(df))
    print(df["Type"].value_counts())
    initial_guesses = load_heston_params_csv(PARAM_PATH)

    loss_functions = {
        "L1": loss_L1,
        "L2": loss_L2,
        "L3": loss_L3,
        "L4": loss_L4,
    }

    all_results = []

    for item in initial_guesses:
        guess_name = item["name"]
        init_params = item["params"]

        x0 = np.array([
            init_params.kappa_star,
            init_params.theta_star,
            init_params.sigma,
            init_params.rho,
            init_params.v0
        ], dtype=float)

        x0 = project_initial_guess(x0)

        print("\n==============================")
        print("Initial guess:", guess_name)
        print("Initial x0:", x0)
        print("Initial Feller value:", feller_constraint(x0))

        for loss_name, loss_func in loss_functions.items():
            params, loss, t, result_obj = run_calibration(
                loss_func, loss_name, x0, bounds, df
            )

            iv_mse = compute_iv_mse(df, params)
            feller_gap = 2 * params.kappa_star * params.theta_star - params.sigma ** 2

            all_results.append({
                "initial_guess": guess_name,
                "loss_type": loss_name,
                "kappa_star": params.kappa_star,
                "theta_star": params.theta_star,
                "sigma": params.sigma,
                "rho": params.rho,
                "v0": params.v0,
                "loss": loss,
                "iv_mse": iv_mse,
                "time": t,
                "success": result_obj.success,
                "message": result_obj.message,
                "feller_gap": feller_gap,
                "feller_satisfied": feller_gap >= -1e-6,
            })

    summary = pd.DataFrame(all_results)

    print("\n=== All Calibration Results ===")
    print(summary)

    best_by_own_loss = (
        summary[summary["success"] == True]
        .sort_values("loss")
        .groupby("loss_type", as_index=False)
        .first()
    )

    print("\n=== Best Result for Each Loss Function ===")
    print(best_by_own_loss)

    best_by_iv_mse = (
        summary[summary["success"] == True]
        .sort_values("iv_mse")
        .groupby("loss_type", as_index=False)
        .first()
    )

    print("\n=== Best Result by IV-MSE for Each Loss Function ===")
    print(best_by_iv_mse)

    print("\n=== Sorted by IV-MSE ===")
    print(summary.sort_values("iv_mse").head(10))

    summary.to_csv(BASE_DIR / "data" / "calibration_all_results.csv", index=False)


valid_results = summary[
    (summary["success"] == True) &  # Successfully converged
    (summary["feller_gap"] >= -1e-6) # feller_gap = 2 * kappa_star * theta_star - sigma**2
]

best_by_own_loss = (
    valid_results
    .sort_values("loss")
    .groupby("loss_type", as_index=False)
    .first()
)

best_by_own_loss.to_csv(
    BASE_DIR / "data" / "calibration_best_by_loss_feller.csv",
    index=False
)