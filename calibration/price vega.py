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
    (1e-6, 10.0),      # kappa_star > 0
    (1e-6, 1.0),      # theta_star > 0
    (1e-6, 5.0),      # sigma > 0
    (-0.999, 0.999),   # -1 < rho < 1
    (1e-6, 1.0)       # v0 > 0
]

#constraints = [{"type": "ineq", "fun": feller_constraint}]
constraints = []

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

#def Loss(x, df):
    params = HestonParamsQ(*x)
    error = 0.0
    n = 0

    try:
        model_prices = price_dataframe_cos(df, params)
    except Exception as e:
        print("Loss_price_vega pricing error:", e)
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

def Loss_MaturityBalanced(x, df):
    params = HestonParamsQ(*x)

    try:
        model_prices = price_dataframe_cos(df, params, N=256)
    except Exception as e:
        print("pricing error:", e)
        return 1e10

    df_tmp = df.copy()
    df_tmp["model_price"] = model_prices

    maturity_losses = []

    for T, group in df_tmp.groupby("T"):
        error = 0.0
        n = 0

        for row in group.itertuples(index=False):
            if row.IV_Web <= 1e-6 or row.T <= 1e-6:
                continue

            _, vega = bs_price(
                row.S0, row.Strike, row.T,
                row.r, row.q,
                row.IV_Web,
                row.Type
            )

            if np.isfinite(vega) and vega > 1e-6:
                error += ((row.Mid - row.model_price) ** 2) / (vega ** 2)
                n += 1

        if n > 0:
            maturity_losses.append(error / n)

    return np.mean(maturity_losses) if len(maturity_losses) > 0 else 1e10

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


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_PATH = BASE_DIR / "data" / "cleaned_call_only_heston_data.csv"
    PARAM_PATH = BASE_DIR / "data" / "generate_params.csv"

    df = load_option_data_csv(DATA_PATH)
    # Use otm call and otm put options only for calibration.
    #df = df[df["Type"].str.lower().isin(["call", "put"])].copy()

    # Use put options only for calibration.
    #df = df[df["Type"].str.lower() == "put"].copy()

    # Use call options only for calibration.
    df = df[df["Type"].str.lower() == "call"].copy()

    print("Number of options used for calibration:", len(df))
    print(df["Type"].value_counts())

    initial_guesses = load_heston_params_csv(PARAM_PATH)

    loss_functions = [("Loss_VegaWeightedPriceMSE", Loss_MaturityBalanced)]

    summary = []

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
        print("Initial loss:", Loss_MaturityBalanced(x0, df))

        for loss_name, loss_func in loss_functions:
            full_name = f"{loss_name}_{guess_name}"

            try:
                best_params, final_loss, elapsed, result = run_calibration(
                    loss_func=loss_func,
                    name=full_name,
                    x0=x0,
                    bounds=bounds,
                    df=df,
                    maxiter=300
                )

                summary.append({
                    "initial_guess": guess_name,
                    "loss_function": loss_name,
                    "status": "OK" if result.success else "NOT_CONVERGED",
                    "success": result.success,
                    "message": result.message,
                    "kappa_star": result.x[0],
                    "theta_star": result.x[1],
                    "sigma": result.x[2],
                    "rho": result.x[3],
                    "v0": result.x[4],
                    "feller": feller_constraint(result.x),
                    "loss": final_loss,
                    "time_seconds": elapsed
                })

            except Exception as e:
                print("\nCalibration failed. Continue to next initial guess.")
                print("Initial guess:", guess_name)
                print("Loss function:", loss_name)
                print("Error:", type(e).__name__, "-", e)

                summary.append({
                    "initial_guess": guess_name,
                    "loss_function": loss_name,
                    "status": "FAILED",
                    "success": False,
                    "message": f"{type(e).__name__}: {e}",
                    "kappa_star": np.nan,
                    "theta_star": np.nan,
                    "sigma": np.nan,
                    "rho": np.nan,
                    "v0": np.nan,
                    "feller": np.nan,
                    "loss": np.inf,
                    "time_seconds": np.nan
                })

                continue

    summary = pd.DataFrame(summary)

    print("\n=== All Calibration Results ===")
    print(summary.to_string(index=False))
    # ----------------------------
    # Save calibration results
    # ----------------------------

    summary = pd.DataFrame(summary)

    # delate colume
    summary_display = summary.drop(
        columns=["loss_function", "success", "message"]
    )

    # 按 loss 从小到大排序
    summary_display = summary_display.sort_values("loss")

    # save path
    RESULT_PATH = BASE_DIR / "results" / "calibration_price_vega_nofeller.csv"

    # save as csv
    summary_display.to_csv(RESULT_PATH, index=False)

    print("\n=== All Calibration Results Sorted by Loss ===")
    print(summary_display.to_string(index=False))

    print(f"\nCalibration results saved to: {RESULT_PATH}")

