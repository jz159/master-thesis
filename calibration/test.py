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

constraints = [{"type": "ineq", "fun": feller_constraint}]
# constraints = []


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


def loss_iv(x, df):
    """
    Relative IV-based global calibration loss with maturity weighting.

    Objective:
        sum_T 1/N_T * sum_{K in K_T}
        [ (IV_market(K,T) - IV_model(phi,K,T)) / IV_market(K,T) ]^2

    In the code below, we return the weighted average version.
    Multiplying the whole objective by a constant does not change the optimizer result.
    """

    params = make_params(x)

    error = 0.0
    weight_sum = 0.0

    IV_EPS = 1e-8

    # 如果 df 的 index 不是 0,1,2,...，这里 reset 一下更安全
    df = df.reset_index(drop=True)

    # 自动检测每个 maturity 下有多少 options
    T_group = df["T"].round(8)
    n_per_maturity = T_group.map(T_group.value_counts())

    try:
        model_prices = price_dataframe_cos(df, params, N=256)
        model_prices = np.asarray(model_prices, dtype=float)
    except Exception as e:
        print("Pricing error:", e)
        return 1e10

    if len(model_prices) != len(df):
        print(f"Model price length mismatch: got {len(model_prices)}, expected {len(df)}")
        return 1e10

    if not np.all(np.isfinite(model_prices)):
        print("Model prices contain NaN or inf.")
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

            market_iv = float(row.IV_Web)

            if (
                iv_model is not None
                and np.isfinite(iv_model)
                and np.isfinite(market_iv)
                and market_iv > IV_EPS
            ):
                # relative IV error
                residual = (market_iv - iv_model) / market_iv

                # 当前 option 所属 maturity 的样本数量
                n_T = n_per_maturity.iloc[i]

                # maturity weighting: 1 / N_T
                w = 1.0 / n_T

                error += w * residual**2
                weight_sum += w

            else:
                # 如果 IV 无效，给一个大的 penalty
                return 1e10

        except Exception as e:
            print(f"IV error at row {i}: {e}")
            return 1e10

    return error / weight_sum if weight_sum > 0 else 1e10

def run_calibration(loss_func, name, x0, bounds, df, maxiter=300):
    print(f"\n=== Running {name} Calibration ===")
    print("Initial x0:", x0)

    start_time = time.time()

    result = minimize(loss_func,x0,args=(df,),bounds=bounds,constraints=constraints,method="SLSQP",
                      options={"maxiter": maxiter,"ftol": 1e-6,"disp": False})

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

    # Use call options only for calibration.
    df = df[df["Type"].str.lower() == "call"].copy()

    print("Number of options used for calibration:", len(df))
    print(df["Type"].value_counts())

    initial_guesses = load_heston_params_csv(PARAM_PATH)

    loss_functions = [("Loss_iv", loss_iv)]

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
        print("Initial loss:", loss_iv(x0, df))

        for loss_name, loss_func in loss_functions:
            full_name = f"{loss_name}_{guess_name}"

            best_params, final_loss, elapsed, result = run_calibration(loss_func=loss_func,name=full_name,
                x0=x0,bounds=bounds,df=df,maxiter=300)

            summary.append({
                "initial_guess": guess_name,
                "loss_function": loss_name,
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

    summary = pd.DataFrame(summary)

    print("\n=== All Calibration Results ===")
    print(summary.to_string(index=False))
    # ----------------------------
    # Save calibration results
    # ----------------------------

    summary = pd.DataFrame(summary)

    #set tolerance
    FELLER_TOL = 1e-6

    summary["feller_feasible"] = summary["feller"] >= -FELLER_TOL

    # delate colume
    summary_display = summary.drop(
        columns=["loss_function", "success", "message"]
    )

    summary_display = summary_display.sort_values("loss")

    RESULT_PATH = BASE_DIR / "results" / "calibration30ivnew.csv"

    summary_display.to_csv(RESULT_PATH, index=False)

    print("\n=== All Calibration Results Sorted by Loss ===")
    print(summary_display.to_string(index=False))

    print(f"\nCalibration results saved to: {RESULT_PATH}")

