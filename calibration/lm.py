# calibration with COS method using LM optimizer
import numpy as np
import pandas as pd
from pathlib import Path
import time
from scipy.optimize import least_squares

from load_data import HestonParamsQ, load_option_data_csv, load_heston_params_csv
from pricers.COS import price_dataframe_cos
from analytics.calculate_iv import implied_vol_newton


# ----------------------------
# Feller condition only for reporting
# ----------------------------

def feller_constraint(x):
    kappa_star, theta_star, sigma, rho, v0 = x
    return 2.0 * kappa_star * theta_star - sigma**2


# ----------------------------
# Helpers
# ----------------------------

def make_params(x):
    return HestonParamsQ(
        kappa_star=float(x[0]),
        theta_star=float(x[1]),
        sigma=float(x[2]),
        rho=float(x[3]),
        v0=float(x[4])
    )


def residuals_iv_lm(x, df):
    """
    IV-based residuals for LM least-squares calibration.
    The optimizer minimizes:sum_i residual_i^2
    Here each residual is maturity-weighted:
        residual_i = sqrt(w_i / weight_sum) * (IV_market_i - IV_model_i)
    where
        w_i = 1 / number_of_options_at_the_same_maturity
    Therefore, each maturity contributes approximately equally.
    """

    penalty = 1e3

    if not np.all(np.isfinite(x)):
        return penalty * np.ones(len(df))

    try:
        params = make_params(x)

        model_prices = price_dataframe_cos(df, params, N=256)
        model_prices = np.asarray(model_prices, dtype=float)

    except Exception as e:
        print("Pricing error:", e)
        return penalty * np.ones(len(df))

    if len(model_prices) != len(df):
        print(f"Model price length mismatch: got {len(model_prices)}, expected {len(df)}")
        return penalty * np.ones(len(df))

    if not np.all(np.isfinite(model_prices)):
        print("Model prices contain NaN or inf.")
        return penalty * np.ones(len(df))

    # maturity weighting
    T_group = df["T"].round(8)
    n_per_maturity = T_group.map(T_group.value_counts()).to_numpy(dtype=float)

    weights = 1.0 / n_per_maturity
    weight_sum = np.sum(weights)

    residuals = []

    for i, row in enumerate(df.itertuples(index=False)):
        try:
            model_price = model_prices[i]

            iv_model = implied_vol_newton(row.S0,row.Strike,row.T,row.r,row.q,
                target_price=model_price,option_type=row.Type)

            if (iv_model is None
                or not np.isfinite(iv_model)
                or not np.isfinite(row.IV_Web)
            ):
                return penalty * np.ones(len(df))

            raw_residual = row.IV_Web - iv_model

            weighted_residual = np.sqrt(weights[i] / weight_sum) * raw_residual

            residuals.append(weighted_residual)

        except Exception as e:
            print(f"IV error at row {i}: {e}")
            return penalty * np.ones(len(df))

    residuals = np.asarray(residuals, dtype=float)

    if not np.all(np.isfinite(residuals)):
        return penalty * np.ones(len(df))

    return residuals


def run_calibration_lm(residual_func, name, x0, df, max_nfev=300):
    print(f"\n=== Running {name} Calibration with LM ===")
    print("Initial x0:", x0)

    start_time = time.time()

    result = least_squares(
        residual_func,
        x0=x0,
        args=(df,),
        method="lm",
        max_nfev=max_nfev,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8
    )

    elapsed = time.time() - start_time

    best_params = make_params(result.x)

    # least_squares cost = 0.5 * sum(residuals**2)
    final_loss = 2.0 * result.cost

    print(f"{name} Results:")
    print("Success:", result.success)
    print("Message:", result.message)
    print("Params :", best_params)
    print("Loss   :", final_loss)
    print("Time   :", round(elapsed, 3), "seconds")
    print("Nfev   :", result.nfev)
    print("Feller :", feller_constraint(result.x))

    return best_params, final_loss, elapsed, result


# ----------------------------
# Main
# ----------------------------

if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent

    DATA_PATH = BASE_DIR / "data" / "cleaned_call_only_heston_data.csv"
    PARAM_PATH = BASE_DIR / "data" / "generate_params.csv"

    df = load_option_data_csv(DATA_PATH)

    # Use call options only for calibration.
    df = df[df["Type"].str.lower() == "call"].copy()

    print("Number of options used for calibration:", len(df))
    print(df["Type"].value_counts())

    if len(df) < 5:
        raise ValueError(
            "LM requires the number of residuals to be at least the number of parameters. "
            "For the Heston model, you need at least 5 option observations."
        )

    initial_guesses = load_heston_params_csv(PARAM_PATH)

    residual_functions = [
        ("Residuals_iv_LM", residuals_iv_lm)
    ]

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

        print("\n==============================")
        print("Initial guess:", guess_name)
        print("Initial x0:", x0)
        print("Initial Feller value:", feller_constraint(x0))

        initial_residuals = residuals_iv_lm(x0, df)
        initial_loss = np.sum(initial_residuals**2)

        print("Initial loss:", initial_loss)

        for residual_name, residual_func in residual_functions:
            full_name = f"{residual_name}_{guess_name}"

            best_params, final_loss, elapsed, result = run_calibration_lm(
                residual_func=residual_func,
                name=full_name,
                x0=x0,
                df=df,
                max_nfev=300
            )

            summary.append({
                "initial_guess": guess_name,
                "residual_function": residual_name,
                "success": result.success,
                "message": result.message,
                "kappa_star": result.x[0],
                "theta_star": result.x[1],
                "sigma": result.x[2],
                "rho": result.x[3],
                "v0": result.x[4],
                "feller": feller_constraint(result.x),
                "loss": final_loss,
                "time_seconds": elapsed,
                "nfev": result.nfev
            })

    summary = pd.DataFrame(summary)

    print("\n=== All Calibration Results ===")
    print(summary.to_string(index=False))

    # ----------------------------
    # Save calibration results
    # ----------------------------

    summary_display = summary.drop(
        columns=["residual_function", "success", "message"]
    )

    summary_display = summary_display.sort_values("loss")

    RESULT_PATH = BASE_DIR / "results" / "calibration30_iv_lm_no_bounds.csv"

    summary_display.to_csv(RESULT_PATH, index=False)

    print("\n=== All Calibration Results Sorted by Loss ===")
    print(summary_display.to_string(index=False))

    print(f"\nCalibration results saved to: {RESULT_PATH}")