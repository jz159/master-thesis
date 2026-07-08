# calibration with COS method using scipy least_squares
import numpy as np
import pandas as pd
from pathlib import Path
import time
from scipy.optimize import least_squares

from load_data import HestonParamsQ, load_option_data_csv, load_heston_params_csv
from pricers.COS import price_dataframe_cos
from analytics.calculate_iv import implied_vol_newton


# ----------------------------
# Bounds and Feller condition
# ----------------------------

def feller_constraint(x):
    """
    Feller condition:
        2 * kappa * theta - sigma^2 >= 0
    """
    kappa_star, theta_star, sigma, rho, v0 = x
    return 2.0 * kappa_star * theta_star - sigma**2


bounds = [
    (1e-6, 20.0),       # kappa_star > 0
    (1e-6, 1.0),        # theta_star > 0
    (1e-6, 5.0),        # sigma > 0
    (-0.999, 0.999),    # -1 < rho < 1
    (1e-6, 1.0)         # v0 > 0
]

lb = np.array([b[0] for b in bounds], dtype=float)
ub = np.array([b[1] for b in bounds], dtype=float)


# ----------------------------
# Feller penalty settings
# ----------------------------

USE_FELLER_PENALTY = True

# Literature-style penalization factor
# Objective contribution:
#     lambda * max(sigma^2 - 2*kappa*theta, 0)
FELLER_LAMBDA = 0.01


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


def project_initial_guess_to_bounds(x0):
    """
    Project initial guess into parameter bounds only.
    The Feller condition is not enforced here.
    It is handled only through the soft penalty term.
    """
    x = np.array(x0, dtype=float).copy()

    for i, (lo, hi) in enumerate(bounds):
        x[i] = np.clip(x[i], lo, hi)

    return x


def feller_violation_value(x):
    """
    Violation of the Feller condition:
        max(sigma^2 - 2*kappa*theta, 0)
    """
    feller_value = feller_constraint(x)
    return max(0.0, -feller_value)


def feller_penalty_value(x):
    """
    Literature-style Feller penalty in the objective:
        lambda * max(sigma^2 - 2*kappa*theta, 0)
    """
    return FELLER_LAMBDA * feller_violation_value(x)


def feller_penalty_residual(x):
    """
    Since scipy least_squares minimizes sum of squared residuals,
    return sqrt(lambda * violation), so that:

        residual^2 = lambda * violation
    """
    return np.sqrt(feller_penalty_value(x))


# ----------------------------
# Residual vector for least_squares
# ----------------------------

def residuals_iv(x, df, add_feller_penalty=True):
    df = df.reset_index(drop=True)

    n_options = len(df)

    use_penalty = add_feller_penalty and USE_FELLER_PENALTY
    n_extra = 1 if use_penalty else 0

    residuals = np.zeros(n_options + n_extra)

    params = make_params(x)

    IV_EPS = 1e-8
    BIG_RESIDUAL = 1e3

    # Count number of options per maturity
    T_group = df["T"].round(8)
    n_per_maturity = T_group.map(T_group.value_counts())

    try:
        model_prices = price_dataframe_cos(df, params, N=256)
        model_prices = np.asarray(model_prices, dtype=float)

    except Exception as e:
        print("Pricing error:", e)
        residuals[:] = BIG_RESIDUAL
        return residuals

    if len(model_prices) != n_options:
        print(f"Model price length mismatch: got {len(model_prices)}, expected {n_options}")
        residuals[:] = BIG_RESIDUAL
        return residuals

    if not np.all(np.isfinite(model_prices)):
        print("Model prices contain NaN or inf.")
        residuals[:] = BIG_RESIDUAL
        return residuals

    for i, row in enumerate(df.itertuples(index=False)):
        try:
            model_price = float(model_prices[i])

            S0 = float(row.S0)
            K = float(row.Strike)
            T = float(row.T)
            r = float(row.r)
            q = float(row.q)
            market_iv = float(row.IV_Web)
            option_type = str(row.Type).lower()

            if not np.isfinite(model_price):
                residuals[i] = BIG_RESIDUAL
                continue

            if not np.isfinite(market_iv) or market_iv <= IV_EPS:
                residuals[i] = BIG_RESIDUAL
                continue

            if not np.isfinite(T) or T <= 0:
                residuals[i] = BIG_RESIDUAL
                continue

            iv_model = implied_vol_newton(
                S0,
                K,
                T,
                r,
                q,
                target_price=model_price,
                option_type=option_type
            )

            if (
                iv_model is None
                or not np.isfinite(iv_model)
                or iv_model <= 0
                or iv_model > 5.0
            ):
                residuals[i] = BIG_RESIDUAL
                continue

            # Relative IV error:
            #     (market IV - model IV) / market IV
            relative_error = (market_iv - iv_model) / market_iv

            # Maturity weighting:
            # because least_squares minimizes sum(residuals^2),
            # use sqrt(1 / N_T) here.
            n_T = n_per_maturity.iloc[i]
            maturity_weight = np.sqrt(1.0 / n_T)

            residuals[i] = maturity_weight * relative_error

        except Exception as e:
            print(f"IV residual error at row {i}: {e}")
            residuals[i] = BIG_RESIDUAL

    # Add soft Feller penalty as one additional residual
    if use_penalty:
        residuals[-1] = feller_penalty_residual(x)

    return residuals


def raw_iv_sse_value(x, df):
    """
    Raw weighted IV sum of squared errors, without Feller penalty.
    This is the IV part of the least-squares objective.
    """
    r = residuals_iv(x, df, add_feller_penalty=False)
    return np.sum(r**2)


def iv_loss_value(x, df):
    """
    Average weighted IV loss across maturities.
    This does not include the Feller penalty.
    """
    raw_iv_sse = raw_iv_sse_value(x, df)

    n_maturities = df["T"].round(8).nunique()

    if n_maturities <= 0:
        return np.nan

    return raw_iv_sse / n_maturities


# ----------------------------
# Calibration runner
# ----------------------------

def run_calibration_lsq(name, x0, df, max_nfev=300):
    print(f"\n=== Running {name} Calibration with least_squares ===")
    print("Initial x0:", x0)
    print("Initial Feller value:", feller_constraint(x0))
    print("Initial Feller violation:", feller_violation_value(x0))
    print("Initial Feller penalty:", feller_penalty_value(x0))
    print("Initial IV loss:", iv_loss_value(x0, df))

    start_time = time.time()

    result = least_squares(
        residuals_iv,
        x0,
        args=(df,),
        bounds=(lb, ub),
        method="trf",
        max_nfev=max_nfev,
        ftol=1e-6,
        xtol=1e-6,
        gtol=1e-6,
        verbose=0
    )

    elapsed = time.time() - start_time

    best_params = make_params(result.x)

    # scipy least_squares result.cost = 0.5 * sum(residuals**2)
    total_lsq_loss = 2.0 * result.cost

    # IV-only losses without Feller penalty
    raw_iv_sse = raw_iv_sse_value(result.x, df)
    final_iv_loss = iv_loss_value(result.x, df)

    # Feller diagnostics
    feller_value = feller_constraint(result.x)
    feller_violation = feller_violation_value(result.x)
    feller_penalty = feller_penalty_value(result.x)

    print(f"{name} Results:")
    print("Success:", result.success)
    print("Message:", result.message)
    print("Params :", best_params)
    print("Raw IV SSE:", raw_iv_sse)
    print("Feller penalty:", feller_penalty)
    print("Total LSQ Loss:", total_lsq_loss)
    print("IV Loss:", final_iv_loss)
    print("Feller:", feller_value)
    print("Feller violation:", feller_violation)
    print("Feller feasible:", feller_value >= -1e-6)
    print("Nfev:", result.nfev)
    print("Time:", round(elapsed, 3), "seconds")

    return {
        "best_params": best_params,
        "final_iv_loss": final_iv_loss,
        "raw_iv_sse": raw_iv_sse,
        "total_lsq_loss": total_lsq_loss,
        "feller_value": feller_value,
        "feller_violation": feller_violation,
        "feller_penalty": feller_penalty,
        "elapsed": elapsed,
        "result": result
    }


# ----------------------------
# Main
# ----------------------------

if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_PATH = BASE_DIR / "data" / "cleaned_call_only_heston_data.csv"
    PARAM_PATH = BASE_DIR / "data" / "generate_params.csv"

    RESULT_DIR = BASE_DIR / "results"
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_option_data_csv(DATA_PATH)

    # Use call options only for calibration
    df = df[df["Type"].str.lower() == "call"].copy()
    df = df.reset_index(drop=True)

    print("Number of options used for calibration:", len(df))
    print(df["Type"].value_counts())
    print("Number of maturities:", df["T"].round(8).nunique())

    # Important:
    # IV_Web should be in decimal form.
    # Example: 0.25 means 25%.
    # If your CSV uses 25 for 25%, uncomment this line:
    # df["IV_Web"] = df["IV_Web"] / 100.0

    initial_guesses = load_heston_params_csv(PARAM_PATH)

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

        x0 = project_initial_guess_to_bounds(x0)

        print("\n==============================")
        print("Initial guess:", guess_name)
        print("Initial x0:", x0)
        print("Initial Feller value:", feller_constraint(x0))
        print("Initial Feller violation:", feller_violation_value(x0))
        print("Initial Feller penalty:", feller_penalty_value(x0))
        print("Initial IV loss:", iv_loss_value(x0, df))

        full_name = f"Penalty_Lambda_{FELLER_LAMBDA}_{guess_name}"

        calib = run_calibration_lsq(
            name=full_name,
            x0=x0,
            df=df,
            max_nfev=300
        )

        result = calib["result"]

        summary.append({
            "initial_guess": guess_name,
            "success": result.success,
            "message": result.message,
            "kappa_star": result.x[0],
            "theta_star": result.x[1],
            "sigma": result.x[2],
            "rho": result.x[3],
            "v0": result.x[4],
            "feller": calib["feller_value"],
            "feller_violation": calib["feller_violation"],
            "feller_penalty": calib["feller_penalty"],
            "feller_feasible": calib["feller_value"] >= -1e-6,
            "iv_loss": calib["final_iv_loss"],
            "raw_iv_sse": calib["raw_iv_sse"],
            "total_lsq_loss": calib["total_lsq_loss"],
            "nfev": result.nfev,
            "time_seconds": calib["elapsed"]
        })

    summary = pd.DataFrame(summary)

    print("\n=== All Calibration Results ===")
    print(summary.to_string(index=False))

    # ----------------------------
    # Save calibration results
    # ----------------------------

    summary_display = summary.drop(columns=["success", "message"])

    # Sort by the actual optimization objective including Feller penalty
    summary_display = summary_display.sort_values("total_lsq_loss")

    lambda_tag = str(FELLER_LAMBDA).replace(".", "p")
    RESULT_PATH = RESULT_DIR / f"calibration_iv_least_squares_penalty.csv"

    summary_display.to_csv(RESULT_PATH, index=False)

    print("\n=== All Calibration Results Sorted by Total LSQ Loss ===")
    print(summary_display.to_string(index=False))

    print(f"\nCalibration results saved to: {RESULT_PATH}")