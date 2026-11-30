import numpy as np
import time

from scipy.optimize import least_squares
from iv.calculate_iv import implied_vol
from data_preparing.load_data import HestonParamsQ


# kappa, theta, sigma, rho, v0
PARAM_BOUNDS = [(1e-6, 20.0), (1e-6, 1.0), (1e-6, 5.0), (-0.999, 0.999), (1e-6, 1.0)]
PARAM_LB = np.array([bound[0] for bound in PARAM_BOUNDS], dtype=float)
PARAM_UB = np.array([bound[1] for bound in PARAM_BOUNDS], dtype=float)


def create_heston_params_obj(x):
    return HestonParamsQ(kappa=float(x[0]), theta=float(x[1]), sigma=float(x[2]), rho=float(x[3]), v0=float(x[4]))


def params_to_array(heston_params):
    return np.array([heston_params.kappa, heston_params.theta, heston_params.sigma, heston_params.rho, heston_params.v0], dtype=float)


def feller_value(x):
    return 2.0 * x[0] * x[1] - x[2] ** 2


def objective_function(x, df, price_function, market_ivs, maturity_weights, price_kwargs = None):
    """
    weighted sum of squared relative differences between market-implied and model-implied volatilities
    x, market_ivs, maturity_weights: np.ndarray
    price_kwargs: dict
    """
    price_kwargs = price_kwargs or {}
    params = create_heston_params_obj(x)
    model_prices = np.asarray(price_function(df, params, **price_kwargs),dtype=float,).reshape(-1)
    model_ivs = np.empty(len(df), dtype=float)

    for i, row in enumerate(df.itertuples(index=False)):
        model_ivs[i] = implied_vol(float(row.S0), float(row.Strike), float(row.T), float(row.r), float(row.q),
                                   target_price=float(model_prices[i]), option_type=str(row.Type).lower())
    relative_errors = (model_ivs - market_ivs) / market_ivs

    return maturity_weights * relative_errors


def calibrate_heston_lsq(df, x0, price_function, pricer_name, price_kwargs = None, max_nfev = 300):
    """
    Run one Heston least-squares calibration.
    """
    work_df = df.reset_index(drop=True).copy()
    # Market IV
    market_ivs = work_df["IV_Web"].to_numpy(dtype=float)
    # Maturity weights
    maturity_group = work_df["T"].round(8)
    maturity_count = maturity_group.map(maturity_group.value_counts())
    maturity_weights = np.sqrt(1.0 / maturity_count.to_numpy(dtype=float))

    x0 = np.asarray(x0, dtype=float)
    x0 = np.clip(x0, PARAM_LB, PARAM_UB)

    start_time = time.perf_counter()

    result = least_squares(objective_function, x0, args=(work_df, price_function, market_ivs, maturity_weights, price_kwargs,),
                           bounds=(PARAM_LB, PARAM_UB), method="trf", max_nfev=max_nfev, ftol=1e-6, xtol=1e-6,
                           gtol=1e-6, verbose=0)

    time_used = time.perf_counter() - start_time

    # result.fun is the final residual vector.
    loss = float(np.dot(result.fun, result.fun))
    x = result.x
    current_feller = feller_value(x)

    return {
        "pricer": pricer_name,
        "success": bool(result.success),
        "message": str(result.message),

        "kappa": float(x[0]),
        "theta": float(x[1]),
        "sigma": float(x[2]),
        "rho": float(x[3]),
        "v0": float(x[4]),

        "loss": loss,
        "nfev": int(result.nfev),
        "time_seconds": float(time_used),

        "feller": float(current_feller),
        "feller_feasible": bool(current_feller >= -1e-6),

        "result": result,
        "status": int(result.status),
    }