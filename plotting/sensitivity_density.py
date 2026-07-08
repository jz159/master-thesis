import numpy as np
import matplotlib.pyplot as plt
from types import SimpleNamespace
from analytics.COS_density import cos_density_from_cf, heston_cf_log_return, truncation_range_heston

# ------------------------------------------------------------
# Best calibration parameters
# ------------------------------------------------------------
params_best = SimpleNamespace(
    kappa_star=4.00627,
    theta_star=0.03782,
    sigma=0.55050,
    rho=-0.69224,
    v0=0.01722
)


def make_params(**kwargs):
    d = vars(params_best).copy()
    d.update(kwargs)
    return SimpleNamespace(**d)


def common_truncation_range(T, r, q, param_list, L=12, padding=0.05):
    bounds = []

    for p in param_list:
        a, b = truncation_range_heston(
            T=T,
            r=r,
            q=q,
            kappa_star=p.kappa_star,
            theta_star=p.theta_star,
            sigma=p.sigma,
            rho=p.rho,
            v0=p.v0,
            L=L
        )
        bounds.append((a, b))

    a_common = min(a for a, b in bounds)
    b_common = max(b for a, b in bounds)

    width = b_common - a_common
    a_common -= padding * width
    b_common += padding * width

    return a_common, b_common, bounds

# ------------------------------------------------------------
# Fixed settings
# ------------------------------------------------------------
T_FIXED = 0.969863
R_FIXED = 0.038276
Q_FIXED = 0.003360

N = 512
L = 12
GRID_SIZE = 3000
PADDING = 0.05


def plot_param_effect_density(param_name, param_values, title, save_path=None):

    # 1. build scenarios
    param_list = [
        make_params(**{param_name: value})
        for value in param_values
    ]

    # 2. common truncation range
    a_common, b_common, _ = common_truncation_range(
        T=T_FIXED,
        r=R_FIXED,
        q=Q_FIXED,
        param_list=param_list,
        L=L,
        padding=PADDING
    )

    x_grid = np.linspace(a_common, b_common, GRID_SIZE)

    # 3. plot
    plt.figure(figsize=(12, 7))
    plt.grid(True)

    for value, p in zip(param_values, param_list):

        cf = lambda u, p=p: heston_cf_log_return(
            u=u,
            T=T_FIXED,
            r=R_FIXED,
            q=Q_FIXED,
            kappa=p.kappa_star,
            theta=p.theta_star,
            sigma=p.sigma,
            rho=p.rho,
            v0=p.v0
        )

        density = cos_density_from_cf(
            cf=cf,
            x_grid=x_grid,
            a=a_common,
            b=b_common,
            N=N
        )

        # 把 baseline 那条线标出来
        baseline_value = getattr(params_best, param_name)

        if np.isclose(value, baseline_value):
            plt.plot(
                x_grid,
                density,
                "k--",
                linewidth=2.8,
                label=f"Baseline: {param_name}={value:.5f}"
            )
        else:
            plt.plot(
                x_grid,
                density,
                linewidth=1.6,
                label=f"{param_name}={value:.5f}"
            )

    # x = 0 reference line
    plt.axvline(0.0, linestyle=":", linewidth=2, label=r"$x=0$")

    # set x-axis display range
    plt.xlim(-0.8, 0.8)

    # annotations using axes coordinates
    ax = plt.gca()

    ax.text(0.05,0.92,"Downside / left-tail region",
        transform=ax.transAxes,ha="left",va="top")

    ax.text(0.55,0.92,"Upside / right-tail region",
        transform=ax.transAxes,ha="left",va="top")

    plt.xlabel(r"$x=\log(S_T/S_0)$")
    plt.ylabel("Density")
    plt.title(title + rf", $T={T_FIXED:.4f}$")

    # display range
    plt.xlim(-0.8,0.8)

    plt.legend()
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()

if __name__ == "__main__":

    plot_param_effect_density("kappa_star",[0.5, 1.0, 4.00627, 7.0],
        "Effect of Mean Reversion Speed")

    plot_param_effect_density(
        "theta_star",
        [0.01, 0.02, 0.03782, 0.08],
        "Effect of Long-term Variance"
    )

    plot_param_effect_density(
        "v0",
        [0.01, 0.01722, 0.04, 0.08],
        "Effect of Initial Variance"
    )

    plot_param_effect_density(
        "rho",
        [-1, -0.69224, 0.00,1],
        "Effect of Return-Volatility Correlation"
    )

    plot_param_effect_density(
        "sigma",
        [0.00001, 0.55050, 1, 2],
        "Effect of Volatility of Volatility"
    )