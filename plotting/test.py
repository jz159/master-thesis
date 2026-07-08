## pdf Standard normal
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from types import SimpleNamespace

from analytics.COS_density import (
    cos_density_from_cf,
    heston_cf_log_return,
    truncation_range_heston,
    moments_from_density
)


params_best = SimpleNamespace(
    kappa_star=4.00627,
    theta_star=0.03782,
    sigma=0.55050,
    rho=-0.69224,
    v0=0.01722
)

maturities = [0.082192, 0.164384, 0.249315, 0.720548, 0.969863, 1.295890, 1.545205]

rates = [0.037200, 0.037289, 0.037796, 0.038076, 0.038276, 0.038951, 0.039499]

q_values = [0.005951, 0.002344, 0.005105, 0.003240, 0.003360, 0.003720, 0.004421]

N = 256
L = 12

plt.figure(figsize=(10, 6))

for T, r_T, q_T in zip(maturities, rates, q_values):

    cf = lambda u, T=T, r_T=r_T, q_T=q_T: heston_cf_log_return(
        u=u,
        T=T,
        r=r_T,
        q=q_T,
        kappa=params_best.kappa_star,
        theta=params_best.theta_star,
        sigma=params_best.sigma,
        rho=params_best.rho,
        v0=params_best.v0
    )

    a, b = truncation_range_heston(
        T=T,
        r=r_T,
        q=q_T,
        kappa_star=params_best.kappa_star,
        theta_star=params_best.theta_star,
        sigma=params_best.sigma,
        rho=params_best.rho,
        v0=params_best.v0,
        L=L
    )

    x_grid = np.linspace(a, b, 3000)

    heston_density = cos_density_from_cf(
        cf=cf,
        x_grid=x_grid,
        a=a,
        b=b,
        N=N
    )

    stats = moments_from_density(x_grid, heston_density)

    mu_heston = stats["mean"]
    std_heston = stats["std"]

    z_grid = (x_grid - mu_heston) / std_heston
    heston_density_z = std_heston * heston_density

    plt.plot(
        z_grid,
        heston_density_z,
        linewidth=1.8,
        label=f"T={T:.3f}"
    )

    print(
        f"T={T:.6f}, "
        f"skew={stats['skewness']:.6f}, "
        f"excess_kurt={stats['excess_kurtosis']:.6f}"
    )

# Standard normal benchmark
z_ref = np.linspace(-5, 5, 1000)
plt.plot(
    z_ref,
    norm.pdf(z_ref),
    "k--",
    linewidth=2.5,
    label="Standard normal / standardized BS"
)

plt.xlim(-5, 5)
plt.xlabel(r"$z = (x-\mu_T)/\sigma_T$")
plt.ylabel("Density")
plt.title("Standardized Heston Density by Maturity vs Standard Normal")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()