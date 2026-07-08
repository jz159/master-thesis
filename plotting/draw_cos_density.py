import numpy as np
import matplotlib.pyplot as plt
from types import SimpleNamespace
from analytics.COS_density import cos_density_from_cf, heston_cf_log_return, truncation_range_heston, moments_from_density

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


# ------------------------------------------------------------
# Input maturities and rates
# ------------------------------------------------------------
maturities = [0.082192, 0.164384, 0.249315, 0.720548, 0.969863, 1.295890, 1.545205]
rates = [0.037200, 0.037289, 0.037796, 0.038076, 0.038276, 0.038951, 0.039499]

q_values = [0.005951, 0.002344, 0.005105, 0.003240, 0.003360, 0.003720, 0.004421]

N = 256
L = 12

# ------------------------------------------------------------
# Plot densities by maturity
# ------------------------------------------------------------
plt.figure(figsize=(10, 6))
plt.grid(True)

plt.xlabel(r"$x = \log(S_T/S_0)$")
plt.ylabel("Density")
plt.title("Heston Log-Return Density by Maturity")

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

    x_grid = np.linspace(a, b, 2000)
    density = cos_density_from_cf(cf, x_grid, a, b, N=N)

    stats = moments_from_density(x_grid, density)

    print(
        f"T={T:.6f}, r={r_T:.4f}, q={q_T:.4f}, "
        f"a={a:.4f}, b={b:.4f}, "
        f"integral={stats['integral']:.6f}, "
        f"mean={stats['mean']:.6f}, "
        f"std={stats['std']:.6f}, "
        f"skew={stats['skewness']:.6f}, "
        f"kurt={stats['kurtosis']:.6f}, "
        f"excess_kurt={stats['excess_kurtosis']:.6f}, "
        f"min_density={density.min():.6e}"
    )

    plt.plot(x_grid, density, label=f"T={T:.3f}")

plt.legend()
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# COS convergence check
# ------------------------------------------------------------
T_fixed = maturities[-1]
r_fixed = rates[-1]
q_fixed = q_values[-1]

cf_fixed = lambda u: heston_cf_log_return(
    u=u,
    T=T_fixed,
    r=r_fixed,
    q=q_fixed,
    kappa=params_best.kappa_star,
    theta=params_best.theta_star,
    sigma=params_best.sigma,
    rho=params_best.rho,
    v0=params_best.v0
)

a, b = truncation_range_heston(
    T=T_fixed,
    r=r_fixed,
    q=q_fixed,
    kappa_star=params_best.kappa_star,
    theta_star=params_best.theta_star,
    sigma=params_best.sigma,
    rho=params_best.rho,
    v0=params_best.v0,
    L=L
)

x_grid = np.linspace(a, b, 2000)

N_values = [4, 8, 16, 32, 64, 128, 256, 512]

plt.figure(figsize=(10, 6))
plt.grid(True)

plt.xlabel(r"$x = \log(S_T/S_0)$")
plt.ylabel("Density")
plt.title(f"Heston Density Recovery with COS Method, T={T_fixed:.3f}")

for N_test in N_values:

    density = cos_density_from_cf(
        cf=cf_fixed,
        x_grid=x_grid,
        a=a,
        b=b,
        N=N_test
    )

    stats = moments_from_density(x_grid, density)

    print(
        f"N={N_test:4d}, "
        f"integral={stats['integral']:.6f}, "
        f"mean={stats['mean']:.6f}, "
        f"std={stats['std']:.6f}, "
        f"skew={stats['skewness']:.6f}, "
        f"kurt={stats['kurtosis']:.6f}, "
        f"min_density={density.min():.6e}"
    )

    plt.plot(x_grid, density, label=f"N={N_test}")

plt.legend()
plt.tight_layout()
plt.show()

# plot_dir = r"C:\Users\urein\Desktop\master arbeit\Pycharmprojekt\figures\cos_density"