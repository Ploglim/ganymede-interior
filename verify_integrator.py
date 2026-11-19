from functions import grid
from functions import compute_profile
from functions import G  # Gravitational constant (in m^3/(kg.s^2))
import numpy as np
import matplotlib.pyplot as plt

# Ganymede parameters (source in Assignment 1 report table)
R = 2631.2*10**3  # m
rho_0 = 1942  # kg/m^3

# delta_r values, ready to be changed for sweep
delta_r = 1000  # m

# Linear-case parameters
k = 0.3  # rho_c/rho_s
rho_centre = 4 * rho_0 / (1 + 3*k)  # kg/m^3, from M(R): mean density = (rho_c + 3 rho_s)/4, lecture 1.1, slide 38
rho_surface = k * rho_centre  # kg/m^3

# Setting up distance/rho grids for compute_profile func
r = grid(R, delta_r)
rho = np.full_like(r, rho_0)

def analytical_solution(R, rho_0, r):

    M = 4/3 * np.pi * rho_0 * r**3
    g = 4/3 * np.pi * G * rho_0 * r
    p = 2/3 * np.pi * G * rho_0**2 * (R**2 - r**2)
    MoI_factor = 0.4

    M_total = 4/3 * np.pi * rho_0 * R**3
    p_centre_check = 3*G*M_total**2/(8*np.pi*R**4)  # To compare with p[0], matching formula from given Matlab script

    return M, g, p, MoI_factor, M_total, p_centre_check


def analytical_solution_linear(R, rho_centre, rho_surface, r):
    a = (rho_surface - rho_centre) / R  # slope of linear profile rho(r) = rho_centre + a*r, s.t. rho(R) = rho_surface
    M = 4 * np.pi * (rho_centre * r ** 3 / 3 + a * r ** 4 / 4)
    # dM = 4*pi*rho*r^2 dr (slide 70, lecture 1.1) integrated from 0 to r with linear rho

    g = 4*np.pi*G*(rho_centre * r/3 + a*r**2/4)  # Take g = GM/r^2 then input the expression for M and simplify

    p = 4*np.pi*G * ( rho_centre**2*(R**2-r**2)/6 + 7*a*rho_centre*(R**3-r**3)/36 + a**2*(R**4-r**4)/16 )
    # dp = −ρg dr (slide 70) integrated from r to R with p(R) = 0; product ρ·g expanded into r, r², r³ terms.

    epsilon = rho_centre/rho_surface  # assumed definition (not given on slide 38); verified against the numerical MoI factor
    F = 1-1/epsilon
    MoI_factor = (0.4-F/3)/(1-3/4*F) # All 3 lines from slide 38, lecture 1.1

    M_total = 4*np.pi*(rho_centre*R**3/3+a*R**4/4)  # Formula for M but evaluated at R
    p_centre = 4*np.pi*G * ( rho_centre**2*R**2/6 + 7*a*rho_centre*R**3/36 + a**2*R**4/16 ) # Formula for p but evaluated at r=0

    return M, g, p, MoI_factor, M_total, p_centre



def plot_comparison(results, M_an, g_an, p_an):
    """Plot M, g and p against r: numerical (solid) vs analytical (dashed)."""
    r = results["r"] / 1e3  # km

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].plot(r, results["M"], label="numerical")
    axes[0].plot(r, M_an, "--", label="analytical")
    axes[0].set_ylabel("M [kg]")

    axes[1].plot(r, results["g"], label="numerical")
    axes[1].plot(r, g_an, "--", label="analytical")
    axes[1].set_ylabel("g [m/s$^2$]")

    axes[2].plot(r, results["p"] / 1e9, label="numerical")
    axes[2].plot(r, p_an / 1e9, "--", label="analytical")
    axes[2].set_ylabel("p [GPa]")

    for ax in axes:
        ax.set_xlabel("r [km]")
        ax.legend()

    plt.tight_layout()
    plt.show()


def error_measures(results, M_an, g_an, p_an, MoI_factor_an, M_total_an, p_centre_an):
    """Error measures of the numerical profile against the analytical solution.
    Profile errors are scaled by a reference value: M(R), g(R) and p(0)."""
    errors = {
        "M_profile": np.max(np.abs(results["M"] - M_an)) / M_total_an,
        "g_profile": np.max(np.abs(results["g"] - g_an)) / g_an[-1],
        "p_profile": np.max(np.abs(results["p"] - p_an)) / p_centre_an,
        "M_total": (results["M_total"] - M_total_an) / M_total_an,
        "p_centre": (results["p_centre"] - p_centre_an) / p_centre_an,
        "MoI_factor": (results["MoI_factor"] - MoI_factor_an) / MoI_factor_an,
    }
    return errors


def plot_errors(results, M_an, g_an, p_an):
    """Plot the scaled errors (numerical - analytical) of M, g and p against r."""
    r = results["r"] / 1e3  # km

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].plot(r, (results["M"] - M_an) / M_an[-1])
    axes[0].set_ylabel("(M_num - M_an) / M(R)")

    axes[1].plot(r, (results["g"] - g_an) / g_an[-1])
    axes[1].set_ylabel("(g_num - g_an) / g(R)")

    axes[2].plot(r, (results["p"] - p_an) / p_an[0])
    axes[2].set_ylabel("(p_num - p_an) / p(0)")

    for ax in axes:
        ax.set_xlabel("r [km]")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    # --- Test 1: homogeneous sphere ---
    print("Homogeneous sphere:")
    M_an, g_an, p_an, MoI_factor, M_total, p_centre = analytical_solution(R, rho_0, r)
    results = compute_profile(r, rho)
    plot_comparison(results, M_an, g_an, p_an)

    errors = error_measures(results, M_an, g_an, p_an, MoI_factor, M_total, p_centre)
    for name, value in errors.items():
        print(f"{name:12s} {value: .3e}")
    plot_errors(results, M_an, g_an, p_an)

    # --- Test 2: linear density ---
    print("\nLinear density (k = rho_surface/rho_centre = " + str(k) + "):")
    a = (rho_surface - rho_centre) / R
    rho_lin = rho_centre + a * r  # linear density on the grid

    M_an, g_an, p_an, MoI_factor, M_total, p_centre = analytical_solution_linear(R, rho_centre, rho_surface, r)
    results = compute_profile(r, rho_lin)
    plot_comparison(results, M_an, g_an, p_an)

    errors = error_measures(results, M_an, g_an, p_an, MoI_factor, M_total, p_centre)
    for name, value in errors.items():
        print(f"{name:12s} {value: .3e}")
    plot_errors(results, M_an, g_an, p_an)

    print("Numerical MoI factor:", results["MoI_factor"], " analytical:", MoI_factor)