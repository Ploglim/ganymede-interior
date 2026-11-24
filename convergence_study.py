import numpy as np
import time
import matplotlib.pyplot as plt
from pathlib import Path

from functions import grid
from functions import compute_profile
from verify_integrator import (analytical_solution, analytical_solution_linear, error_measures)
from verify_integrator import (R, rho_0, rho_centre, rho_surface)



def run_case(delta_r, case):
    """Run one test case ('homogeneous' or 'linear') at one step size.
    Returns the actual step, the runtime [s] and the error measures."""
    # Build the grid
    r = grid(R, delta_r)

    # Density array and matching analytical solution for this case
    if case == "homogeneous":
        rho = np.full_like(r, rho_0)
        M, g, p, MoI_factor, M_total, p_centre_check = analytical_solution(R, rho_0, r)
    elif case == "linear":
        a = (rho_surface - rho_centre) / R
        rho = rho_centre + a * r
        M, g, p, MoI_factor, M_total, p_centre_check = analytical_solution_linear(R, rho_centre, rho_surface, r)
    else:
        raise ValueError("case should be either 'homogeneous' or 'linear', no capitals.")

    # Timing the numerical solution
    t_0 = time.perf_counter()
    results = compute_profile(r, rho)
    t_1 = time.perf_counter()
    delta_t = t_1 - t_0

    # Errors
    errors = error_measures(results, M_an = M, g_an = g, p_an = p, MoI_factor_an = MoI_factor,
                            M_total_an = M_total, p_centre_an = p_centre_check)

    # Return a dict with results

    return {
        "dr": r[1] - r[0],   # actual step used [m]
        "runtime": delta_t,  # [s]
        "errors": errors,    # dict
    }


if __name__ == "__main__":
    FIG_DIR = Path(__file__).parent / "figures"
    FIG_DIR.mkdir(exist_ok=True)

    # Different orders of magnitude (log spaced), and some variability, with 333.3 to check with a noninteger
    delta_r_values = [100e3, 50e3, 20e3, 10e3, 5e3, 2e3, 1e3, 500, 333.3, 250, 100, 10]  # in m
    results_hom = []
    results_linear = []

    for delta_r in delta_r_values:
        results_hom.append(run_case(delta_r, case="homogeneous"))
        results_linear.append(run_case(delta_r, case="linear"))

    # --- Convergence plot: errors vs step size, one panel per test case ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, results, title in zip(axes, [results_hom, results_linear], ["Homogeneous", "Linear density"]):
        dr = np.array([res["dr"] for res in results])
        for key in ["M_total", "p_centre", "MoI_factor"]:
            err = np.array([abs(res["errors"][key]) for res in results])
            ax.loglog(dr, err, "o-", label=key)
        ax.loglog(dr, dr / R, "k--", label=r"$\Delta r / R$ (slope 1)")
        ax.set_xlabel(r"$\Delta r$ [m]")
        ax.set_ylabel("relative error [-]")
        ax.set_title(title)
        ax.legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "convergence_study.pdf", bbox_inches="tight")
    plt.show()

    # --- Runtime vs step size ---
    dr = np.array([res["dr"] for res in results_hom])
    runtime = np.array([res["runtime"] for res in results_hom])
    plt.loglog(dr, runtime, "o-")
    plt.xlabel(r"$\Delta r$ [m]")
    plt.ylabel("runtime [s]")
    plt.title("Runtime of compute_profile (homogeneous case)")

    plt.savefig(FIG_DIR / "runtime_study.pdf", bbox_inches="tight")
    plt.show()