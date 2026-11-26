from m1_layered import R, D_Ih, D_ocean, M_obs, MoI_obs, rho_table, run_m1_model, build_layer_grid
from m2_parameters import materials, T_centre, T_surface
from m2_thermal import temperature_profile, rayleigh_number, k_ice_Ih
from functions import compute_profile
import numpy as np
from scipy.optimize import fsolve
import matplotlib.pyplot as plt
from pathlib import Path

def eos_density(lay, p, T, rho0):
    """Density [kg/m^3] of layer lay at pressure p [Pa] and temperature T [K].
    Linear EoS with alpha, K, p_ref, T_ref from Table 1 (m2_parameters) and
    rho0 is passed in because the mantle's is fitted."""

    m = materials[lay]
    return rho0 * (1 - m["alpha"] * (T - m["T_ref"]) + (p - m["p_ref"]) / m["K"])

def check_eos_density():
    """Check eos_density: returns rho0 at the reference point, and the right sign and size of the T and p terms."""
    for lay in ["ice_Ih", "ocean", "hp_ice", "mantle", "core"]:
        m = materials[lay]
        rho = eos_density(lay, m["p_ref"], m["T_ref"], m["rho0"])
        print(f"{lay:7s} at reference point: {rho:.2f} (should be {m['rho0']})")

    m = materials["mantle"]
    rho_cold = eos_density("mantle", m["p_ref"], m["T_ref"] - 100, m["rho0"])
    rho_deep = eos_density("mantle", m["p_ref"] + 1e9, m["T_ref"], m["rho0"])
    print(f"mantle 100 K colder: {100 * (rho_cold / m['rho0'] - 1):+.3f} % (should be +0.480)")
    print(f"mantle +1 GPa: {100 * (rho_deep / m['rho0'] - 1):+.3f} % (should be +1.176)")


def density_profile(r, layer, r_prev, p_prev, T_prev, rho0_mantle):
    """Density [kg/m^3] at every grid point. p and T come from the previous iteration, interpolated
    onto this grid; Table 1 rho0 for every layer except the mantle, which gets rho0_mantle."""
    p = np.interp(r, r_prev, p_prev)
    T = np.interp(r, r_prev, T_prev)

    rho= np.zeros(len(r))

    for lay in ["core", "mantle", "hp_ice", "ocean", "ice_Ih"]:
        if lay != "mantle":
            rho[layer == lay] = eos_density(lay, p[layer == lay], T[layer == lay], materials[lay]["rho0"])
        else:
            rho[layer == lay] = eos_density(lay, p[layer == lay], T[layer == lay], rho0_mantle)

    return rho


def m2_residuals(x, R_rock, r_prev, p_prev, T_prev):
    """Relative misfits in mass and C/MR^2 for x = [rho0_mantle / 1e3, R_core / 1e3].
    R_rock is fixed; densities from the EoS with p and T of the previous iteration.
    Function to drive to zero with fsolve."""

    # x is scaled so fsolve sees two numbers of similar size
    rho0_mantle = x[0] * 1e3
    R_core = x[1] * 1e3

    try:
        r, layer = build_layer_grid(R_rock, R_core)
    except ValueError:  # impossible layer geometry: large misfit pushes fsolve back
        return 10.0, 10.0

    rho = density_profile(r, layer, r_prev, p_prev, T_prev, rho0_mantle)

    results = compute_profile(r, rho)
    M, MoI = results["M_total"], results["MoI_factor"]

    return (M - M_obs) / M_obs, (MoI - MoI_obs) / MoI_obs


def check_m2_residuals(R_rock, R_core, r, res, T, rho_nom):
    """Check m2_residuals: sign of the misfits, the impossible-geometry guard, and that it reduces to M1."""
    # (a) Table 1 mantle on the M1 mean radii: too much mass, C/MR^2 too low
    print("Table 1 mantle:", m2_residuals([3.385, R_core / 1e3], R_rock, r, res["p"], T),
          "(expect about +0.035 to +0.04 and about -0.014)")
    # (b) lighter mantle -> smaller mass misfit
    print("rho0 = 3200:   ", m2_residuals([3.200, R_core / 1e3], R_rock, r, res["p"], T),
          "(mass misfit should be smaller than in (a))")
    # (c) impossible geometry -> large misfits, no crash
    print("negative core: ", m2_residuals([3.385, -10.0], R_rock, r, res["p"], T), "(should be (10.0, 10.0))")

    # (d) reduce to M1: no thermal or pressure effect, M1 nominal densities -> M1 mean model fits exactly
    saved = {lay: dict(values) for lay, values in materials.items()}
    for lay in materials:
        materials[lay]["alpha"] = 0.0
        materials[lay]["K"] = 1e30
        materials[lay]["rho0"] = rho_nom[lay]
    print("reduced to M1: ", m2_residuals([3.325, R_core / 1e3], R_rock, r, res["p"], T),
          "(both should be ~1e-6 or smaller)")
    for lay in materials:
        materials[lay] = saved[lay]   # put Table 1 back


def iterate_m2(T_c, R_rock, R_core, res, Ra_ice, tol=100.0, max_iter=20):
    """Iterate EoS densities, mantle rho0, R_core and temperature until R_core changes by less than tol [m].
    Starts from the M1 model (R_core, res); R_rock stays fixed. Returns a dict with the converged profiles,
    or None if no physical solution is found."""

    r, layer = build_layer_grid(R_rock, R_core)
    T = temperature_profile(r, layer, res["g"], res["p"], R_rock, R_core, T_c, Ra_ice)

    x = [materials["mantle"]["rho0"] / 1e3, R_core / 1e3]  # Starting guess

    for i in range(max_iter):
        solution, info, ier, msg = fsolve(m2_residuals, x, args=(R_rock, r, res["p"], T), full_output=True)  # Fitting
        rho0_mantle, R_core_new = solution * 1e3  # Unscaling here

        if ier != 1 or not (0 < R_core_new < R_rock):
            print("No physical solution.")
            return None

        r_new, layer_new = build_layer_grid(R_rock, R_core_new)
        rho = density_profile(r_new, layer_new, r, res["p"], T, rho0_mantle)
        res = compute_profile(r_new, rho)
        T = temperature_profile(r_new, layer_new, res["g"], res["p"], R_rock, R_core_new, T_c, Ra_ice)
        r, layer = r_new, layer_new

        change = abs(R_core_new - x[1] * 1e3)
        print(i, rho0_mantle, R_core_new/1e3, change)

        x = solution

        if change < tol:
            return dict(res, T=T, layer=layer, R_rock=R_rock, R_core=R_core_new, rho0_mantle=rho0_mantle, n_iter=i + 1)

    print("No convergence in", max_iter, "runs.")
    return None


def check_iterate_m2(model):
    """Check a converged M2 model: misfits with its own final p and T, and mass against the observation."""
    if model is None:
        print("  no model to check")
        return
    x = [model["rho0_mantle"] / 1e3, model["R_core"] / 1e3]
    print("  final misfits:", m2_residuals(x, model["R_rock"], model["r"], model["p"], model["T"]),
          "(should be ~1e-6 or smaller)")
    print(f"  {model['n_iter']} iterations, rho0_mantle = {model['rho0_mantle']:.1f}, R_core = {model['R_core'] / 1e3:.1f} km")





def plot_m2_profiles(models, R_rock, m1=None, save_path=None):
    """Plot density, gravity, pressure and temperature against radius for the converged M2 models.

    Parameters
    ----------
    models : dict
        Keyed by scenario name ('min', 'mean', 'max'); each entry is the output of iterate_m2.
        Scenarios without a solution (None) are skipped.
    R_rock : float
        Top of the rock [m], fixed in M2 (same for all scenarios).
    m1 : dict, optional
        Output of compute_profile for the M1 mean model, plotted dashed for comparison (rho, g, p only).
    save_path : str or Path, optional
        If given, the figure is saved there.
    """
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    ax_rho, ax_g, ax_p, ax_T = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    for name, m in models.items():
        if m is None:
            continue
        r_km = m["r"] / 1e3
        label = rf"{name} ($R_\mathrm{{core}}$ = {m['R_core'] / 1e3:.0f} km)"
        ax_rho.plot(r_km, m["rho"], label=label)
        ax_g.plot(r_km, m["g"], label=label)
        ax_p.plot(r_km, m["p"] / 1e9, label=label)
        ax_T.plot(r_km, m["T"], label=label)

    if m1 is not None:
        r_km = m1["r"] / 1e3
        ax_rho.plot(r_km, m1["rho"], color="k", linestyle="--", linewidth=1, label="M1 mean")
        ax_g.plot(r_km, m1["g"], color="k", linestyle="--", linewidth=1, label="M1 mean")
        ax_p.plot(r_km, m1["p"] / 1e9, color="k", linestyle="--", linewidth=1, label="M1 mean")

    ax_rho.set_ylabel(r"$\rho$ [kg m$^{-3}$]")
    ax_g.set_ylabel(r"$g$ [m s$^{-2}$]")
    ax_p.set_ylabel(r"$p$ [GPa]")
    ax_T.set_ylabel(r"$T$ [K]")

    # Layer names above each panel, in the middle of each layer (core radius of the first converged model);
    # only layers wider than 5 % of the panel are named, otherwise the labels overlap
    R_core = [m for m in models.values() if m is not None][0]["R_core"]
    edges = [0, R_core, R_rock, R - D_Ih - D_ocean, R - D_Ih, R]
    names = ["core", "mantle", "ice VI", "ocean", "ice Ih"]
    mids = [(edges[i] + edges[i + 1]) / 2 / 1e3 for i in range(len(names))]
    widths = [(edges[i + 1] - edges[i]) / 1e3 for i in range(len(names))]

    for ax in axes.flatten():
        # Interfaces shared by all scenarios: top of rock, ocean floor, base of the ice shell
        # (the core radius differs per scenario and shows as the density jump)
        for r_int in [R_rock, R - D_Ih - D_ocean, R - D_Ih]:
            ax.axvline(r_int / 1e3, color="0.6", linewidth=1)
        ax.set_xlim(0, R / 1e3)
        ax.set_xlabel(r"$r$ [km]")

        top = ax.secondary_xaxis("top")
        shown = [i for i in range(len(names)) if widths[i] > 0.05 * R / 1e3]
        top.set_xticks([mids[i] for i in shown])
        top.set_xticklabels([names[i] for i in shown], fontsize=8)
        top.tick_params(length=0)

    ax_rho.legend()

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    check_eos_density()

    # M1 mean model as the starting point
    rho_nom = {lay: values["nom"] for lay, values in rho_table.items()}
    R_rock, R_core, res = run_m1_model(3325, rho_nom)
    r, layer = build_layer_grid(R_rock, R_core)

    # Ra of the ice shell (same inputs as step 2), needed by temperature_profile
    ice = materials["ice_Ih"]
    g_ice = res["g"][layer == "ice_Ih"].mean()
    Ra_ice = rayleigh_number(ice["rho0"], ice["alpha"], g_ice, 265.0 - T_surface,
                             D_Ih, k_ice_Ih(187.5), ice["Cp"], ice["eta_ref"])
    print(f"Ra_ice = {Ra_ice:.2e} (should be 5.24e7, as in step 2)")

    T = temperature_profile(r, layer, res["g"], res["p"], R_rock, R_core, T_centre["mean"], Ra_ice)

    # Check 1: same grid -> interpolation returns the arrays unchanged
    p_same = np.interp(r, r, res["p"])
    T_same = np.interp(r, r, T)
    print("same grid, max change in p:", np.max(np.abs(p_same - res["p"])), "Pa (should be 0)")
    print("same grid, max change in T:", np.max(np.abs(T_same - T)), "K (should be 0)")

    # Check 2: shifted grid (core 5 km bigger) -> end points unchanged, values in between stay smooth
    r_new, layer_new = build_layer_grid(R_rock, R_core + 5e3)
    p_new = np.interp(r_new, r, res["p"])
    T_new = np.interp(r_new, r, T)
    print(f"centre: p = {p_new[0] / 1e9:.3f} GPa (should be {res['p'][0] / 1e9:.3f}), T = {T_new[0]:.1f} K (should be {T[0]:.1f})")
    print(f"surface: p = {p_new[-1]:.1f} Pa (should be 0), T = {T_new[-1]:.1f} K (should be {T_surface})")
    p_back = np.interp(r, r_new, p_new)
    print(f"back to the old grid, max change in p: {np.max(np.abs(p_back - res['p'])) / 1e6:.3f} MPa (should be small, well under 1 MPa)")

    # Check 3: density per layer on the M1 mean grid
    rho = density_profile(r, layer, r, res["p"], T, 3385.0)
    for lay in ["core", "mantle", "hp_ice", "ocean", "ice_Ih"]:
        print(f"{lay:7s} rho = {rho[layer == lay].min():.0f} - {rho[layer == lay].max():.0f} kg/m^3")
    print("unfilled points:", np.sum(rho == 0), "(should be 0)")

    # Check 4: m2_residuals
    check_m2_residuals(R_rock, R_core, r, res, T, rho_nom)

    models = {}
    for scenario, T_c in T_centre.items():
        print(scenario)
        models[scenario] = iterate_m2(T_c, R_rock, R_core, res, Ra_ice)
        check_iterate_m2(models[scenario])

    FIG_DIR = Path(__file__).parent / "figures"
    plot_m2_profiles(models, R_rock, m1=res, save_path=FIG_DIR / "m2_profiles.pdf")
