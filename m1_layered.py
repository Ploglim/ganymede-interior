from functions import (grid, compute_profile)
import numpy as np
import math
from scipy.optimize import fsolve
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------------
# Observations (in report, Ganymede properties table)
# ---------------------------------------------------------------
R = 2631.2e3  # mean radius [m]
M_obs = 1.48148e23  # mass [kg]
MoI_obs = 0.3161  # C/MR^2 [-]
sigma_MoI = 0.0040  # [-]

# ---------------------------------------------------------------
# Layer densities [kg/m^3]: nominal, min, max (in report, M1 densities table)
# ---------------------------------------------------------------
rho_table = {
    "ice_Ih": {"nom": 930, "min": 925, "max": 935},
    "ocean": {"nom": 1125, "min": 1100, "max": 1230},
    "hp_ice": {"nom": 1340, "min": 1320, "max": 1345},
    "mantle": {"nom": 3530, "min": 3250, "max": 3550},
    "core": {"nom": 7203, "min": 5150, "max": 8000},
}

# ---------------------------------------------------------------
# Fixed hydrosphere thicknesses [m]: T_b = 265 K, pure water, Vance et al. (2018), Table 5
# ---------------------------------------------------------------
D_Ih = 70e3  # ice Ih shell [m]
D_ocean = 361e3  # ocean [m]

# ---------------------------------------------------------------
# Solver starting guesses [m]: Vance et al. (2018), Table 5 (btw, fitted to a different C/MR^2)
# ---------------------------------------------------------------
R_rock_guess = 1776e3  # top of silicate mantle [m]
R_core_guess = 437e3  # core radius [m]

# ---------------------------------------------------------------
# Numerics
# ---------------------------------------------------------------
delta_r = 1e3  # radial step [m], from convergence study

def build_layer_grid(R_rock, R_core):
    """Build the interface-aligned radial grid and a layer label for each point.

    Same grid and interface convention as M1: a point on an interface belongs to
    the layer below it; r = 0 belongs to the core.

    Returns
    -------
    r : np.ndarray
        Radial grid from 0 to R [m].
    layer : np.ndarray of str
        Layer name per point: 'core', 'mantle', 'hp_ice', 'ocean', 'ice_Ih'.


    Raises
    ------
    ValueError
        If the layers are not ordered 0 < R_core < R_rock < ocean floor.
    """

    if R_rock < R_core or (R - D_Ih - D_ocean) < R_rock or R_core < 0:
        raise ValueError("The layer must be ordered 0 < R_core < R_rock < ocean floor")

    n_c = math.ceil(R_core / delta_r)
    if n_c == 0:
        n_c = 1
    r_core = np.linspace(0, R_core, n_c + 1)
    layer_core = np.full(len(r_core), "core")

    n_r = math.ceil((R_rock - R_core) / delta_r)
    if n_r == 0:
        n_r = 1
    r_rock = np.linspace(R_core, R_rock, n_r + 1)[1:]
    layer_rock = np.full(len(r_rock), "mantle")

    n_hp = math.ceil(((R - D_Ih - D_ocean) - R_rock) / delta_r)
    if n_hp == 0:
        n_hp = 1
    r_high_pressure_ice = np.linspace(R_rock, R - D_Ih - D_ocean, n_hp + 1)[1:]
    layer_high_pressure_ice = np.full(len(r_high_pressure_ice), "hp_ice")

    n_o = math.ceil(D_ocean / delta_r)
    if n_o == 0:
        n_o = 1
    r_ocean = np.linspace(R - D_Ih - D_ocean, R - D_Ih, n_o + 1)[1:]
    layer_ocean = np.full(len(r_ocean), "ocean")

    n_cr = math.ceil(D_Ih / delta_r)
    if n_cr == 0:
        n_cr = 1
    r_icy_crust = np.linspace(R - D_Ih, R, n_cr + 1)[1:]
    layer_icy_crust = np.full(len(r_icy_crust), "ice_Ih")

    r = np.concatenate([r_core, r_rock, r_high_pressure_ice, r_ocean, r_icy_crust])
    layer = np.concatenate([layer_core, layer_rock, layer_high_pressure_ice, layer_ocean, layer_icy_crust])

    return r, layer


def build_layered_model(R_rock, R_core, densities):
    """Build an interface-aligned radial grid and density array for the 5-layer M1 model.

    A point on an interface carries the density of the layer below it, consistent with the
    outer-edge evaluation in upward_integration; the point r = 0 carries the core density.

    Parameters
    ----------
    R_rock : float
        Radius of the top of the silicate mantle [m].
    R_core : float
        Core radius [m].
    densities : dict
        Density per layer [kg/m^3], keys 'core', 'mantle', 'hp_ice', 'ocean', 'ice_Ih'.

    Returns
    -------
    r : np.ndarray
        Radial grid from 0 to R [m].
    rho : np.ndarray
        Density at each grid point [kg/m^3].
    """

    r, layer = build_layer_grid(R_rock, R_core)

    rho = np.array([densities[name] for name in layer])

    return r, rho


def checks_build_layered_model():
    rho_nom = {layer: values["nom"] for layer, values in rho_table.items()}
    r, rho = build_layered_model(R_rock_guess, R_core_guess, rho_nom)

    # Grid checks
    assert r[0] == 0
    print(np.isclose(r[-1], R))
    print(np.all(np.diff(r) > 0))
    assert np.diff(r).max() <= 1.01 * delta_r
    print(len(r), 'should be about 2632')

    # Homogeneous with layers: must reproduce the homogeneous sphere
    rho_homo = {layer: 1942 for layer in rho_table}
    r, rho = build_layered_model(R_rock_guess, R_core_guess, rho_homo)
    res = compute_profile(r, rho)
    M_an = 4 / 3 * np.pi * R ** 3 * 1942
    print("Homogeneous: rel. mass error", (res["M_total"] - M_an) / M_an,
          " MoI factor", res["MoI_factor"], "(should be about 0.4)")

    # First look: nominal densities + Vance's radii
    r, rho = build_layered_model(R_rock_guess, R_core_guess, rho_nom)
    res = compute_profile(r, rho)
    print("Nominal: M =", res["M_total"], "vs", M_obs,
          " MoI =", res["MoI_factor"], "vs", MoI_obs)


def m1_residuals(x, densities):
    """Relative misfits of the M1 model to the observed mass and moment of inertia.

    Builds 5-layer model for the trial radii, integrates it with
    compute_profile, and compares total mass and C/MR^2 with the observations.
    Used as the function to drive to zero with scipy.optimize.fsolve.

    Parameters
    ----------
    x : array_like, shape (2,)
        Trial radii [R_rock, R_core] [m].
    densities : dict
        Density per layer [kg/m^3], keys 'core', 'mantle', 'hp_ice', 'ocean', 'ice_Ih'.

    Returns
    -------
    list of float
        [(M - M_obs) / M_obs, (MoI - MoI_obs) / MoI_obs], both dimensionless.
    """

    R_rock, R_core = x

    r, rho = build_layered_model(R_rock, R_core, densities)

    results = compute_profile(r, rho)
    M, MoI = results["M_total"], results["MoI_factor"]

    return (M - M_obs) / M_obs, (MoI - MoI_obs) / MoI_obs


def solve_m1(densities, guess=(R_rock_guess, R_core_guess)):
    """Solve for the radii [R_rock, R_core] that fit the observed mass and C/MR^2.

    Parameters
    ----------
    densities : dict
        Density per layer [kg/m^3], keys 'core', 'mantle', 'hp_ice', 'ocean', 'ice_Ih'.
    guess : tuple of float
        Starting radii (R_rock, R_core) [m] for fsolve.

    Returns
    -------
    R_rock, R_core : float
        Fitted radii [m]; NaN if no physical solution was found.
    physical : bool
        True if fsolve converged and 0 < R_core < R_rock < ocean floor.
    """
    try:
        solution, info, ier, msg = fsolve(m1_residuals, guess, args=(densities,), full_output=True)
    except ValueError:  # If impossible layer geometry
        return np.nan, np.nan, False

    R_rock_fit, R_core_fit = solution
    physical = (ier == 1) and (0 < R_core_fit < R_rock_fit < R - D_Ih - D_ocean)
    if not physical:
        return np.nan, np.nan, False
    return R_rock_fit, R_core_fit, True


def mantle_sensitivity(rho_mantle_values, base_densities):
    """Fit the M1 model for a range of mantle densities (sensitivity study).

    For each mantle density, the other layer densities are kept at base_densities and
    the radii [R_rock, R_core] are solved to fit the observed mass and C/MR^2.

    Parameters
    ----------
    rho_mantle_values : array_like
        Mantle densities to test [kg/m^3].
    base_densities : dict
        Density per layer [kg/m^3] for all other layers, keys 'core', 'mantle',
        'hp_ice', 'ocean', 'ice_Ih' (the 'mantle' value is replaced in each run).

    Returns
    -------
    dict of np.ndarray
        'rho_mantle' : tested mantle densities [kg/m^3]
        'R_rock'     : fitted top of mantle [m], (No physical solution -> NaN)
        'R_core'     : fitted core radius [m], (No physical solution -> NaN)
        'D_hp'       : resulting high-pressure ice thickness [m], (No solution -> NaN)
        'physical'   : True where a physical solution was found
    """

    R_rock = []
    R_core = []
    physical = []

    for rho_mantle in rho_mantle_values:
        densities = dict(base_densities, mantle=rho_mantle)
        R_rock_fit, R_core_fit, physical_fit = solve_m1(densities)

        R_rock.append(R_rock_fit)
        R_core.append(R_core_fit)
        physical.append(physical_fit)

    R_rock = np.array(R_rock)
    R_core = np.array(R_core)
    physical = np.array(physical)

    D_hp = (R - D_Ih - D_ocean) - R_rock

    return {
        "rho_mantle": np.asarray(rho_mantle_values),
        "R_rock": R_rock,
        "R_core": R_core,
        "D_hp": D_hp,
        "physical": physical,
    }


def check_dense_mantle(densities):
    """Show that the nominal (dense) mantle cannot reach the observed C/MR^2, even with
    a negligible core: mass misfit crosses zero while the MoI misfit stays negative."""
    for R_rock_test in [1795e3, 1800e3, 1805e3, 1810e3]:
        print(R_rock_test / 1e3, "km:", m1_residuals([R_rock_test, 1e3], densities))


def plot_mantle_sensitivity(sens, rho_limit, save_path=None):
    """Plot the fitted radii against mantle density for the M1 sensitivity study.

    The high-pressure ice thickness is not plotted: it follows directly from
    R_rock as D_hp = R - D_Ih - D_ocean - R_rock.

    Parameters
    ----------
    sens : dict
        Output of mantle_sensitivity ('rho_mantle', 'R_rock', 'R_core' [m]).
    rho_limit : float
        Highest mantle density with a physical solution [kg/m^3], marked in both panels.
    save_path : str or Path, optional
        If given, the figure is saved there.
    """
    rho_m = sens["rho_mantle"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(rho_m, sens["R_core"] / 1e3, "o-")
    axes[0].set_ylabel(r"$R_\mathrm{core}$ [km]")

    axes[1].plot(rho_m, sens["R_rock"] / 1e3, "o-")
    axes[1].set_ylabel(r"$R_\mathrm{rock}$ [km]")

    for ax in axes:
        ax.axvline(rho_limit, color="k", linestyle="--")
        ax.set_xlim(3220, 3560)
        ax.set_xlabel(r"$\rho_\mathrm{mantle}$ [kg m$^{-3}$]")
        lit_densities = {"Vance+2014 ": 3250, "Vance+2018 ": 3530, "Kronrod & Kuskov 2006 ": 3550}
        for label, value in lit_densities.items():
            ax.axvline(value, color="0.6", linestyle=":", linewidth=1)
            if ax is axes[0]:
                ax.text(value, 0.05, label, rotation=90, va="bottom", ha="right", fontsize=8,
                        transform=ax.get_xaxis_transform())


    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def run_m1_model(rho_mantle, base_densities):
    """Fit M1 for one mantle density and return the fitted radii and full profile.

    Returns
    -------
    R_rock, R_core : float
        Fitted radii [m].
    results : dict
        Output of compute_profile for the fitted model (r, rho, M, g, p, bulk values).
    """
    densities = dict(base_densities, mantle=rho_mantle)

    R_rock_fit, R_core_fit, physical = solve_m1(densities)

    if physical is False:
        raise ValueError("Physical solution was not found.")

    r, rho = build_layered_model(R_rock_fit, R_core_fit, densities)

    results = compute_profile(r, rho)

    return R_rock_fit, R_core_fit, results


def plot_m1_profiles(models, save_path=None):
    """Plot density, gravity and pressure profiles of the M1 min/mean/max models.

    Parameters
    ----------
    models : dict
        Keyed by model name ('min', 'mean', 'max'); each entry holds 'rho_mantle' [kg/m^3]
        and 'results' (output of compute_profile for the fitted model).
    save_path : str or Path, optional
        If given, the figure is saved there.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for name, m in models.items():
        res = m["results"]
        r_km = res["r"] / 1e3
        label = rf"{name} ($\rho_\mathrm{{mantle}}$ = {m['rho_mantle']:.0f} kg m$^{{-3}}$)"

        axes[0].plot(r_km, res["rho"], label=label)
        axes[1].plot(r_km, res["g"], label=label)
        axes[2].plot(r_km, res["p"] / 1e9, label=label)

    axes[0].set_ylabel(r"$\rho$ [kg m$^{-3}$]")
    axes[1].set_ylabel(r"$g$ [m s$^{-2}$]")
    axes[2].set_ylabel(r"$p$ [GPa]")
    for ax in axes:
        ax.set_xlabel(r"$r$ [km]")
    axes[0].legend()

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    rho_nom = {layer: values["nom"] for layer, values in rho_table.items()}
    #
    # # checks_build_layered_model()   # grid + homogeneous tests (pass)
    # # check_dense_mantle(rho_nom)    # dense mantle: MoI ~0.313 < 0.3161 even without core
    #
    # # Nominal densities (mantle 3530): expected to have no physical solution
    # R_rock_fit, R_core_fit, ok = solve_m1(rho_nom)
    # print("Nominal mantle:", ok, R_rock_fit / 1e3, R_core_fit / 1e3)
    #
    # # Light mantle (3250): expected to have a physical solution
    # R_rock_fit, R_core_fit, ok = solve_m1(dict(rho_nom, mantle=3250))
    # print("Light mantle:  ", ok, R_rock_fit / 1e3, R_core_fit / 1e3)
    #
    # # put comment here
    # sens = mantle_sensitivity(np.arange(3400, 3426, 1), rho_nom)
    # for i in range(len(sens["rho_mantle"])):
    #     print(sens["rho_mantle"][i], sens["R_rock"][i] / 1e3, sens["R_core"][i] / 1e3, sens["physical"][i])
    #
    FIG_DIR = Path(__file__).parent / "figures"
    FIG_DIR.mkdir(exist_ok=True)
    # sens = mantle_sensitivity(np.arange(3250, 3551, 25), rho_nom)
    # plot_mantle_sensitivity(sens, rho_limit=3403, save_path=FIG_DIR / "m1_mantle_sensitivity.pdf")

    # Min / mean / max models
    model_densities = {"min": 3250, "mean": 3325, "max": 3400}   # mantle density [kg/m^3]
    models = {}
    for name, rho_mantle in model_densities.items():
        R_rock_fit, R_core_fit, results = run_m1_model(rho_mantle, rho_nom)
        models[name] = {"rho_mantle": rho_mantle, "R_rock": R_rock_fit,
                        "R_core": R_core_fit, "results": results}

    # Summary table
    R_ocean_floor = R - D_Ih - D_ocean
    print(f"{'model':6s} {'rho_m':>6s} {'R_rock':>8s} {'R_core':>8s} {'D_hp':>7s} "
          f"{'p_c':>7s} {'M':>11s} {'MoI':>7s}")
    print(f"{'':6s} {'kg/m3':>6s} {'km':>8s} {'km':>8s} {'km':>7s} {'GPa':>7s} {'kg':>11s} {'-':>7s}")
    for name, m in models.items():
        res = m["results"]
        print(f"{name:6s} {m['rho_mantle']:6.0f} {m['R_rock']/1e3:8.1f} {m['R_core']/1e3:8.1f} "
              f"{(R_ocean_floor - m['R_rock'])/1e3:7.1f} {res['p_centre']/1e9:7.3f} "
              f"{res['M_total']:11.5e} {res['MoI_factor']:7.4f}")

    plot_m1_profiles(models, save_path=FIG_DIR / "m1_profiles.pdf")


