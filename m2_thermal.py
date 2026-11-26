from m1_layered import R, D_Ih, D_ocean, rho_table, run_m1_model, build_layer_grid
from m2_parameters import materials, T_surface, T_centre, k_ice_Ih
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path



def rayleigh_number(rho, alpha, g, delta_T, D, k, Cp, eta):
    """Rayleigh number of a spherical shell (C3 slide 37)"""

    kappa = k/(rho*Cp)
    Ra = (rho * alpha * g * delta_T * D**3) / (kappa*eta)

    return Ra


def layer_thicknesses(R_rock, R_core):
    """Thickness of each solid layer [m] from the interface radii."""

    # Thicknesses
    R_ocean_floor = R - D_Ih - D_ocean  # top of the high-pressure ice [m]

    D = {
        "core": R_core,  # centre to core-mantle boundary
        "mantle": R_rock - R_core,  # core-mantle boundary to top of rock
        "hp_ice": R_ocean_floor - R_rock,  # top of rock to ocean floor
        "ice_Ih": D_Ih,  # fixed in M1 (Vance 2018 with T_b = 265 K)
    }
    # No ocean in D because it doesn't get Ra. Due to the interface convention, grid points start one step above the
    # interface, which is why we don't use the grid for getting D.

    return D


def layer_gravities(res, layer):
    """Mean gravity of each solid layer [m/s^2]."""

    g_values = {
    "ice_Ih": res["g"][layer == "ice_Ih"].mean(),
    "hp_ice": res["g"][layer == "hp_ice"].mean(),
    "mantle": res["g"][layer == "mantle"].mean(),
    "core": res["g"][layer == "core"].mean(),
    }

    return g_values


def layer_rayleigh_numbers(g_values, D, delta_T_values, k_values):
    """Rayleigh number of each solid layer, printed and returned as a dict."""

    Ra = {}
    for lay in ["ice_Ih", "hp_ice", "mantle", "core"]:
        m = materials[lay]
        Ra[lay] = rayleigh_number(m["rho0"], m["alpha"], g_values[lay], delta_T_values[lay],
                                  D[lay], k_values[lay], m["Cp"], m["eta_ref"])
        print(f"{lay:7s} Ra = {Ra[lay]:.2e}")

    return Ra


def mantle_rayleigh_scenarios(g_values, D, k_values):
    """Rayleigh number of the mantle for the three centre temperatures (printed)."""

    m = materials["mantle"]
    for scenario, T_c in T_centre.items():
        dT_mantle = T_c - 325.0   # core-mantle boundary (~T_c) minus top of rock [K]
        Ra_mantle = rayleigh_number(m["rho0"], m["alpha"], g_values["mantle"], dT_mantle,
                                    D["mantle"], k_values["mantle"], m["Cp"], m["eta_ref"])
        print(f"mantle ({scenario}): dT = {dT_mantle:.0f} K, Ra = {Ra_mantle:.2e}")


def plot_rayleigh_viscosity(g_values, D, delta_T_values, k_values, save_path=None):
    """Plot Ra against viscosity for ice Ih and the mantle (mean scenario)."""

    # Viscosity sweep: Ra as a function of eta (mean scenario)
    eta_ice = np.logspace(13, 16, 50)      # 1e13 to 1e16 Pa s
    eta_mantle = np.logspace(19, 21, 50)   # 1e19 to 1e21 Pa s

    ice = materials["ice_Ih"]
    m = materials["mantle"]
    Ra_ice = rayleigh_number(ice["rho0"], ice["alpha"], g_values["ice_Ih"], delta_T_values["ice_Ih"],
                             D["ice_Ih"], k_values["ice_Ih"], ice["Cp"], eta_ice)
    Ra_mantle = rayleigh_number(m["rho0"], m["alpha"], g_values["mantle"], delta_T_values["mantle"],
                                D["mantle"], k_values["mantle"], m["Cp"], eta_mantle)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

    axes[0].loglog(eta_ice, Ra_ice)
    axes[0].axhline(1e3, color="k", linestyle="--", label="Ra$_c$ = 10$^3$ (course)")
    axes[0].axhline(1e5, color="k", linestyle=":", label="Ra$_c$ = 10$^5$ (Nimmo, ice)")
    axes[0].axvline(ice["eta_ref"], color="0.6", linewidth=1, label=r"nominal $\eta_\mathrm{ref}$")
    axes[0].set_title("Ice Ih")
    axes[0].set_ylabel("Ra")

    axes[1].loglog(eta_mantle, Ra_mantle)
    axes[1].axhline(1e3, color="k", linestyle="--", label="Ra$_c$ = 10$^3$ (course)")
    axes[1].axhline(1e8, color="k", linestyle=":", label="Ra$_c$ = 10$^8$ (Nimmo, rock)")
    axes[1].axvline(m["eta_ref"], color="0.6", linewidth=1, label=r"nominal $\eta_\mathrm{ref}$")
    axes[1].set_title("Mantle (mean scenario)")

    for ax in axes:
        ax.set_xlabel(r"$\eta$ [Pa s]")
        ax.legend(loc="lower right", bbox_to_anchor=(1, 0.1))

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def adiabat(r, g, T_start, alpha, Cp):
    """Adiabatic temperature profile dT/dr = -alpha g T / Cp, starting at r[0] with T_start."""
    T = [T_start]
    for i in range(1, np.size(r)):
        x = - alpha * g[i] * T[i-1] / Cp
        T.append(T[-1] + x * (r[i] - r[i-1]))

    return np.array(T)

def check_adiabat():
    """Compare adiabat() with the exact solution for constant g, T = T0 exp(-alpha g (r - r0) / Cp)."""
    alpha, g0, Cp = 2.3e-4, 1.4, 3630.0      # ocean-like values
    r_top, r_bottom = 2561.2e3, 2200.2e3     # top and bottom of the ocean [m]

    for delta_r in [1e3, 0.5e3]:
        # Inward: from the top of the ocean down (r decreasing)
        r = np.arange(r_top, r_bottom - 1, -delta_r)
        g = np.full(len(r), g0)
        T_num = adiabat(r, g, 265.0, alpha, Cp)
        T_exact = 265.0 * np.exp(-alpha * g0 * (r - r[0]) / Cp)
        print(f"inward,  dr = {delta_r:.0f} m: T_bottom = {T_num[-1]:.4f} K (exact {T_exact[-1]:.4f}), "
              f"max error = {np.max(np.abs(T_num - T_exact)):.2e} K")

        # Outward: same profile, from the bottom up (r increasing)
        r_out = r[::-1]
        T_num_out = adiabat(r_out, g, T_exact[-1], alpha, Cp)
        print(f"outward, dr = {delta_r:.0f} m: T_top = {T_num_out[-1]:.4f} K (should be close to 265)")


def melting_temperature_ice_VI(p):
    """Melting temperature of ice VI [K] at pressure p [Pa] (inverse of IAPWS R14-08 Eq. 4)."""
    # Both values from IAPWS R14-08(2011)
    T_star = 273.31  # K
    p_star = 632.4e6  # Pa

    pi_fake = p/p_star

    theta = (1 - (1-pi_fake)/1.07476)**(1/4.6)
    T = T_star*theta

    return T


def temperature_profile(r, layer, g, p, R_rock, R_core, T_c, Ra_ice):
    """Temperature [K] at every grid point for one centre temperature T_c [K]."""
    T = np.zeros(len(r))

    # Core
    T_core = adiabat(r[layer == "core"], g[layer == "core"], T_c, materials["core"]["alpha"], materials["core"]["Cp"])
    T[layer == "core"] = T_core
    T_cmb = T_core[-1]

    # Ice VI
    T[layer == "hp_ice"] = melting_temperature_ice_VI(p[layer == "hp_ice"])
    T_rocktop = melting_temperature_ice_VI(np.interp(R_rock, r, p))  # using interp because the grid point exactly at R_rock carries "mantle" label

    # Mantle: straight line (because conductive) from T_cmb at R_core to T_rocktop at R_rock
    T[layer == "mantle"] = np.interp(r[layer == "mantle"], [R_core, R_rock], [T_cmb, T_rocktop])

    # Ocean with 265K at its top. The ocean points are ordered upward, so we reverse them, run adiabat, and reverse the result.
    r_o = r[layer == "ocean"][::-1]
    g_o = g[layer == "ocean"][::-1]
    T_o = adiabat(r_o, g_o, 265.0, materials["ocean"]["alpha"], materials["ocean"]["Cp"])
    T[layer == "ocean"] = T_o[::-1]

    # Ice Ih
    delta = D_Ih * (2 * 657.5 / Ra_ice) ** (1 / 3)  # boundary-layer thickness, Turcotte & Schubert (2014) Eq. 6.329,
    # Ra_cr = 657.5 (Eq. 6.323): the boundary layer grows until its own Rayleigh number reaches Ra_cr
    T_i = (T_surface + 265.0) / 2  # Interior temp sits exactly in the middle between top and bottom temps (Turcotte & Schubert 2014 Eq. 6.328; C3 slide 55)
    depth = R - r[layer == "ice_Ih"]
    T[layer == "ice_Ih"] = np.interp(depth, [0, delta, D_Ih - delta, D_Ih], [T_surface, T_i, T_i, 265.0])

    return T


def check_temperature_profile(T, r, layer, R_rock, R_core, T_c, Ra_ice):
    """Print checks of one temperature profile: end points, interface values, no unfilled points."""
    print(f"  surface T(R) = {T[-1]:.2f} K (should be {T_surface})")
    print(f"  centre  T(0) = {T[0]:.2f} K (should be {T_c})")
    print(f"  no unfilled points: min T = {T.min():.2f} K (should be {T_surface}, not 0)")

    T_cmb = T[layer == "core"][-1]
    print(f"  core adiabat: T_cmb = {T_cmb:.1f} K, offset T_c - T_cmb = {T_c - T_cmb:.1f} K")

    T_mantle = T[layer == "mantle"]
    T_hp = T[layer == "hp_ice"]
    print(f"  rock top: mantle top = {T_mantle[-1]:.1f} K, ice VI bottom = {T_hp[0]:.1f} K (should be close)")

    T_ocean = T[layer == "ocean"]
    print(f"  ocean: top = {T_ocean[-1]:.1f} K (should be 265), bottom = {T_ocean[0]:.1f} K, "
          f"ice VI top = {T_hp[-1]:.1f} K (expect a jump of a few K)")

    delta = D_Ih * (2 * 657.5 / Ra_ice) ** (1 / 3)
    T_ice = T[layer == "ice_Ih"]
    print(f"  ice Ih: delta = {delta / 1e3:.2f} km, interior T = {np.median(T_ice):.1f} K (should be 187.5), "
          f"lowest ice point (1 grid step above the base, inside the bottom boundary layer) = {T_ice[0]:.1f} K")


def plot_temperature_profiles(r, profiles, interfaces, save_path=None):
    """Plot temperature against radius for the three scenarios: full profile (left) and outer water layers (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Layer names, placed above the plot in the middle of each layer
    edges = [0] + interfaces + [R]
    names = ["core", "mantle", "ice VI", "ocean", "ice Ih"]
    mids = [(edges[i] + edges[i + 1]) / 2 / 1e3 for i in range(len(names))]
    widths = [(edges[i + 1] - edges[i]) / 1e3 for i in range(len(names))]

    for ax in axes:
        for name, T in profiles.items():
            ax.plot(r / 1e3, T, label=name)
        for r_int in interfaces:
            ax.axvline(r_int / 1e3, color="0.6", linewidth=1)
        ax.set_xlabel(r"$r$ [km]")
        ax.set_ylabel(r"$T$ [K]")

    # Left: full profile, from the centre to the surface
    axes[0].set_xlim(0, R / 1e3)
    axes[0].legend(loc="upper right")

    # Right: zoom on the outer layers (ice VI, ocean, ice Ih), starting 20 km below the top of the rock
    axes[1].set_xlim(interfaces[1] / 1e3 - 20, R / 1e3)
    axes[1].set_ylim(100, 350)

    for ax in axes:
        top = ax.secondary_xaxis("top")
        x_min, x_max = ax.get_xlim()
        # only name the layers that are in view and wider than 5 % of the panel (otherwise labels overlap)
        shown = [i for i in range(len(names)) if x_min < mids[i] < x_max and widths[i] > 0.05 * (x_max - x_min)]
        top.set_xticks([mids[i] for i in shown])
        top.set_xticklabels([names[i] for i in shown], fontsize=8)
        top.tick_params(length=0)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    FIG_DIR = Path(__file__).parent / "figures"

    rho_nom = {layer: values["nom"] for layer, values in rho_table.items()}
    R_rock, R_core, res = run_m1_model(3325, rho_nom)
    r, layer = build_layer_grid(R_rock, R_core)

    D = layer_thicknesses(R_rock, R_core)
    print(D)
    print(layer)

    g_values = layer_gravities(res, layer)


    # The ice VI is assumed to sit at its melting temperature,
    R_ocean_floor = R - D_Ih - D_ocean  # top of the high-pressure ice [m]
    p_seafloor = np.interp(R_ocean_floor, res["r"], res["p"])  # top of ice VI
    p_rocktop = np.interp(R_rock, res["r"], res["p"])  # bottom of ice VI
    print(p_seafloor, p_rocktop)  # Outputs 0.703 GPa and 1.465 GPa

    delta_T_values = {
    "ice_Ih": 265.0 - T_surface,  # melting point at the base (T_b, Vance 2018) and surface temperature
    "hp_ice": melting_temperature_ice_VI(1.465e9) - melting_temperature_ice_VI(0.703e9),  # ice VI melting T at 1.465 and 0.703 GPa (IAPWS R14-08, equ 4, checked they're in valid range).
    "mantle": T_centre["mean"] - 325.0, # This uses mean T_c, not min and max
    "core": 1.0, # small lower bound for a convecting liquid core
    }

    k_values = {
        "ice_Ih": k_ice_Ih(187.5),  # at the mean shell temperature [W m^-1 K^-1]
        "hp_ice": materials["hp_ice"]["k"],
        "mantle": materials["mantle"]["k"],
        "core": materials["core"]["k"],
    }

    Ra = layer_rayleigh_numbers(g_values, D, delta_T_values, k_values)

    mantle_rayleigh_scenarios(g_values, D, k_values)

    plot_rayleigh_viscosity(g_values, D, delta_T_values, k_values,
                            save_path=FIG_DIR / "m2_rayleigh_viscosity.pdf")

    profiles = {}
    for scenario, T_c in T_centre.items():
        T = temperature_profile(r, layer, res["g"], res["p"], R_rock, R_core, T_c, Ra["ice_Ih"])
        print(scenario)
        check_temperature_profile(T, r, layer, R_rock, R_core, T_c, Ra["ice_Ih"])
        profiles[scenario] = T

    interfaces = [R_core, R_rock, R - D_Ih - D_ocean, R - D_Ih]
    plot_temperature_profiles(r, profiles, interfaces, save_path=FIG_DIR / "m2_temperature_profiles.pdf")

