"""Compare the M1, M2 and M3 (PlanetProfile) interior models of Ganymede.

Makes the 2x2 profile figure (rho, g, p, T against r) and prints the bulk values per model
for the comparison table in the report.
"""
from m1_layered import R, D_Ih, D_ocean, M_obs, delta_r, rho_table, run_m1_model, build_layer_grid, mantle_sensitivity
from m2_parameters import materials, T_centre, T_surface
from m2_thermal import rayleigh_number, k_ice_Ih
from m2_model import iterate_m2
from functions import grid, compute_profile
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------------
# M3: PlanetProfile output files (folder M3_PlanetProfile\Ganymede, next to Code\)
# Common inputs: M = 1.48148e23 kg, C/MR^2 = 0.3161 +/- 0.0040, T_b = 265 K, Fe-10 wt% S core
# ---------------------------------------------------------------
PP_DIR = Path(__file__).parent / "m3_planetprofile"
PP_FILES = {
    "run 2": "GanymedeProfile_PureH2O_Tb265K.txt",  # Perple_X mantle EoS
    "3a": "GanymedeProfile_PureH2O_Tb265K_ConstantInnerRho_Fe7203.00_FeS5150.00_xFeS0.00_Sil3250.00kgm3.txt",
    "3b": "GanymedeProfile_PureH2O_Tb265K_ConstantInnerRho_Fe7203.00_FeS5150.00_xFeS0.00_Sil3325.00kgm3.txt",
    "3c": "GanymedeProfile_PureH2O_Tb265K_ConstantInnerRho_Fe7203.00_FeS5150.00_xFeS0.00_Sil3400.00kgm3.txt",
    "4": "GanymedeProfile_PureH2O_Tb265K_ConstantInnerRho_Fe5860.00_FeS5150.00_xFeS0.00_Sil3325.00kgm3.txt",
}

# ---------------------------------------------------------------
# Literature models (bulk values only), radii [km]
# ---------------------------------------------------------------
# Vance et al. (2018), Table 5, T_b = 265 K: D_Ih 70, D_ocean 361 km
V18_interfaces = [437, 1776, 2631.2 - 70 - 361, 2631.2 - 70]  # core, rock top, ocean floor, ice-shell base
# Kronrod & Kuskov (2006): Fe-10% S core, top of the rock-iron core (R_Cor)
KK06_interfaces = [695, 1734]


def load_planetprofile(fname):
    """Load a PlanetProfile profile file and return it as a dict in SI units, ordered from the
    centre outward (like compute_profile). Also returns the header values used in the table.

    Columns used (PlanetProfile 3.1.2): 0 P [MPa], 1 T [K], 2 r [m], 3 phase ID, 4 rho [kg/m^3], 7 g [m/s^2].
    Phase IDs: 1 ice Ih, 0 ocean, 5 ice V, 6 ice VI, 50 silicate, 100 core.
    """
    path = PP_DIR / fname

    # Header: 82 lines, the last one holds the column names; values written as "key = value"
    header = {}
    with open(path) as f:
        lines = f.readlines()[:82]
    for line in lines:
        if "=" in line:
            key, value = line.split("=", 1)
            try:
                header[key.strip()] = float(value)
            except ValueError:
                pass  # text entries (labels, file names) are not needed

    d = np.loadtxt(path, skiprows=82)
    d = d[::-1]  # PlanetProfile goes from the surface down: flip to centre -> surface

    return {
        "r": d[:, 2],
        "p": d[:, 0] * 1e6,  # MPa -> Pa
        "T": d[:, 1],
        "phase": d[:, 3],
        "rho": d[:, 4],
        "g": d[:, 7],
        "zb": header["zb_km"] * 1e3,  # ice Ih shell thickness [m]
        "D_ocean": header["D_km"] * 1e3,  # ocean thickness [m]
        "R_rock": header["RsilMean_m"],  # top of the silicates [m]
        "R_core": header["RcoreMean_m"],  # core radius [m]
        "rho_mantle": header["rhoSil_kgm3"],  # mean silicate density [kg/m^3]
        "CMR2": header["CMR2mean"],  # C/MR^2 of the chosen profile
    }


def recompute_g_p(pp):
    """Recompute g and p with our own integrator from PlanetProfile's density profile.

    Needed for the constant-density runs (3a-4): PlanetProfile's g and p are wrong in that mode.
    rho is interpolated onto our uniform 1 km grid (same grid as M1).
    """
    r = grid(R, delta_r)
    rho = np.interp(r, pp["r"], pp["rho"])  # below PlanetProfile's last core point: holds the core density

    return compute_profile(r, rho)


def check_m3_profile(name, pp, res):
    """Check one M3 model: our integrator on PlanetProfile's density should give the observed mass
    and PlanetProfile's C/MR^2. Also shows how far PlanetProfile's own g is from ours."""
    g_pp = np.interp(res["r"], pp["r"], pp["g"])
    print(f"{name:6s} M/M_obs = {res['M_total'] / M_obs:.4f} (should be within ~0.2 % of 1: 1 km Euler grid), "
          f"C/MR^2 = {res['MoI_factor']:.4f} (PlanetProfile: {pp['CMR2']:.4f}), "
          f"max |g_PP - g_ours| = {np.max(np.abs(g_pp - res['g'])):.3f} m/s^2 "
          f"(run 2: below ~0.1; constant-density runs: large, PlanetProfile's g is wrong there)")


def get_m2_mean():
    """M2 mean model (T_c = 1620 K). Runs iterate_m2 the first time (about a minute) and saves it
    to m2_mean.npz; later runs load that file. Delete m2_mean.npz if you change M2."""
    path = Path(__file__).parent / "m2_mean.npz"
    if path.exists():
        return dict(np.load(path))

    # Same start as in m2_model.py: M1 mean model and the ice-shell Rayleigh number
    rho_nom = {lay: values["nom"] for lay, values in rho_table.items()}
    R_rock, R_core, res = run_m1_model(3325, rho_nom)
    r, layer = build_layer_grid(R_rock, R_core)
    ice = materials["ice_Ih"]
    g_ice = res["g"][layer == "ice_Ih"].mean()
    Ra_ice = rayleigh_number(ice["rho0"], ice["alpha"], g_ice, 265.0 - T_surface,
                             D_Ih, k_ice_Ih(187.5), ice["Cp"], ice["eta_ref"])

    model = iterate_m2(T_centre["mean"], R_rock, R_core, res, Ra_ice)
    np.savez(path, **model)

    return model


def plot_comparison(m1, m2, m3_eos, m3_const, R_rock_m1, R_core_m1, save_path=None):
    """Plot rho, g, p and T against radius for M1 mean, M2 mean and the two M3 models.

    Parameters
    ----------
    m1 : dict
        Output of compute_profile for the M1 mean model (no temperature).
    m2 : dict
        Output of iterate_m2 for the M2 mean model.
    m3_eos : dict
        PlanetProfile run 2 (load_planetprofile): rho, g, p, T straight from the file.
    m3_const : dict
        Output of recompute_g_p for PlanetProfile run 3b (constant density, no temperature).
    R_rock_m1, R_core_m1 : float
        M1 mean interfaces [m], used for the grey lines and the layer names on top.
    save_path : str or Path, optional
        If given, the figure is saved there.
    """
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    ax_rho, ax_g, ax_p, ax_T = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # M2 mean
    r_km = m2["r"] / 1e3
    label = "M2 mean"
    ax_rho.plot(r_km, m2["rho"], label=label)
    ax_g.plot(r_km, m2["g"], label=label)
    ax_p.plot(r_km, m2["p"] / 1e9, label=label)
    ax_T.plot(r_km, m2["T"], label=label)

    # M3 run 2: PlanetProfile with its own mantle EoS
    r_km = m3_eos["r"] / 1e3
    label = "M3 PlanetProfile, EoS (run 2)"
    ax_rho.plot(r_km, m3_eos["rho"], label=label)
    ax_g.plot(r_km, m3_eos["g"], label=label)
    ax_p.plot(r_km, m3_eos["p"] / 1e9, label=label)
    ax_T.plot(r_km, m3_eos["T"], label=label)

    # M3 run 3b: PlanetProfile, constant densities (g and p recomputed, no temperature)
    r_km = m3_const["r"] / 1e3
    label = r"M3 PlanetProfile, $\rho_\mathrm{mantle}$ = 3325 (run 3b)"
    ax_rho.plot(r_km, m3_const["rho"], label=label)
    ax_g.plot(r_km, m3_const["g"], label=label)
    ax_p.plot(r_km, m3_const["p"] / 1e9, label=label)

    # M1 mean: comparison model, black dashed (no temperature)
    r_km = m1["r"] / 1e3
    ax_rho.plot(r_km, m1["rho"], color="k", linestyle="--", linewidth=1, label="M1 mean")
    ax_g.plot(r_km, m1["g"], color="k", linestyle="--", linewidth=1, label="M1 mean")
    ax_p.plot(r_km, m1["p"] / 1e9, color="k", linestyle="--", linewidth=1, label="M1 mean")

    ax_rho.set_ylabel(r"$\rho$ [kg m$^{-3}$]")
    ax_g.set_ylabel(r"$g$ [m s$^{-2}$]")
    ax_p.set_ylabel(r"$p$ [GPa]")
    ax_T.set_ylabel(r"$T$ [K]")

    # Layer names above each panel, in the middle of each M1 mean layer;
    # only layers wider than 5 % of the panel are named, otherwise the labels overlap
    edges = [0, R_core_m1, R_rock_m1, R - D_Ih - D_ocean, R - D_Ih, R]
    names = ["core", "mantle", "ice VI", "ocean", "ice Ih"]
    mids = [(edges[i] + edges[i + 1]) / 2 / 1e3 for i in range(len(names))]
    widths = [(edges[i + 1] - edges[i]) / 1e3 for i in range(len(names))]

    for ax in axes.flatten():
        # M1/M2 interfaces shared by M1 and M2: top of rock, ocean floor, base of the ice shell
        for r_int in [R_rock_m1, R - D_Ih - D_ocean, R - D_Ih]:
            ax.axvline(r_int / 1e3, color="0.6", linewidth=1)
        ax.set_xlim(0, R / 1e3)
        ax.set_xlabel(r"$r$ [km]")

        top = ax.secondary_xaxis("top")
        shown = [i for i in range(len(names)) if widths[i] > 0.05 * R / 1e3]
        top.set_xticks([mids[i] for i in shown])
        top.set_xticklabels([names[i] for i in shown], fontsize=8)
        top.tick_params(length=0)

    ax_rho.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def load_tradeoff(fname):
    """Load PlanetProfile's trade-off file (_mantleCore.txt): every R_rock / R_core pair that it
    accepted within C/MR^2 +/- 1 sigma, in m. One header line; columns R_sil, R_core, rho_sil."""
    a = np.loadtxt(PP_DIR / fname.replace(".txt", "_mantleCore.txt"), skiprows=1)

    return {"R_rock": a[:, 0], "R_core": a[:, 1], "rho_mantle": a[:, 2]}


def plot_core_tradeoff(sens, m3, m3_trade, m2, rho_m2, save_path=None):
    """Plot R_core and R_rock against mantle density for M1, M2, M3 and the literature.

    M1: fitted radii for each mantle density (curve). M3: PlanetProfile's best fit, with error bars
    spanning all profiles it accepted within C/MR^2 +/- 1 sigma (from load_tradeoff).

    Parameters
    ----------
    sens : dict
        Output of mantle_sensitivity (M1).
    m3 : dict
        PlanetProfile runs (load_planetprofile), keys as in PP_FILES.
    m3_trade : dict
        Trade-off of each run (load_tradeoff), same keys.
    m2 : dict
        Output of iterate_m2 for the M2 mean model.
    rho_m2 : float
        Mean in-situ mantle density of M2 mean [kg/m^3] (x position of the M2 point).
    save_path : str or Path, optional
        If given, the figure is saved there.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax_core, ax_rock = axes[0], axes[1]

    # M1: fitted radii against mantle density (no solution above ~3403 kg/m^3)
    ax_core.plot(sens["rho_mantle"], sens["R_core"] / 1e3, color="k", linestyle="--", linewidth=1, label="M1")
    ax_rock.plot(sens["rho_mantle"], sens["R_rock"] / 1e3, color="k", linestyle="--", linewidth=1, label="M1")

    # M3: input mantle density on x (the EoS run at its mean density); run 4 shifted by +8 kg/m^3
    # so its error bar does not hide behind run 3b (both have 3325)
    x_m3 = {"run 2": m3["run 2"]["rho_mantle"], "3a": 3250, "3b": 3325, "3c": 3400, "4": 3325 + 8}
    styles = {
        "run 2": ("D", "C1", "M3 run 2 (EoS, mean density)"),
        "3a": ("o", "C2", r"M3 runs 3a-c ($\rho_\mathrm{core}$ = 7203)"),
        "3b": ("o", "C2", None),  # same legend entry as 3a
        "3c": ("o", "C2", None),
        "4": ("s", "C3", r"M3 run 4 ($\rho_\mathrm{core}$ = 5860, shifted +8)"),
    }
    for name in x_m3:
        marker, color, label = styles[name]
        pp = m3[name]
        trade = m3_trade[name]
        for ax, key in [(ax_core, "R_core"), (ax_rock, "R_rock")]:
            best = pp[key] / 1e3
            low = max(best - trade[key].min() / 1e3, 0)   # error bar down to the smallest accepted value
            high = max(trade[key].max() / 1e3 - best, 0)  # and up to the largest (max(..., 0): rounding at the edge)
            ax.errorbar(x_m3[name], best, yerr=[[low], [high]], fmt=marker, color=color,
                        capsize=3, markersize=5, label=label)

    # M2 mean: R_rock fixed at the M1 mean value, so no range
    ax_core.plot(rho_m2, float(m2["R_core"]) / 1e3, "^", color="C0", markersize=7, label="M2 mean (in-situ density)")
    ax_rock.plot(rho_m2, float(m2["R_rock"]) / 1e3, "^", color="C0", markersize=7, label="M2 mean (in-situ density)")

    # Literature (fitted to the older C/MR^2 = 0.3115 / 0.3105, so not directly comparable)
    ax_core.plot(3530, 437, "v", color="0.4", markerfacecolor="none", markersize=7, label="Vance+2018, 265 K (C/MR$^2$ 0.3115)")
    ax_core.plot(3550, 695, "s", color="0.4", markerfacecolor="none", markersize=6, label="Kronrod & Kuskov 2006 (0.3105)")
    ax_rock.plot(3530, 1776, "v", color="0.4", markerfacecolor="none", markersize=7)
    ax_rock.plot(3550, 1734, "s", color="0.4", markerfacecolor="none", markersize=6)

    ax_core.set_ylabel(r"$R_\mathrm{core}$ [km]")
    ax_rock.set_ylabel(r"$R_\mathrm{rock}$ [km]")
    for ax in axes:
        ax.axvline(3403, color="0.6", linewidth=1)  # highest mantle density with an M1 solution
        ax.set_xlim(3200, 3580)
        ax.set_xlabel(r"$\rho_\mathrm{mantle}$ [kg m$^{-3}$]")
    ax_core.set_ylim(0, 1000)  # room above the data for the legend
    ax_core.legend(fontsize=7, ncol=2, loc="upper left")

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_layer_structure(structure, save_path=None):
    """Plot the layer structure of each model as one horizontal bar (centre on the left, surface on the right).

    Parameters
    ----------
    structure : dict
        Keyed by model label; each entry is [R_core, R_rock, R_ocean_floor, R_ice_base] in m.
        Use np.nan for R_ocean_floor and R_ice_base when the hydrosphere is not split (drawn as one layer).
    save_path : str or Path, optional
        If given, the figure is saved there.
    """
    colors = {"core": "#8c510a", "mantle": "#dfc27d", "ice VI": "#c7eae5", "ocean": "#35978f",
              "ice Ih": "white", "H$_2$O (not split)": "#b2dfdb"}

    fig, ax = plt.subplots(figsize=(10, 4.5))
    labelled = []  # layers already in the legend

    for i, (label, edges) in enumerate(structure.items()):
        R_core, R_rock, R_floor, R_ice = edges
        if np.isnan(R_floor):
            segments = [("core", 0, R_core), ("mantle", R_core, R_rock), ("H$_2$O (not split)", R_rock, R)]
        else:
            segments = [("core", 0, R_core), ("mantle", R_core, R_rock), ("ice VI", R_rock, R_floor),
                        ("ocean", R_floor, R_ice), ("ice Ih", R_ice, R)]

        for name, r_bottom, r_top in segments:
            legend_label = None
            if name not in labelled:
                legend_label = name
                labelled.append(name)
            ax.barh(i, (r_top - r_bottom) / 1e3, left=r_bottom / 1e3, color=colors[name],
                    edgecolor="k", linewidth=0.5, label=legend_label)

        # Core and rock-top radii written in the mantle, next to each interface
        ax.text(R_core / 1e3 + 15, i, f"{R_core / 1e3:.0f}", va="center", fontsize=7)
        ax.text(R_rock / 1e3 - 15, i, f"{R_rock / 1e3:.0f}", va="center", ha="right", fontsize=7)

    ax.set_yticks(range(len(structure)))
    ax.set_yticklabels(list(structure.keys()), fontsize=8)
    ax.invert_yaxis()  # first model on top
    ax.set_xlim(0, R / 1e3)
    ax.set_xlabel(r"$r$ [km]")
    ax.legend(fontsize=8, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.15))

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    FIG_DIR = Path(__file__).parent / "figures"
    FIG_DIR.mkdir(exist_ok=True)

    # M1 mean (mantle 3325 kg/m^3)
    rho_nom = {lay: values["nom"] for lay, values in rho_table.items()}
    R_rock_m1, R_core_m1, m1 = run_m1_model(3325, rho_nom)

    # M2 mean
    m2 = get_m2_mean()

    # M3: load all PlanetProfile runs; recompute g and p with our integrator for every run
    # (for run 2 this is only a check; its own g, p and T are used in the figure)
    m3 = {}
    m3_res = {}
    for name, fname in PP_FILES.items():
        m3[name] = load_planetprofile(fname)
        m3_res[name] = recompute_g_p(m3[name])
        check_m3_profile(name, m3[name], m3_res[name])

    plot_comparison(m1, m2, m3["run 2"], m3_res["3b"], R_rock_m1, R_core_m1,
                    save_path=FIG_DIR / "comparison_profiles.pdf")

    # Bulk values for the comparison table (thicknesses and radii in km, p_c in GPa)
    print()
    print(f"{'model':10s} {'R_rock':>7s} {'R_core':>7s} {'rho_m':>6s} {'D_Ih':>6s} {'D_oc':>6s} "
          f"{'D_hp':>6s} {'p_c':>6s} {'T_c':>6s} {'C/MR2':>7s}")

    D_hp = R - D_Ih - D_ocean - R_rock_m1
    print(f"{'M1 mean':10s} {R_rock_m1 / 1e3:7.1f} {R_core_m1 / 1e3:7.1f} {3325:6.0f} {D_Ih / 1e3:6.1f} "
          f"{D_ocean / 1e3:6.1f} {D_hp / 1e3:6.1f} {m1['p_centre'] / 1e9:6.2f} {'-':>6s} {m1['MoI_factor']:7.4f}")

    rho_m2 = m2["rho"][m2["layer"] == "mantle"].mean()  # mean in-situ mantle density
    D_hp = R - D_Ih - D_ocean - float(m2["R_rock"])
    print(f"{'M2 mean':10s} {float(m2['R_rock']) / 1e3:7.1f} {float(m2['R_core']) / 1e3:7.1f} {rho_m2:6.0f} "
          f"{D_Ih / 1e3:6.1f} {D_ocean / 1e3:6.1f} {D_hp / 1e3:6.1f} {m2['p'][0] / 1e9:6.2f} "
          f"{m2['T'][0]:6.0f} {float(m2['MoI_factor']):7.4f}")

    for name in PP_FILES:
        pp = m3[name]
        D_hp = R - pp["zb"] - pp["D_ocean"] - pp["R_rock"]
        if name == "run 2":
            p_c, T_c = pp["p"][0], pp["T"][0]  # PlanetProfile's own (correct in EoS mode)
        else:
            p_c, T_c = m3_res[name]["p_centre"], np.nan  # recomputed; PlanetProfile's T_c is NaN here
        print(f"{'M3 ' + name:10s} {pp['R_rock'] / 1e3:7.1f} {pp['R_core'] / 1e3:7.1f} {pp['rho_mantle']:6.0f} "
              f"{pp['zb'] / 1e3:6.1f} {pp['D_ocean'] / 1e3:6.1f} {D_hp / 1e3:6.1f} {p_c / 1e9:6.2f} "
              f"{T_c:6.0f} {pp['CMR2']:7.4f}")

    # ---------------------------------------------------------------
    # Plot 1: R_core and R_rock against mantle density (M1 curve, M3 with accepted ranges, M2, literature)
    # ---------------------------------------------------------------
    sens = mantle_sensitivity(np.arange(3250, 3405, 5), rho_nom)  # M1, up to just below its limit (~3403)
    m3_trade = {}
    for name, fname in PP_FILES.items():
        m3_trade[name] = load_tradeoff(fname)
    plot_core_tradeoff(sens, m3, m3_trade, m2, rho_m2, save_path=FIG_DIR / "comparison_core_tradeoff.pdf")

    # ---------------------------------------------------------------
    # Plot 2: layer structure per model, [R_core, R_rock, R_ocean_floor, R_ice_base] in m
    # ---------------------------------------------------------------
    structure = {
        "M1 mean": [R_core_m1, R_rock_m1, R - D_Ih - D_ocean, R - D_Ih],
        "M2 mean": [float(m2["R_core"]), float(m2["R_rock"]), R - D_Ih - D_ocean, R - D_Ih],
    }
    for name in PP_FILES:
        pp = m3[name]
        structure["M3 " + name] = [pp["R_core"], pp["R_rock"], R - pp["zb"] - pp["D_ocean"], R - pp["zb"]]
    structure["Vance+2018 (265 K)"] = [437e3, 1776e3, R - 70e3 - 361e3, R - 70e3]  # Table 5
    structure["Kronrod & Kuskov 2006"] = [695e3, 1734e3, np.nan, np.nan]  # hydrosphere not split here
    plot_layer_structure(structure, save_path=FIG_DIR / "comparison_structure.pdf")