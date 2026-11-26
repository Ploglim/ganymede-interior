"""M2 input parameters: material properties per layer (in a report Table) and centre
temperatures (other table). All values in SI units."""

# ---------------------------------------------------------------
# Constants
# ---------------------------------------------------------------
R_GAS = 8.314462618  # molar gas constant [J mol^-1 K^-1]


# ---------------------------------------------------------------
# Temperature-dependent conductivity
# ---------------------------------------------------------------
def k_ice_Ih(T):
    """Thermal conductivity of ice Ih [W m^-1 K^-1] at temperature T [K]."""
    return 632.0 / T + 0.38 - 0.00197 * T


# ---------------------------------------------------------------
# Table 1: material parameters per layer (nominal values)
#   rho0    reference density at (p_ref, T_ref)            [kg m^-3]
#   p_ref   reference pressure of the equation of state   [Pa]
#   T_ref   reference temperature of the equation of state [K]
#   alpha   thermal expansivity                            [K^-1]
#   K       bulk modulus                                   [Pa]
#   Cp      specific heat capacity                         [J kg^-1 K^-1]
#   k       thermal conductivity [W m^-1 K^-1]; a function of T for ice Ih
#   eta_ref viscosity at the melting temperature           [Pa s]
#   E_a     activation energy                              [J mol^-1]
# None = not applicable (n/a in the report table).
# ---------------------------------------------------------------
materials = {
    "ice_Ih": {
        "rho0": 916.7,
        "p_ref": 0.0,
        "T_ref": 273.0,
        "alpha": 9.3e-5,
        "K": 8.49e9,
        "Cp": 1480.0,
        "k": k_ice_Ih,
        "eta_ref": 5e13,
        "E_a": 60e3,
    },
    "ocean": {
        "rho0": 1120.0,
        "p_ref": 0.41e9,
        "T_ref": 273.0,
        "alpha": 2.3e-4,
        "K": 4.1e9,
        "Cp": 3630.0,
        "k": None,
        "eta_ref": None,
        "E_a": None,
    },
    "hp_ice": {
        "rho0": 1270.0,
        "p_ref": 0.0,
        "T_ref": 300.0,
        "alpha": 1.46e-4,
        "K": 14.05e9,
        "Cp": 2590.0,
        "k": 1.6,
        "eta_ref": 1e14,
        "E_a": None,
    },
    "mantle": {
        "rho0": 3385.0,
        "p_ref": 2e9,
        "T_ref": 1273.0,
        "alpha": 4.8e-5,
        "K": 85e9,
        "Cp": 1149.0,
        "k": 4.0,
        "eta_ref": 1e20,
        "E_a": 430e3,
    },
    "core": {
        "rho0": 5700.0,
        "p_ref": 5e9,
        "T_ref": 1773.0,
        "alpha": 5e-5,
        "K": 125e9,
        "Cp": 800.0,
        "k": 40.0,
        "eta_ref": 1.4e-2,
        "E_a": None,
    },
}

# ---------------------------------------------------------------
# Table 1: ranges (low, high), same units as above.
# rho0: uncertainty of rho0; alpha, Cp: variation within the layer;
# K, k, eta_ref: uncertainty range. None = no range given in the source.
# ---------------------------------------------------------------
ranges = {
    "ice_Ih": {
        "rho0": (916.5, 916.9),
        "alpha": (2.6e-5, 1.6e-4),
        "K": (8.42e9, 8.56e9),
        "Cp": (866.0, 2097.0),
        "k": (2.24, 5.91),
        "eta_ref": (1e13, 1e14),
    },
    "ocean": {
        "rho0": (1115.0, 1125.0),
        "alpha": (0.7e-4, 3.9e-4),
        "K": (3.8e9, 4.5e9),
        "Cp": (3460.0, 3810.0),
    },
    "hp_ice": {
        "rho0": None,
        "alpha": None,
        "K": (14.05e9, 14.6e9),
        "Cp": None,
        "k": (1.55, 1.62),
        "eta_ref": None,
    },
    "mantle": {
        "rho0": (3250.0, 3400.0),
        "alpha": (3.0e-5, 4.8e-5),
        "K": (85e9, 125e9),
        "Cp": None,
        "k": None,
        "eta_ref": None,
    },
    "core": {
        "rho0": (5150.0, 8000.0),
        "alpha": (5e-5, 1.1e-4),
        "K": (53e9, 126e9),
        "Cp": None,
        "k": None,
        "eta_ref": (0.8e-2, 2e-2),
    },
}

# ---------------------------------------------------------------
# Table 2: thermal scenarios [K]
# ---------------------------------------------------------------
T_surface = 110.0

T_centre = {
    "min": 1195.0,
    "mean": 1620.0,
    "max": 1675.0,
}

T_centre_uncertainty = {  # (minus, plus) [K]; None = to be determined
    "min": (65.0, 65.0),
    "mean": (25.0, 25.0),
    "max": (10.0, None),   # plus: TBD (core-adiabat offset from CMB to centre)
}


def conductivity(layer, T):
    """Thermal conductivity [W m^-1 K^-1] of a layer at temperature T [K].

    Returns the constant value from `materials`, or evaluates it when it is a
    function of T (ice Ih). Returns None for layers where k is not applicable.
    """
    k = materials[layer]["k"]
    return k(T) if callable(k) else k


if __name__ == "__main__":
    print("Test")