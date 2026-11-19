import numpy as np

# Constants
G = 6.67430 * 10**(-11)

def grid(R, delta_r):
    """Build a uniform radial grid from 0 to R [m], both end points included; the actual
    spacing is R/(N-1), which can differ slightly from delta_r."""

    r = np.linspace(0, R, round(R/delta_r + 1))

    return r

def upward_integration(r, rho):
    """Integrate enclosed mass M(r) [kg], gravity g(r) [m/s^2] and moment of inertia I(r) [kg m^2]
    outward from M(0) = 0 (explicit first-order Euler, values at the outer edge of each step)."""

    mass = np.zeros(np.shape(r))  # kg
    gravity = np.zeros(np.shape(r))  # m/s^2
    MoI = np.zeros(np.shape(r)) # kg.m^2

    for i in range(1, np.size(r)):
        mass[i] = mass[i-1] + 4 * np.pi * r[i]**2 * rho[i] * (r[i] - r[i-1])
        gravity[i] = G * mass[i] / (r[i]**2)
        MoI[i] = MoI[i-1] + 8*np.pi/3 * rho[i] * r[i]**4 * (r[i] - r[i-1])

    return mass, gravity, MoI

def downward_integration(r, rho, gravity):
    """Integrate hydrostatic pressure p(r) [Pa] inward from p(R) = 0 (explicit first-order Euler,
    rho and g at the upper point of each step)."""

    pressure = np.zeros(np.shape(r))

    for i in range(np.size(r) - 1, 0, -1):
        pressure[i-1] = pressure[i] + rho[i] * gravity[i] * (r[i] - r[i-1])

    return pressure


def compute_profile(r, rho):
    """Compute the 1D profile and bulk values (M_total, MoI_total, MoI_factor, p_centre) of a body,
    using the integrated mass and the last grid radius."""

    M, g, MoI = upward_integration(r, rho)
    p = downward_integration(r, rho, g)

    results = {
        "r": r,
        "rho": rho,
        "M": M,
        "MoI": MoI,
        "g": g,
        "p": p,
        "M_total": M[-1],
        "MoI_total": MoI[-1],
        "MoI_factor": MoI[-1] / (M[-1]*r[-1]**2),
        "p_centre": p[0],
    }

    return results