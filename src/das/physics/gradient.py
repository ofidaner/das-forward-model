"""Two-phase pressure-gradient (momentum balance) for the Hasan-Kabir forward
model.

Implements the per-node pressure-gradient closure of the top-down march, i.e.
the Hasan & Kabir (2018) momentum balance:

    -(dp/dz)_total = [ -(dp/dz)_hydrostatic - (dp/dz)_friction ]
                     / ( 1 - rho_m v_m v_sg / (144 p g_c) )

with the three components

    -(dp/dz)_hydrostatic = sin(alpha) rho_m / 144
    -(dp/dz)_friction    = f_D rho_m v_m^2 / (2 d g_c 144)
    kinetic denominator   = 1 - rho_m v_m v_sg / (144 p g_c)

The friction factor f_D is the Darcy friction factor from an explicit
Colebrook approximation (Zigrang-Sylvester 1982); ``friction_factor_colebrook``
provides the implicit Colebrook reference the explicit form is validated
against.

Units: US field units throughout.

    velocity v        ft/s
    diameter d        ft
    density rho       lbm/ft^3
    viscosity mu      cp   (converted to lbm/(ft s) internally for Re)
    pressure p        psia
    gradient          psi/ft
    roughness eps     ft

The in-situ mixture density ``rho_m = rho_g f_g + rho_L (1 - f_g)`` (with the
slip holdup f_g from ``regime.gas_holdup``) drives the hydrostatic head and the
friction Reynolds number. ``v_m = v_sL + v_sg`` is the no-slip superficial sum.

Functions accept scalars or numpy arrays via numpy broadcasting.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from das.physics.constants import CP_TO_LBM_FT_S, G_C, PSF_PER_PSI

# Below this Reynolds number the flow is laminar (f_D = 64/Re).
RE_LAMINAR = 2300.0


def mixture_density(rho_g, rho_L, f_g):
    """In-situ two-phase mixture density rho_m [lbm/ft^3] (paper Eq. 2).

        rho_m = rho_g f_g + rho_L (1 - f_g)

    ``f_g`` is the in-situ gas volume fraction (slip holdup) from
    ``regime.gas_holdup`` -- NOT the no-slip fraction v_sg/v_m. Using the slip
    holdup here is what makes the hydrostatic head correct for slug/bubbly flow.
    """
    rho_g = np.asarray(rho_g, dtype=float)
    rho_L = np.asarray(rho_L, dtype=float)
    f_g = np.asarray(f_g, dtype=float)
    return rho_g * f_g + rho_L * (1.0 - f_g)


def mixture_reynolds(rho_m, v_m, d, mu_m):
    """Mixture Reynolds number Re_m.

        Re_m = rho_m v_m d / mu_m

    Parameters
    ----------
    rho_m : array_like
        In-situ mixture density, lbm/ft^3.
    v_m : array_like
        Mixture (no-slip superficial) velocity v_sL + v_sg, ft/s.
    d : array_like
        Pipe inner diameter, ft.
    mu_m : array_like
        Mixture viscosity, cp (converted to lbm/(ft s) internally).
    """
    rho_m = np.asarray(rho_m, dtype=float)
    v_m = np.asarray(v_m, dtype=float)
    d = np.asarray(d, dtype=float)
    mu_lbm_ft_s = np.asarray(mu_m, dtype=float) * CP_TO_LBM_FT_S
    return rho_m * v_m * d / mu_lbm_ft_s


def friction_factor_zigrang(Re, rel_roughness):
    """Darcy friction factor f_D, Zigrang-Sylvester (1982) explicit Colebrook
    approximation (the f_D of paper Eq. 3).

        1/sqrt(f) = -2 log10[ eps/(3.7 d)
                              - (5.02/Re) log10( eps/(3.7 d) + 13/Re ) ]

    Laminar branch (Re < 2300): f_D = 64/Re. Validated against the implicit
    Colebrook solution in ``friction_factor_colebrook`` to < 1% over
    4e3 < Re < 1e8, 0 <= eps/d <= 0.05.

    Parameters
    ----------
    Re : array_like
        Reynolds number.
    rel_roughness : array_like
        Relative roughness eps/d (dimensionless).
    """
    Re = np.asarray(Re, dtype=float)
    rr = np.asarray(rel_roughness, dtype=float)
    a = rr / 3.7
    with np.errstate(divide="ignore", invalid="ignore"):
        inner = a - (5.02 / Re) * np.log10(a + 13.0 / Re)
        inv_sqrt = -2.0 * np.log10(inner)
        f_turb = 1.0 / inv_sqrt**2
        f_lam = 64.0 / Re
    return np.where(Re < RE_LAMINAR, f_lam, f_turb)


def friction_factor_colebrook(Re, rel_roughness):
    """Darcy friction factor f_D from the implicit Colebrook-White equation,
    solved by Brent root-finding. Reference for ``friction_factor_zigrang``.

        1/sqrt(f) = -2 log10[ eps/(3.7 d) + 2.51/(Re sqrt(f)) ]

    Scalar-only (root-find per call); use ``friction_factor_zigrang`` in the
    vectorized solver. Laminar branch (Re < 2300): f_D = 64/Re.
    """
    Re = float(Re)
    rr = float(rel_roughness)
    if Re < RE_LAMINAR:
        return 64.0 / Re

    def residual(f):
        return 1.0 / np.sqrt(f) + 2.0 * np.log10(rr / 3.7 + 2.51 / (Re * np.sqrt(f)))

    return brentq(residual, 1e-4, 1.0, xtol=1e-12)


def pressure_gradient(rho_m, v_m, v_sg, d, p, alpha, mu_m, roughness):
    """Total two-phase pressure gradient -(dp/dz) [psi/ft] and its components
    (paper Eq. 3 in field units; Hasan-Kabir momentum balance).

    Returns the magnitude of the (downward-positive) gradient so it can be added
    directly to pressure when marching top-down:
    ``p_{j} = p_{j-1} + grad * dMD``.

        -(dp/dz)_hydrostatic = sin(alpha) rho_m / 144
        -(dp/dz)_friction    = f_D rho_m v_m^2 / (2 d g_c 144)
        -(dp/dz)_total       = (hydrostatic + friction) / (1 - E_k)
        E_k                  = rho_m v_m v_sg / (144 p g_c)   (kinetic term)

    Parameters
    ----------
    rho_m : array_like
        In-situ mixture density, lbm/ft^3 (use ``mixture_density``).
    v_m : array_like
        Mixture velocity v_sL + v_sg, ft/s.
    v_sg : array_like
        Superficial gas velocity, ft/s (drives the kinetic term).
    d : array_like
        Pipe inner diameter, ft.
    p : array_like
        Local pressure, psia.
    alpha : array_like
        Inclination from horizontal, radians (vertical = pi/2).
    mu_m : array_like
        Mixture viscosity, cp.
    roughness : array_like
        Absolute pipe roughness eps, ft.

    Returns
    -------
    dict with keys ``hydrostatic``, ``friction``, ``total`` (all psi/ft),
    ``f_darcy``, ``reynolds``, ``kinetic_factor`` (the 1 - E_k denominator).
    """
    rho_m = np.asarray(rho_m, dtype=float)
    v_m = np.asarray(v_m, dtype=float)
    v_sg = np.asarray(v_sg, dtype=float)
    d = np.asarray(d, dtype=float)
    p = np.asarray(p, dtype=float)
    alpha = np.asarray(alpha, dtype=float)

    Re = mixture_reynolds(rho_m, v_m, d, mu_m)
    rel_roughness = np.asarray(roughness, dtype=float) / d
    f_d = friction_factor_zigrang(Re, rel_roughness)

    # Hydrostatic head is rho_m * (g/g_c) / 144; g/g_c = 1 lbf/lbm (field-unit
    # convention) so the factor drops out numerically. The friction and kinetic
    # terms below DO carry g_c explicitly -- it survives there because it
    # converts the lbm-acceleration (rho v^2 / d, rho v^2 / p) into lbf.
    hydrostatic = np.sin(alpha) * rho_m / PSF_PER_PSI
    friction = f_d * rho_m * v_m**2 / (2.0 * d * G_C * PSF_PER_PSI)
    kinetic_factor = 1.0 - rho_m * v_m * v_sg / (PSF_PER_PSI * p * G_C)
    total = (hydrostatic + friction) / kinetic_factor

    return {
        "hydrostatic": hydrostatic,
        "friction": friction,
        "total": total,
        "f_darcy": f_d,
        "reynolds": Re,
        "kinetic_factor": kinetic_factor,
    }
