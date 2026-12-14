"""PVT correlations for the Hasan-Kabir forward model.

Implements the four canonical correlations called for in
Hasan & Kabir (2018) 2nd edition, Ch 3:

- Standing (1981) — solution gas-oil ratio R_s, bubblepoint p_b,
  oil formation volume factor B_o
- Dranchuk & Abou-Kassem (1975) — gas Z-factor (with Sutton 1985
  pseudocritical correlations for gamma_g)
- Beggs & Robinson (1975) — oil viscosity (dead and live)
- Baker & Swerdloff (1956) — oil-gas surface tension

Units: US field units throughout.

    pressure          psia
    temperature       degF (some helpers convert to degR internally)
    GOR / R_s         scf/STB
    B_o               bbl/STB (reservoir bbl per stock-tank bbl)
    gas gravity       dimensionless (air = 1)
    oil gravity       degrees API or specific gravity (functions specify)
    density           lbm/ft^3
    viscosity         cp
    surface tension   dynes/cm

Functions accept scalars or numpy arrays via numpy broadcasting.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from das.physics.constants import (
    BBL_TO_FT3,
    DEGF_TO_DEGR,
    RHO_AIR_STD,
    RHO_WATER_STD,
)

# PVT-specific physical constants in field units (cross-module ones live in
# das.physics.constants).
R_GAS_FIELD = 10.7316  # psia * ft^3 / (lbmol * degR), universal gas constant
M_AIR = 28.9625        # lbm/lbmol, molecular weight of air


# ---------------------------------------------------------------------------
# Oil gravity utilities
# ---------------------------------------------------------------------------

def specific_gravity_oil(api: float) -> float:
    """Oil specific gravity (water = 1) from API gravity.

    Standing definition: gamma_o = 141.5 / (131.5 + degAPI).
    """
    return 141.5 / (131.5 + api)


def api_from_specific_gravity(gamma_o: float) -> float:
    """API gravity from oil specific gravity (water = 1)."""
    return 141.5 / gamma_o - 131.5


# ---------------------------------------------------------------------------
# Standing (1981) — solution gas/oil ratio, bubblepoint, formation volume factor
# ---------------------------------------------------------------------------

def rs_standing(p, T, gamma_g, api, p_b=None):
    """Solution gas-oil ratio R_s [scf/STB] from Standing (1981).

    Below bubblepoint (p < p_b): R_s grows with pressure following Standing.
    At or above bubblepoint: R_s = R_sb (constant, the producing GOR).

    If p_b is not provided, the unbounded Standing form is returned. For an
    undersaturated point (p > p_b) the caller should clamp R_s at R_sb.

    Standing's form (in field units):
        R_s = gamma_g * [(p / 18.2 + 1.4) * 10^x]^1.2048
        x   = 0.0125 * degAPI - 0.00091 * T_F

    Parameters
    ----------
    p : array_like
        Pressure, psia.
    T : array_like
        Temperature, degF.
    gamma_g : float
        Gas specific gravity (air = 1).
    api : float
        Oil API gravity, degrees.
    p_b : array_like, optional
        Bubblepoint pressure, psia. If provided, R_s is clamped to its value
        at p = p_b for p > p_b (undersaturated oil).
    """
    p = np.asarray(p, dtype=float)
    T = np.asarray(T, dtype=float)
    x = 0.0125 * api - 0.00091 * T
    rs = gamma_g * ((p / 18.2 + 1.4) * 10.0**x) ** 1.2048
    if p_b is not None:
        p_b_arr = np.asarray(p_b, dtype=float)
        rs_at_pb = gamma_g * ((p_b_arr / 18.2 + 1.4) * 10.0**x) ** 1.2048
        rs = np.where(p >= p_b_arr, rs_at_pb, rs)
    return rs


def bubblepoint_standing(rs, T, gamma_g, api):
    """Bubblepoint pressure p_b [psia] from Standing (1981), inverted.

    Inverts rs_standing for p:
        p_b = 18.2 * [(R_s / gamma_g)^(1/1.2048) / 10^x - 1.4]
        x   = 0.0125 * degAPI - 0.00091 * T_F

    Parameters
    ----------
    rs : array_like
        Solution GOR at bubblepoint = producing GOR, scf/STB.
    T : array_like
        Temperature, degF.
    gamma_g : float
        Gas specific gravity.
    api : float
        API gravity.
    """
    rs = np.asarray(rs, dtype=float)
    T = np.asarray(T, dtype=float)
    x = 0.0125 * api - 0.00091 * T
    inner = (rs / gamma_g) ** (1.0 / 1.2048) / 10.0**x - 1.4
    return 18.2 * inner


def bo_standing(rs, T, gamma_g, api):
    """Oil formation volume factor B_o [bbl/STB] from Standing (1981).

    Below or at bubblepoint:
        B_o = 0.9759 + 1.2e-4 * F^1.2
        F   = R_s * (gamma_g / gamma_o)^0.5 + 1.25 * T_F

    Above bubblepoint the caller must apply isothermal compressibility
    correction; not included here (not needed for the cases in the paper).

    Parameters
    ----------
    rs : array_like
        Solution GOR, scf/STB.
    T : array_like
        Temperature, degF.
    gamma_g : float
        Gas specific gravity.
    api : float
        API gravity.
    """
    rs = np.asarray(rs, dtype=float)
    T = np.asarray(T, dtype=float)
    gamma_o = specific_gravity_oil(api)
    F = rs * (gamma_g / gamma_o) ** 0.5 + 1.25 * T
    return 0.9759 + 1.2e-4 * F**1.2


# ---------------------------------------------------------------------------
# Pseudocritical properties (Sutton 1985 for natural-gas mixtures)
# ---------------------------------------------------------------------------

def pseudocritical_sutton(gamma_g):
    """Pseudocritical pressure and temperature for a natural-gas mixture.

    Sutton (1985) correlation, valid for 0.57 <= gamma_g <= 1.68.

    Returns
    -------
    p_pc : float
        Pseudocritical pressure, psia.
    T_pc : float
        Pseudocritical temperature, degR.
    """
    p_pc = 756.8 - 131.0 * gamma_g - 3.6 * gamma_g**2
    T_pc = 169.2 + 349.5 * gamma_g - 74.0 * gamma_g**2
    return p_pc, T_pc


# ---------------------------------------------------------------------------
# Dranchuk-Abou-Kassem (1975) — gas Z-factor
# ---------------------------------------------------------------------------

# DAK coefficients (Dranchuk & Abou-Kassem 1975, Table 1)
_DAK_A = (
    0.3265, -1.0700, -0.5339, 0.01569, -0.05165,
    0.5475, -0.7361, 0.1844, 0.1056, 0.6134, 0.7210,
)


def _dak_residual(rho_r, p_pr, T_pr):
    """Residual of the DAK equation in reduced density rho_r."""
    A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11 = _DAK_A
    c1 = A1 + A2/T_pr + A3/T_pr**3 + A4/T_pr**4 + A5/T_pr**5
    c2 = A6 + A7/T_pr + A8/T_pr**2
    c3 = A9 * (A7/T_pr + A8/T_pr**2)
    c4 = A10 * (1.0 + A11 * rho_r**2) * (rho_r**2 / T_pr**3) * np.exp(-A11 * rho_r**2)
    # Z = 0.27 p_pr / (rho_r T_pr), so the DAK form rearranges to:
    # 1 + c1*rho_r + c2*rho_r^2 - c3*rho_r^5 + c4 - 0.27*p_pr/(rho_r*T_pr) = 0
    return (
        1.0
        + c1 * rho_r
        + c2 * rho_r**2
        - c3 * rho_r**5
        + c4
        - 0.27 * p_pr / (rho_r * T_pr)
    )


def z_factor_dak(p, T, gamma_g):
    """Gas Z-factor from Dranchuk & Abou-Kassem (1975).

    Iterative solve in reduced density. Sutton pseudocriticals from gamma_g.

    Parameters
    ----------
    p : array_like
        Pressure, psia.
    T : array_like
        Temperature, degF.
    gamma_g : float
        Gas specific gravity.

    Returns
    -------
    Z : ndarray
        Compressibility factor, dimensionless.
    """
    p_arr = np.atleast_1d(np.asarray(p, dtype=float))
    T_arr = np.atleast_1d(np.asarray(T, dtype=float))
    p_pc, T_pc = pseudocritical_sutton(gamma_g)
    T_R = T_arr + DEGF_TO_DEGR
    p_pr = p_arr / p_pc
    T_pr = T_R / T_pc

    # Broadcast to common shape
    p_pr_b, T_pr_b = np.broadcast_arrays(p_pr, T_pr)
    Z = np.empty_like(p_pr_b, dtype=float)

    for idx in np.ndindex(p_pr_b.shape):
        ppr_i = float(p_pr_b[idx])
        tpr_i = float(T_pr_b[idx])
        # Reduced density bracketed in [1e-6, 2.5] for typical conditions.
        try:
            rho_r = brentq(_dak_residual, 1e-6, 2.5, args=(ppr_i, tpr_i), xtol=1e-10)
        except ValueError:
            # Edge of validity; fall back to a wider bracket.
            rho_r = brentq(_dak_residual, 1e-8, 5.0, args=(ppr_i, tpr_i), xtol=1e-10)
        Z[idx] = 0.27 * ppr_i / (rho_r * tpr_i)

    if np.isscalar(p) and np.isscalar(T):
        return float(Z.reshape(()))
    return Z.reshape(np.broadcast_shapes(p_arr.shape, T_arr.shape))


# ---------------------------------------------------------------------------
# Beggs-Robinson (1975) — oil viscosity
# ---------------------------------------------------------------------------

def viscosity_oil_dead(T, api):
    """Dead-oil viscosity [cp] from Beggs & Robinson (1975).

    mu_od = 10^x - 1
    x     = y * T_F^(-1.163)
    y     = 10^z
    z     = 3.0324 - 0.02023 * degAPI

    Valid range: 0 < degAPI < 58, 70 < T_F < 295.
    """
    T = np.asarray(T, dtype=float)
    z = 3.0324 - 0.02023 * api
    y = 10.0**z
    x = y * T ** (-1.163)
    return 10.0**x - 1.0


def viscosity_oil_live(rs, T, api):
    """Live-oil (saturated) viscosity [cp] from Beggs & Robinson (1975).

    mu_o = a * mu_od^b
    a    = 10.715 * (R_s + 100)^(-0.515)
    b    = 5.44 * (R_s + 150)^(-0.338)
    """
    rs = np.asarray(rs, dtype=float)
    mu_od = viscosity_oil_dead(T, api)
    a = 10.715 * (rs + 100.0) ** (-0.515)
    b = 5.44 * (rs + 150.0) ** (-0.338)
    return a * mu_od**b


# ---------------------------------------------------------------------------
# Baker-Swerdloff (1956) — oil-gas surface tension
# ---------------------------------------------------------------------------

def surface_tension_oil_gas(p, T, api):
    """Oil-gas interfacial tension sigma_o [dynes/cm] from Baker & Swerdloff (1956).

    Two-step procedure:
    1. Dead-oil surface tension at atmospheric pressure, linearly interpolated
       between 68 degF and 100 degF anchors:
            sigma_68  = 39.0  - 0.2571 * degAPI    (at 68 degF, dynes/cm)
            sigma_100 = 37.5  - 0.2571 * degAPI    (at 100 degF, dynes/cm)
       For T > 100 or T < 68, linearly extrapolate.
    2. Pressure correction (gas dissolution into oil reduces interfacial tension):
            sigma(p) = sigma_atm * (1.0 - 0.024 * p^0.45)
       Clamped to a small positive value at high p.

    The book notes this is approximate.
    """
    p = np.asarray(p, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma_68 = 39.0 - 0.2571 * api
    sigma_100 = 37.5 - 0.2571 * api
    # Linear interpolation in T between 68 and 100 degF (and extrapolation outside)
    sigma_atm = sigma_68 + (sigma_100 - sigma_68) * (T - 68.0) / (100.0 - 68.0)
    correction = np.maximum(1.0 - 0.024 * np.maximum(p, 0.0) ** 0.45, 0.01)
    return np.maximum(sigma_atm * correction, 0.1)


# ---------------------------------------------------------------------------
# Density helpers
# ---------------------------------------------------------------------------

def density_gas(p, T, gamma_g, Z=None):
    """Gas density [lbm/ft^3] from the real gas law.

    rho_g = p * M_gas / (Z * R * T_R),  M_gas = gamma_g * M_air.

    If Z is not supplied, computed via z_factor_dak(p, T, gamma_g).
    """
    p = np.asarray(p, dtype=float)
    T = np.asarray(T, dtype=float)
    if Z is None:
        Z = z_factor_dak(p, T, gamma_g)
    T_R = T + DEGF_TO_DEGR
    M_gas = gamma_g * M_AIR
    return p * M_gas / (Z * R_GAS_FIELD * T_R)


def density_oil(rs, B_o, api, gamma_g):
    """In-situ oil density [lbm/ft^3] from mass balance.

    rho_o = (rho_oSC + R_s * rho_gSC / 5.615) / B_o

    Stock-tank densities:
        rho_oSC = gamma_o * 62.4              (lbm/ft^3, water at SC)
        rho_gSC = gamma_g * rho_airSC
        rho_airSC = M_air * p_SC / (R T_SC)   at p_SC=14.7 psia, T_SC=520 degR
                  = 28.9625 * 14.7 / (10.7316 * 520) = 0.0764 lbm/ft^3

    The 5.615 converts STB of oil to ft^3 (1 STB = 5.615 ft^3).
    R_s is scf/STB, so R_s/5.615 gives scf of gas per ft^3 of stock-tank oil.
    Multiplied by rho_gSC (lbm/ft^3 at SC) gives lbm of gas / ft^3 of oil.

    Parameters
    ----------
    rs : array_like
        Solution GOR, scf/STB.
    B_o : array_like
        Oil formation volume factor, bbl/STB (== ft^3/ft^3).
    api : float
        API gravity.
    gamma_g : float
        Gas specific gravity.
    """
    rs = np.asarray(rs, dtype=float)
    B_o = np.asarray(B_o, dtype=float)
    gamma_o = specific_gravity_oil(api)
    rho_o_SC = gamma_o * RHO_WATER_STD
    rho_g_SC = gamma_g * RHO_AIR_STD  # lbm/ft^3, air at SC times gamma_g
    return (rho_o_SC + rs * rho_g_SC / BBL_TO_FT3) / B_o


def gas_fvf(p, T, gamma_g, Z=None):
    """Gas formation volume factor B_g [ft^3/scf] from the real gas law.

        B_g = (p_sc / T_sc) * Z T_R / p = 0.02827 * Z (T + 459.67) / p

    with standard conditions p_sc = 14.696 psia, T_sc = 519.67 degR. Converts a
    free-gas rate at standard conditions (scf) to the in-situ volume (ft^3) at
    local (p, T) -- the quantity that turns a producing GLR into a superficial
    gas velocity. If Z is not supplied it is computed via z_factor_dak.

    Parameters
    ----------
    p : array_like
        Pressure, psia.
    T : array_like
        Temperature, degF.
    gamma_g : float
        Gas specific gravity (air = 1).
    Z : array_like, optional
        Gas compressibility factor; computed if omitted.
    """
    p = np.asarray(p, dtype=float)
    T = np.asarray(T, dtype=float)
    if Z is None:
        Z = z_factor_dak(p, T, gamma_g)
    return 0.0282793 * Z * (T + DEGF_TO_DEGR) / p
