"""Steady-state wellbore heat transport for the Hasan-Kabir forward model.

Implements Chapter 6 + Appendix 6-A of Hasan & Kabir (2018) 2nd edition:

  - formation dimensionless temperature T_D(t_D)        (Eq 6.10)
  - overall heat-transfer coefficient U_to              (Eq 6.17)
  - annulus natural convection h_a (Dropkin-Sommerscales) (Eq 6-A-22)
  - forced convection in tubing h_t (Dittus-Boelter)    (Eq 6-A-18)
  - radiative coefficient h_r                           (Eq 6-A-2)
  - relaxation distance L_R                             (Eq 6.20)
  - wellbore fluid temperature relaxation solution      (Eq 6.46 family)

Two 2nd-edition conventions are honored explicitly (both were changed from the
1st edition):

  1. **Full h_a** (Eq 6-A-22), NOT the 1st-edition h_a/4 override. Encoded as
     the named constant H_A_CORRECTION_FACTOR (= 1.0). Implementations of the
     1st edition use 0.25; expect a ~0.2-0.5 degF wellhead deviation when
     cross-checking against them.
  2. **Sign of the g sin(alpha) term** in the energy balance follows the
     2nd-edition z-coordinate convention (Eqs 6.13/6.15/6.29). See
     ``fluid_temperature`` for how the source term enters.

Units: US field units throughout.

    length            ft
    temperature       degF (degR where noted)
    pressure          psia
    mass rate w       lbm/hr
    heat capacity     Btu/(lbm degF)
    conductivity k    Btu/(hr ft degF)
    h (htc)           Btu/(hr ft^2 degF)
    density           lbm/ft^3
    viscosity         cp   (converted to lbm/(ft s) internally for Grashof)
    diffusivity       ft^2/hr
    time              hr

Functions accept scalars or numpy arrays via numpy broadcasting.
"""

from __future__ import annotations

import numpy as np

from das.physics.constants import (
    CP_TO_LBM_FT_S,
    DEGF_TO_DEGR,
    GRAVITY_FT_S2,
    J_MECH,
)

# 2nd-edition correction: use the FULL annulus natural-convection coefficient
# from Eq 6-A-22. The 1st edition recommended a quarter of this; that override
# was retracted. Set to 0.25 only to reproduce 1st-edition runs.
H_A_CORRECTION_FACTOR = 1.0

# Stefan-Boltzmann constant, Btu/(hr ft^2 degR^4).
STEFAN_BOLTZMANN = 1.713e-9


# ---------------------------------------------------------------------------
# Formation temperature transient (Eq 6.10)
# ---------------------------------------------------------------------------

def dimensionless_time(diffusivity, t, r_wb):
    """Dimensionless time t_D = (diffusivity * t) / r_wb^2 (Eq 6.7 variables).

    Parameters
    ----------
    diffusivity : array_like
        Formation thermal diffusivity k_e/(rho_e c_e), ft^2/hr.
    t : array_like
        Production/injection time, hr.
    r_wb : array_like
        Wellbore radius, ft.
    """
    diffusivity = np.asarray(diffusivity, dtype=float)
    t = np.asarray(t, dtype=float)
    r_wb = np.asarray(r_wb, dtype=float)
    return diffusivity * t / r_wb**2


def formation_temp_dimensionless(t_D):
    """Dimensionless formation temperature T_D(t_D), Hasan-Kabir Eq 6.10.

        T_D = ln( e^(-0.2 t_D) + (1.5 - 0.3719 e^(-t_D)) sqrt(t_D) )

    The continuous all-time form (preferred over the piecewise Eqs 6.8/6.9 for
    smooth derivatives). T_D is the dimensionless resistance of the transient
    formation; it feeds L_R (Eq 6.20).
    """
    t_D = np.asarray(t_D, dtype=float)
    return np.log(np.exp(-0.2 * t_D) + (1.5 - 0.3719 * np.exp(-t_D)) * np.sqrt(t_D))


def formation_temp_dimensionless_asymptote(t_D):
    """Late-time asymptote T_D -> 0.5 ln(t_D) + 0.4063 (Ramey 1962, Eq 6.11).

    Valid for large t_D (book check: t_D > 200, but agrees with Eq 6.10 to a few
    percent well before that). Provided for cross-checking, not the default.
    """
    t_D = np.asarray(t_D, dtype=float)
    return 0.5 * np.log(t_D) + 0.4063


def formation_temp_dimensionless_early(t_D):
    """Early-time dimensionless formation temperature, Hasan-Kabir Eq 6.9.

        T_D = 1.1282 sqrt(t_D) (1 - 0.3 sqrt(t_D)),   t_D < 1.5

    The short-time branch of the line-source solution. The all-time Eq 6.10
    (``formation_temp_dimensionless``) is preferred for the steady production/
    injection relaxation, but the transient *shut-in* model (App 7-D, Eq 7-D-14)
    needs this early-time form: shut-in falloff is usually minutes-to-hours, well
    inside t_D < 1.5, where Eq 6.10's smoothing is unnecessary and Eq 6.9 is the
    form the appendix's relaxation coefficient is derived against.
    """
    t_D = np.asarray(t_D, dtype=float)
    return 1.1282 * np.sqrt(t_D) * (1.0 - 0.3 * np.sqrt(t_D))


# ---------------------------------------------------------------------------
# Heat-transfer coefficients (Appendix 6-A)
# ---------------------------------------------------------------------------

def grashof_number(r_ci, r_to, rho_a, beta_a, mu_a, delta_T):
    """Annulus Grashof number (Hasan-Kabir Eq 6-A-23).

        Gr = (r_ci - r_to)^3 g rho_a^2 beta_a (T_to - T_ci) / mu_a^2

    Parameters
    ----------
    r_ci, r_to : array_like
        Casing inner radius and tubing outer radius, ft.
    rho_a : array_like
        Annulus fluid density, lbm/ft^3.
    beta_a : array_like
        Annulus fluid thermal expansivity, 1/degF.
    mu_a : array_like
        Annulus fluid viscosity, cp.
    delta_T : array_like
        Temperature drop across the annulus (T_to - T_ci), degF.
    """
    r_ci = np.asarray(r_ci, dtype=float)
    r_to = np.asarray(r_to, dtype=float)
    rho_a = np.asarray(rho_a, dtype=float)
    beta_a = np.asarray(beta_a, dtype=float)
    mu_a_lbm_ft_s = np.asarray(mu_a, dtype=float) * CP_TO_LBM_FT_S
    delta_T = np.asarray(delta_T, dtype=float)
    gap = r_ci - r_to
    return gap**3 * GRAVITY_FT_S2 * rho_a**2 * beta_a * delta_T / mu_a_lbm_ft_s**2


def natural_convection_coefficient(delta_T, r_ci, r_to, k_a, rho_a, cp_a, mu_a, beta_a):
    """Annulus natural-convection coefficient h_a (Hasan-Kabir Eq 6-A-22).

        h_a = H_A_CORRECTION_FACTOR * 0.049 (Gr Pr)^(1/3) Pr^0.074 k_a
              / ( r_to ln(r_ci/r_to) )

    Dropkin-Sommerscales (1965) adapted to cylindrical annuli. Uses the FULL
    coefficient (H_A_CORRECTION_FACTOR = 1.0) per the 2nd-edition retraction of
    the 1st-edition h_a/4 override.

    Pr = c_p mu_a / k_a (with mu_a converted cp -> lbm/(ft hr) to match k_a).
    """
    delta_T = np.asarray(delta_T, dtype=float)
    r_ci = np.asarray(r_ci, dtype=float)
    r_to = np.asarray(r_to, dtype=float)
    k_a = np.asarray(k_a, dtype=float)
    cp_a = np.asarray(cp_a, dtype=float)
    # Prandtl number: mu in lbm/(ft hr) = cp * 6.72e-4 * 3600, k in Btu/(hr ft degF).
    mu_a_lbm_ft_hr = np.asarray(mu_a, dtype=float) * CP_TO_LBM_FT_S * 3600.0
    Pr = cp_a * mu_a_lbm_ft_hr / k_a
    Gr = grashof_number(r_ci, r_to, rho_a, beta_a, mu_a, delta_T)
    GrPr = np.maximum(Gr * Pr, 0.0)
    return (
        H_A_CORRECTION_FACTOR
        * 0.049
        * GrPr**(1.0 / 3.0)
        * Pr**0.074
        * k_a
        / (r_to * np.log(r_ci / r_to))
    )


def forced_convection_coefficient(d, v, rho, mu, cp, k, heating=True):
    """Tubing forced-convection coefficient h_t (Dittus-Boelter, Eq 6-A-18).

        Nu = 0.023 Re^0.8 Pr^n,   h_t = Nu k / d

    n = 0.4 when the fluid is being heated (injection, gaining heat from the
    formation), 0.3 when cooled (production). Re = d v rho / mu, Pr = cp mu / k.

    Parameters
    ----------
    d : array_like
        Tubing inner diameter, ft.
    v : array_like
        Fluid velocity, ft/s.
    rho : array_like
        Fluid density, lbm/ft^3.
    mu : array_like
        Fluid viscosity, cp.
    cp : array_like
        Fluid heat capacity, Btu/(lbm degF).
    k : array_like
        Fluid thermal conductivity, Btu/(hr ft degF).
    heating : bool
        True for injection (n = 0.4), False for production (n = 0.3).
    """
    d = np.asarray(d, dtype=float)
    v = np.asarray(v, dtype=float)
    rho = np.asarray(rho, dtype=float)
    mu_lbm_ft_s = np.asarray(mu, dtype=float) * CP_TO_LBM_FT_S
    cp = np.asarray(cp, dtype=float)
    k = np.asarray(k, dtype=float)
    n = 0.4 if heating else 0.3
    Re = d * v * rho / mu_lbm_ft_s
    # Pr uses mu in lbm/(ft hr) to be consistent with k in per-hr units.
    Pr = cp * (mu_lbm_ft_s * 3600.0) / k
    Nu = 0.023 * Re**0.8 * Pr**n
    return Nu * k / d


def radiative_coefficient(T_to, T_ci, eps_to=0.9, eps_ci=0.9):
    """Annulus radiative coefficient h_r (Hasan-Kabir Eq 6-A-2).

        h_r = sigma (T_to^2 + T_ci^2)(T_to + T_ci) / (1/eps_to + 1/eps_ci - 1)

    Temperatures in degF (converted to degR internally). Usually small in
    petroleum wells but additive to h_a in Eq 6.17.
    """
    T_to_R = np.asarray(T_to, dtype=float) + DEGF_TO_DEGR
    T_ci_R = np.asarray(T_ci, dtype=float) + DEGF_TO_DEGR
    denom = 1.0 / eps_to + 1.0 / eps_ci - 1.0
    return STEFAN_BOLTZMANN * (T_to_R**2 + T_ci_R**2) * (T_to_R + T_ci_R) / denom


# ---------------------------------------------------------------------------
# Overall heat-transfer coefficient (Eq 6.17) + the App 6-A iteration
# ---------------------------------------------------------------------------

def overall_heat_transfer_coefficient(
    r_ti, r_to, r_ci, r_co, r_wb, h_t, h_a, h_r, k_t, k_c, k_cem
):
    """Overall heat-transfer coefficient U_to referenced to tubing OD (Eq 6.17).

        1/U_to = r_to/(r_ti h_t)
               + r_to ln(r_to/r_ti)/k_t
               + r_to ln(r_co/r_ci)/k_c
               + r_to ln(r_wb/r_co)/k_cem
               + 1/(h_a + h_r)

    The annulus term 1/(h_a + h_r) dominates (other terms are metal/cement
    conductivities, two-plus orders of magnitude smaller resistance).
    """
    r_ti, r_to, r_ci, r_co, r_wb = (
        np.asarray(x, dtype=float) for x in (r_ti, r_to, r_ci, r_co, r_wb)
    )
    h_t, h_a, h_r = (np.asarray(x, dtype=float) for x in (h_t, h_a, h_r))
    inv = (
        r_to / (r_ti * h_t)
        + r_to * np.log(r_to / r_ti) / k_t
        + r_to * np.log(r_co / r_ci) / k_c
        + r_to * np.log(r_wb / r_co) / k_cem
        + 1.0 / (h_a + h_r)
    )
    return 1.0 / inv


def solve_annulus_delta_T(
    delta_T_total, geom, annulus, h_t, k_t, k_c, k_cem,
    delta_T_init=10.0, tol=1e-4, max_iter=50,
):
    """Iterate the annulus temperature drop -> h_a -> U_to fixed point (App 6-A).

    h_a depends on the annulus Grashof number, which depends on the annulus
    temperature drop delta_T_ann = T_to - T_ci, which in turn depends on U_to
    via the resistance split:

        delta_T_ann = delta_T_total * U_to / (h_a + h_r)

    (the annulus resistance is 1/(h_a+h_r); U_to is referenced so that the
    annulus carries that fraction of the total fluid-to-formation drop).

    The book's Field Example converges in 3-4 iterations (lands near 4 degF).

    Parameters
    ----------
    delta_T_total : float
        Total fluid-to-formation temperature difference (T_f - T_ei), degF.
    geom : dict
        Radii r_ti, r_to, r_ci, r_co, r_wb (ft).
    annulus : dict
        Annulus fluid props: k_a, rho_a, cp_a, mu_a, beta_a, plus optional
        emissivities eps_to, eps_ci for h_r.
    h_t : float
        Tubing forced-convection coefficient (Btu/hr-ft^2-degF).
    k_t, k_c, k_cem : float
        Tubing, casing, cement conductivities.

    Returns
    -------
    dict with keys delta_T_ann, h_a, h_r, U_to, iterations, converged.
    """
    g = geom
    a = annulus
    dT = float(delta_T_init)
    eps_to = a.get("eps_to", 0.9)
    eps_ci = a.get("eps_ci", 0.9)
    converged = False
    iterations = 0
    for _ in range(max_iter):
        iterations += 1
        h_a = float(
            natural_convection_coefficient(
                dT, g["r_ci"], g["r_to"], a["k_a"], a["rho_a"], a["cp_a"],
                a["mu_a"], a["beta_a"],
            )
        )
        # Radiative coefficient uses the same annulus drop as a proxy for T_to,
        # T_ci absolute levels; pass representative temps if available.
        T_to = a.get("T_to", 150.0)
        T_ci = T_to - dT
        h_r = float(radiative_coefficient(T_to, T_ci, eps_to, eps_ci))
        U_to = float(
            overall_heat_transfer_coefficient(
                g["r_ti"], g["r_to"], g["r_ci"], g["r_co"], g["r_wb"],
                h_t, h_a, h_r, k_t, k_c, k_cem,
            )
        )
        dT_new = delta_T_total * U_to / (h_a + h_r)
        if abs(dT_new - dT) < tol:
            dT = dT_new
            converged = True
            break
        dT = dT_new
    return {
        "delta_T_ann": dT, "h_a": h_a, "h_r": h_r, "U_to": U_to,
        "iterations": iterations, "converged": converged,
    }


# ---------------------------------------------------------------------------
# Relaxation distance (Eq 6.20) and the fluid-temperature solution (Eq 6.46)
# ---------------------------------------------------------------------------

def relaxation_distance(w, cp, r_to, U_to, k_e, T_D):
    """Relaxation parameter L_R [1/ft], Hasan-Kabir Eq 6.20. NOTE: the paper
    (Eq. 7) defines L_R as the relaxation LENGTH [ft] = the reciprocal of this
    value; the paper's Nomenclature records the convention flip explicitly.

        L_R = (2 pi / (w c_p)) * ( r_to U_to k_e / (k_e + r_to U_to T_D) )

    This is Ramey's 1/A. It is the single number governing fluid<->formation
    thermal coupling: the fluid temperature relaxes toward the formation
    temperature over a characteristic length 1/L_R. Weak function of depth, so
    a constant-L_R approximation per segment is good.

    Parameters
    ----------
    w : array_like
        Total mass flow rate, lbm/hr.
    cp : array_like
        Fluid heat capacity, Btu/(lbm degF).
    r_to : array_like
        Tubing outer radius, ft.
    U_to : array_like
        Overall heat-transfer coefficient, Btu/(hr ft^2 degF).
    k_e : array_like
        Formation conductivity, Btu/(hr ft degF).
    T_D : array_like
        Dimensionless formation temperature (Eq 6.10).
    """
    w, cp, r_to, U_to, k_e, T_D = (
        np.asarray(x, dtype=float) for x in (w, cp, r_to, U_to, k_e, T_D)
    )
    return (2.0 * np.pi / (w * cp)) * (r_to * U_to * k_e / (k_e + r_to * U_to * T_D))


def fluid_temperature(s, T_f_in, T_ei_in, g_G, L_R, phi=0.0):
    """Wellbore fluid temperature a distance ``s`` along the flow direction,
    from the relaxation solution of the energy balance (Hasan-Kabir Eq 6.46
    family, written in manifestly-stable decay form; L_R in the reciprocal
    [1/ft] convention).

    The energy balance (Eqs 6.13/6.26, 2nd-ed sign convention) is

        dT_f/ds = -L_R (T_f - T_ei(s)) - phi

    with the undisturbed formation temperature varying linearly along the path,
    T_ei(s) = T_ei_in + G s, where G = g_G is the geothermal
    gradient projected along the flow direction (= g_G sin(alpha)). Its closed
    form is

        T_f(s) = T_ei(s) - (phi + G)/L_R
                 + ( T_f_in - T_ei_in + (phi + G)/L_R ) e^(-L_R s)

    Properties: T_f(0) = T_f_in (inlet BC); as s -> inf, T_f relaxes to
    T_ei(s) - (phi + G)/L_R, i.e. the fluid trails the formation by the constant
    offset (phi + G)/L_R (the classic geothermal-gradient lag). For injection
    the inlet is the wellhead (cold fluid warming downward); for production the
    inlet is bottomhole. ``phi`` (Eq 6.27: g sin(alpha) work + kinetic +
    Joule-Thomson) is small for single-phase liquid injection but not zero --
    do not silently drop it.

    Parameters
    ----------
    s : array_like
        Distance along the flow direction from the inlet, ft (>= 0).
    T_f_in : array_like
        Fluid temperature at the inlet, degF.
    T_ei_in : array_like
        Undisturbed formation temperature at the inlet, degF.
    g_G : array_like
        Projected geothermal gradient dT_ei/ds = g_G sin(alpha), degF/ft.
    L_R : array_like
        Relaxation parameter, 1/ft (Eq 6.20).
    phi : array_like, optional
        Lumped source term (Eq 6.27), degF/ft. Default 0.
    """
    s, T_f_in, T_ei_in, G, L_R, phi = (
        np.asarray(x, dtype=float) for x in (s, T_f_in, T_ei_in, g_G, L_R, phi)
    )
    T_ei_s = T_ei_in + G * s
    offset = (phi + G) / L_R
    return T_ei_s - offset + (T_f_in - T_ei_in + offset) * np.exp(-L_R * s)


# ---------------------------------------------------------------------------
# Lumped source term phi (Eq 6.27) -- Sagar et al. (1991) empirical correlation
# ---------------------------------------------------------------------------

def phi_sagar(p_wh, w, glr, api, gamma_g, g_G):
    """Lumped energy-balance source term phi [degF/ft], Sagar et al. (1991)
    empirical correlation (Hasan-Kabir 2nd-ed Eq 6.27 region; 1st-ed Eq 5.40).

        phi = -0.002978 + 1.006e-6 p_wh + 1.906e-4 w - 1.047e-6 GLR
              + 3.229e-5 API + 0.004009 gamma_g - 0.3551 g_G

    Bundles the kinetic-energy and Joule-Thomson contributions for two-phase
    flow without an explicit C_J calculation. Calibrated for total mass rate
    w < 5 lbm/s; Sagar set phi = 0 for w > 5 lbm/s. Reproduces the Ch 6 Field
    Example value phi ~ 0.00074 degF/ft (w = 2.41 lbm/s).

    This phi is the asymptotic-lag numerator that combines with the geothermal
    and gravitational-work terms; see the wellbore solver for how it enters the
    relaxation source.

    Parameters
    ----------
    p_wh : float
        Wellhead pressure, psig.
    w : float
        Total mass flow rate, lbm/s.
    glr : float
        Producing gas-liquid ratio, scf/STB.
    api : float
        Oil API gravity, degrees.
    gamma_g : float
        Gas specific gravity (air = 1).
    g_G : float
        Geothermal gradient, degF/ft.
    """
    if w > 5.0:
        return 0.0
    return (
        -0.002978
        + 1.006e-6 * p_wh
        + 1.906e-4 * w
        - 1.047e-6 * glr
        + 3.229e-5 * api
        + 0.004009 * gamma_g
        - 0.3551 * g_G
    )


def psi(g_G, alpha, cp, phi=0.0):
    """Energy-balance source term psi [degF/ft] (paper Eq. 6); Hasan-Kabir Eq 6.29
    (production) / Eq 7-D-5 (injection) -- the book uses the same psi for both
    directions.

        psi = g_G sin(alpha) + phi - sin(alpha) / (cp J)

    The numerator of the asymptotic fluid-formation lag psi/L_R. The final term
    is the adiabatic (static-head) contribution g sin(alpha)/(cp J g_c) with
    g/g_c taken as 1 lbf/lbm, matching the convention used elsewhere in the
    field-unit chain. ``phi`` carries the kinetic + Joule-Thomson source
    (``phi_sagar`` for two-phase production; small or zero for single-phase
    liquid injection).

    Shared by the production wellbore solver (its ``bracket``/``lag``) and the
    transient injection model (``thermal_transient.psi_injection``) so the two
    paths cannot silently diverge.

    Parameters
    ----------
    g_G : array_like
        Geothermal gradient, degF/ft.
    alpha : array_like
        Inclination from horizontal, radians (pi/2 = vertical).
    cp : array_like
        Fluid heat capacity, Btu/(lbm degF).
    phi : array_like, optional
        Kinetic + Joule-Thomson source (Eq 6.27 / 7-D-4), degF/ft. Default 0.
    """
    g_G, alpha, cp, phi = (np.asarray(x, dtype=float) for x in (g_G, alpha, cp, phi))
    return g_G * np.sin(alpha) + phi - np.sin(alpha) / (cp * J_MECH)
