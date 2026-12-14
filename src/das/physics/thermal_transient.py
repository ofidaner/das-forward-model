"""Transient wellbore heat transport during water *injection* and shut-in.

Implements Appendix 7-D of Hasan & Kabir (2018) 2nd edition. Where Chapter 6
(``thermal.py``) is the steady-state production model, App 7-D adds the time
dimension on the injection side -- the direct field acid-injection
analog:

  - transient injection fluid temperature  T_f(z, t)        (Eq 7-D-6)
  - steady-state injection limit  T_fo(z) = T_f(z, inf)     (Eq 7-D-7)
  - shut-in (falloff) fluid temperature  T_f(z, t_si)       (Eq 7-D-16)

plus two transcription helpers that form the lumped constants those solutions
take -- the injection time constant ``a`` (Eq 7-D-3) and the source term ``psi``
(Eq 7-D-5).

Sign / coordinate conventions follow the 2nd edition: ``z`` measured from
surface downward, inclination ``alpha`` from horizontal. For an injector the
boundary condition sits at the **wellhead** (cold fluid entering at T_fwh and
warming toward the formation as it descends) -- the mirror of the production
model's bottomhole BC. The shut-in solution then relaxes the end-of-injection
profile back toward the formation temperature once flow stops.

Units match ``thermal.py``: ft, degF, hr, lbm/hr, Btu. Functions broadcast over
numpy arrays (depth and/or time).

VALIDATION STATUS (App 7-D worked example)
---------------------------------------------------------------------
The worked example pins the *combined* relaxation constants
(``psi/L_R = 76.1977``, ``L_R = 0.0001834`` 1/ft, shut-in decay coefficient
1.9195) and the surface temperatures (T_fwh = 40 degF, T_es = 70 degF) -- but it
does NOT publish the granular inputs (k_e, c_p, the tubular heat-storage factor
C_T, the injection rate w) that those constants are built from. So the test
validates the **closed-form temperature solutions** evaluated with the book's
anchored constants -- exactly as the Ch 6 / Sagar et al. (1991) validation case anchors U_to = 9.79
when its annulus properties are withheld (see ``wellbore._compute_U_to``).

``psi_injection`` IS pinned by the example: with water (c_p = 1.0) and negligible
kinetic/J-T term, Eq 7-D-5 gives psi = 0.013975 degF/ft, so psi/L_R = 76.199 vs
the book's 76.1977 (5 significant figures). ``injection_time_constant`` (Eq
7-D-3) is a faithful transcription whose from-scratch output is NOT pinned -- it
needs w, the fluid mass per depth m, and the tubular heat-storage factor C_T,
none of which the example publishes.

NOT IMPLEMENTED IN THIS MODULE
-------------------------------------------------------------------------------
  - water density-from-(p, T) correlations and the injection BHP-from-WHP
    pressure traverse (Eqs 7-D-19..22). The c_w / beta polynomial multipliers
    render ambiguously at appendix resolution (c_w x 1e-5 vs 1e-6 -- the latter
    matches physical water compressibility ~3e-6 1/psi); they belong with the pressure traverse,
    not this thermal module.
  - the tubular heat-storage factor C_T from completion geometry (Eq 7-D-12) and
    the alternative relaxation distance L_R' (Eq 7-D-11). Only needed when
    computing ``a`` / the shut-in coefficient from scratch; the worked example anchors them.
"""

from __future__ import annotations

import numpy as np

from das.physics import thermal

# ---------------------------------------------------------------------------
# Lumped-constant transcription helpers (Eqs 7-D-3, 7-D-5)
# ---------------------------------------------------------------------------

def psi_injection(g_G, alpha, cp, phi=0.0):
    """Injection source term psi [degF/ft], Hasan-Kabir Eq 7-D-5.

        psi = g_G sin(alpha) + phi - sin(alpha) / (c_p J)

    The gravitational/geothermal source driving the injection relaxation, where
    ``phi`` carries the kinetic + Joule-Thomson contributions (Eq 7-D-4) -- small
    for single-phase liquid injection but not forced to zero.

    Eq 7-D-5 (injection) and Eq 6.29 (production) are the same psi, so this
    delegates to :func:`thermal.psi`; the production solver and the injection
    model share one implementation and cannot diverge.

    Parameters
    ----------
    g_G : array_like
        Geothermal gradient, degF/ft.
    alpha : array_like
        Inclination from horizontal, radians (pi/2 = vertical).
    cp : array_like
        Injected-fluid heat capacity, Btu/(lbm degF).
    phi : array_like, optional
        Kinetic + Joule-Thomson source (Eq 7-D-4), degF/ft. Default 0.
    """
    return thermal.psi(g_G, alpha, cp, phi)


def injection_time_constant(w, L_R, m, C_T):
    """Injection time constant ``a`` [1/hr], Hasan-Kabir Eq 7-D-3.

        a = w c_p L_R / ( m c_p (1 + C_T) ) = w L_R / ( m (1 + C_T) )

    (c_p cancels.) ``a`` sets how fast the transient injection profile approaches
    its steady-state limit: the ``1 - e^(-a t)`` factor in Eq 7-D-6. The tubular
    heat-storage factor C_T (Eq 7-D-12) lengthens the time constant relative to a
    fluid-only system by spreading each degree of fluid-temperature change over
    the metal/cement mass as well.

    Parameters
    ----------
    w : array_like
        Injection mass flow rate, lbm/hr.
    L_R : array_like
        Relaxation parameter, 1/ft (Eq 6.20).
    m : array_like
        Fluid mass per unit depth, lbm/ft.
    C_T : array_like
        Tubular heat-storage factor, dimensionless (Eq 7-D-12).
    """
    w, L_R, m, C_T = (np.asarray(x, dtype=float) for x in (w, L_R, m, C_T))
    return w * L_R / (m * (1.0 + C_T))


# ---------------------------------------------------------------------------
# Injection fluid temperature (Eqs 7-D-6, 7-D-7)
# ---------------------------------------------------------------------------

def injection_temperature(z, t, T_ei, T_fwh, T_ewh, L_R, psi_over_L_R, a):
    """Transient injection fluid temperature T_f(z, t), Hasan-Kabir Eq 7-D-6.

        T_f = T_ei
              - (psi/L_R) (1 - e^(-z L_R)) (1 - e^(-a t))
              + (T_fwh - T_ewh) e^(-z L_R) (1 - e^(-a t))

    Constant-L_R solution with initial condition T_f = T_ei at t = 0 (the
    wellbore starts at the undisturbed formation temperature; the injected fluid
    progressively cools it as injection proceeds). At t = 0 both transient terms
    vanish and T_f = T_ei; as t -> inf this recovers the steady-state injection
    profile ``steady_injection_temperature`` (Eq 7-D-7).

    Parameters
    ----------
    z : array_like
        Depth from surface, ft.
    t : array_like
        Injection time, hr.
    T_ei : array_like
        Undisturbed formation temperature at depth z, degF (= T_es + g_G z).
    T_fwh : array_like
        Injected-fluid temperature at the wellhead, degF.
    T_ewh : array_like
        Undisturbed formation temperature at the surface (T_es), degF.
    L_R : array_like
        Relaxation parameter, 1/ft.
    psi_over_L_R : array_like
        Source-to-relaxation ratio psi / L_R, degF (the book's anchored 76.1977).
    a : array_like
        Injection time constant, 1/hr (Eq 7-D-3).
    """
    z, t, T_ei, T_fwh, T_ewh, L_R, psi_over_L_R, a = (
        np.asarray(x, dtype=float)
        for x in (z, t, T_ei, T_fwh, T_ewh, L_R, psi_over_L_R, a)
    )
    depth_decay = np.exp(-z * L_R)
    time_rise = 1.0 - np.exp(-a * t)
    return (
        T_ei
        - psi_over_L_R * (1.0 - depth_decay) * time_rise
        + (T_fwh - T_ewh) * depth_decay * time_rise
    )


def steady_injection_temperature(z, T_ei, T_fwh, T_ewh, L_R, psi_over_L_R):
    """Steady-state injection fluid temperature T_fo(z), Hasan-Kabir Eq 7-D-7.

        T_fo = T_ei - (psi/L_R)(1 - e^(-z L_R)) + (T_fwh - T_ewh) e^(-z L_R)

    The t -> inf limit of Eq 7-D-6, and the initial profile for the shut-in
    relaxation. At the wellhead (z = 0) it returns T_fwh (the injected-fluid
    temperature); deep in the well the (psi/L_R) term sets how far the cold fluid
    trails below the formation. This is Eq 7-D-17 in the worked example, with
    psi/L_R = 76.1977 and L_R = 0.0001834.

    Parameters as in :func:`injection_temperature` (time-independent).
    """
    z, T_ei, T_fwh, T_ewh, L_R, psi_over_L_R = (
        np.asarray(x, dtype=float) for x in (z, T_ei, T_fwh, T_ewh, L_R, psi_over_L_R)
    )
    depth_decay = np.exp(-z * L_R)
    return T_ei - psi_over_L_R * (1.0 - depth_decay) + (T_fwh - T_ewh) * depth_decay


# ---------------------------------------------------------------------------
# Shut-in (falloff) fluid temperature (Eq 7-D-16)
# ---------------------------------------------------------------------------

def shut_in_temperature(z, t_si, T_ei, T_fo, decay_coeff, diffusivity, r_wb):
    """Shut-in fluid temperature T_f(z, t_si), Hasan-Kabir Eq 7-D-16.

        T_f = T_ei + (T_fo - T_ei) exp(-decay_coeff sqrt(t_D)),
        t_D = diffusivity * t_si / r_wb^2

    After injection stops (w = 0) the convective term drops out and the fluid
    relaxes from its end-of-injection profile ``T_fo`` back toward the formation
    temperature ``T_ei``, with a decay set by tubular heat capacity and formation
    conduction. At t_si = 0 it returns T_fo; as t_si -> inf it returns T_ei. The
    decay uses the early-time dimensionless temperature (Eq 7-D-14), so it is
    accurate for the t_D < 1.5 falloff window typical of shut-in.

    ``decay_coeff`` is the book's lumped coefficient on sqrt(t_D) (1.9195 in the
    worked example, Eq 7-D-18). It bundles k_e, c_p, r_wb, the diffusivity, and
    the tubular heat-storage factor C_T; because the worked example anchors it
    directly (those granular inputs are withheld), it is taken as a given here
    rather than recomputed -- consistent with the U_to anchoring in the Ch 6
    validation case.

    Parameters
    ----------
    z : array_like
        Depth from surface, ft (used only to align T_ei / T_fo; not in the kernel).
    t_si : array_like
        Shut-in (falloff) time since injection stopped, hr.
    T_ei : array_like
        Undisturbed formation temperature at depth z, degF.
    T_fo : array_like
        End-of-injection fluid temperature at depth z, degF (Eq 7-D-7).
    decay_coeff : array_like
        Lumped decay coefficient on sqrt(t_D), 1/sqrt-dimensionless (Eq 7-D-18).
    diffusivity : array_like
        Formation thermal diffusivity, ft^2/hr.
    r_wb : array_like
        Wellbore radius, ft.
    """
    t_si, T_ei, T_fo, decay_coeff, diffusivity, r_wb = (
        np.asarray(x, dtype=float)
        for x in (t_si, T_ei, T_fo, decay_coeff, diffusivity, r_wb)
    )
    t_D = diffusivity * t_si / r_wb**2
    return T_ei + (T_fo - T_ei) * np.exp(-decay_coeff * np.sqrt(t_D))
