"""Two-phase flow-pattern classification and gas holdup for the Hasan-Kabir
forward model.

Implements the unified (generalized, inclination-aware) drift-flux model from
Hasan & Kabir (2018) 2nd edition:
  - Ch 3   (vertical machinery, transitions)
  - Ch 5   (unified kernel + smoothing)
  - Ch 4   (inclination factor)

Design choice: implement the **unified Ch 5 form**, with the inclination angle
``alpha`` (measured from horizontal) appearing throughout. A vertical well is
the special case ``alpha = pi/2``, and deviated or horizontal wells need no
separate code path.

Provenance: every formula here was cross-checked during development against two independent
implementations of the textbook procedure (not distributed). Where the book and a cross-check
differ, the book equation governs.

Units: US field units throughout.

    velocity          ft/s
    diameter          ft
    density           lbm/ft^3
    viscosity         cp
    surface tension   lbm/s^2   (NOT dynes/cm — convert with
                                 surface_tension_to_lbm_s2 first)

The rise-velocity correlations are mechanically consistent in (ft, lbm, s):
gravity enters as an acceleration and no lbf/g_c appears, so surface tension
must be in lbm/s^2. ``pvt.surface_tension_oil_gas`` returns dynes/cm — pass it
through ``surface_tension_to_lbm_s2`` before calling anything here.

Functions accept scalars or numpy arrays via numpy broadcasting.
"""

from __future__ import annotations

import numpy as np

from das.physics.constants import CP_TO_LBM_FT_S, DYNE_CM_TO_LBM_S2
from das.physics.constants import GRAVITY_FT_S2 as G_FT_S2

# G_FT_S2 (gravitational acceleration, ft/s^2) and DYNE_CM_TO_LBM_S2 are the
# shared values from das.physics.constants; the local name G_FT_S2 is kept for
# the module's public API.

# Drift-flux distribution parameter C_o by pattern (upward cocurrent, Table 5.1).
C_O_BUBBLY = 1.2
C_O_SLUG = 1.2
C_O_CHURN = 1.15
C_O_ANNULAR = 1.0

# Flow-pattern integer codes 0/1/2/3/4/5.
PATTERN_LIQUID = 0
PATTERN_BUBBLY = 1
PATTERN_SLUG = 2
PATTERN_DISPERSED_BUBBLY = 3
PATTERN_CHURN = 4
PATTERN_ANNULAR = 5

PATTERN_LABELS = {
    PATTERN_LIQUID: "liquid",
    PATTERN_BUBBLY: "bubbly",
    PATTERN_SLUG: "slug",
    PATTERN_DISPERSED_BUBBLY: "dispersed_bubbly",
    PATTERN_CHURN: "churn",
    PATTERN_ANNULAR: "annular",
}


def surface_tension_to_lbm_s2(sigma_dyne_cm):
    """Convert surface tension from dynes/cm to lbm/s^2 (the unit used here)."""
    return np.asarray(sigma_dyne_cm, dtype=float) * DYNE_CM_TO_LBM_S2


# ---------------------------------------------------------------------------
# Bubble / Taylor-bubble rise velocities
# ---------------------------------------------------------------------------

def harmathy_bubble_rise_velocity(rho_L, rho_g, sigma):
    """Small-bubble terminal rise velocity v_inf [ft/s], Harmathy (1960).

    Hasan-Kabir Eq 3.6:

        v_inf = 1.53 * [ g (rho_L - rho_g) sigma / rho_L^2 ]^(1/4)

    This is the drift velocity for bubbly flow (single small bubbles rising
    through liquid). Independent of pipe diameter and inclination.

    Parameters
    ----------
    rho_L, rho_g : array_like
        Liquid and gas densities, lbm/ft^3.
    sigma : array_like
        Gas/liquid surface tension, lbm/s^2.
    """
    rho_L = np.asarray(rho_L, dtype=float)
    rho_g = np.asarray(rho_g, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    return 1.53 * (G_FT_S2 * (rho_L - rho_g) * sigma / rho_L**2) ** 0.25


def deviation_factor(alpha):
    """Taylor-bubble well-deviation factor F_alpha (Hasan-Kabir Eq 5.3).

        F_alpha = (1 + cos(alpha))^1.2 * sqrt(sin(alpha))

    ``alpha`` is the inclination measured **from horizontal** (radians):
    vertical well -> alpha = pi/2 -> F_alpha = 1; horizontal -> alpha = 0 ->
    F_alpha = 0 (Taylor bubbles cannot form, slip term vanishes). For oil/water
    flow the exponent is 2.0 rather than 1.2; we use the gas/liquid value 1.2.
    """
    alpha = np.asarray(alpha, dtype=float)
    return (1.0 + np.cos(alpha)) ** 1.2 * np.sqrt(np.sin(alpha))


def annulus_factor(d_inner, d_outer):
    """Taylor-bubble annulus factor F_a (Hasan-Kabir Eq 5.4).

        F_a = 1 + 0.286 * (d_inner / d_outer)

    For flow through a tubing-in-casing annulus, where d_inner = tubing OD and
    d_outer = casing ID. The 2nd edition uses 0.286 (1st ed / 2010 paper: 0.29).
    """
    d_inner = np.asarray(d_inner, dtype=float)
    d_outer = np.asarray(d_outer, dtype=float)
    return 1.0 + 0.286 * (d_inner / d_outer)


def taylor_bubble_rise_velocity(d, rho_L, rho_g, alpha=np.pi / 2, d_outer=None):
    """Taylor-bubble rise velocity v_infT [ft/s], generalized (Hasan-Kabir Eq 5.2).

        v_infT = 0.35 * sqrt( g d (rho_L - rho_g) / rho_L ) * F_alpha * F_a

    With F_alpha from Eq 5.3 (deviation) and F_a from Eq 5.4 (annulus). For a
    vertical pipe (alpha = pi/2, no annulus) this collapses to the simple
    Eq 3.8 form ``0.35 sqrt(g d (rho_L - rho_g)/rho_L)``.

    This is the slug-flow drift velocity.
    (Note: 0.345 is the high-N_f/Eo limit
    of the full Eq 3.42 coefficient; we use the rounded 0.35 the book recommends
    by default.)

    Parameters
    ----------
    d : array_like
        Pipe inner diameter (or annulus characteristic diameter), ft.
    rho_L, rho_g : array_like
        Liquid and gas densities, lbm/ft^3.
    alpha : array_like, optional
        Inclination from horizontal, radians. Default pi/2 (vertical).
    d_outer : array_like, optional
        Outer diameter for annular geometry, ft. If given, the annulus factor
        F_a is applied and ``d`` is treated as the inner (tubing OD) diameter.
    """
    d = np.asarray(d, dtype=float)
    rho_L = np.asarray(rho_L, dtype=float)
    rho_g = np.asarray(rho_g, dtype=float)
    base = 0.35 * np.sqrt(G_FT_S2 * d * (rho_L - rho_g) / rho_L)
    v = base * deviation_factor(alpha)
    if d_outer is not None:
        v = v * annulus_factor(d, d_outer)
    return v


def average_rise_velocity(v_sg, v_t, v_inf, v_inf_T):
    """Blended slug rise velocity v_bar [ft/s] (Hasan-Kabir Eq 3.28 / 5.5).

        v_bar = v_inf * (1 - E) + v_inf_T * E,   E = exp(-0.1 v_t / (v_sg - v_t))

    Smooths the bubbly->slug transition: at v_sg -> v_t (from above) the exponent
    -> -inf so E -> 0 and v_bar -> v_inf (recovers bubbly); for v_sg >> v_t,
    E -> 1 and v_bar -> v_inf_T (slug). ``v_inf_T`` should be the
    inclination-corrected Taylor velocity (Eq 5.2). Use this as the drift
    velocity in the slug holdup kernel.

    Defined only for v_sg > v_t (slug side), where the blend E runs 0 -> 1; on
    the bubbly side (v_sg <= v_t) E is clamped to 0 so v_bar = v_inf, the
    continuous limit as v_sg -> v_t from above (same guard as ``co_smoothed``
    -- the sign-flipped exponent otherwise overflows or passes finite E > 1
    garbage to a direction-aware caller).
    """
    v_sg = np.asarray(v_sg, dtype=float)
    v_t = np.asarray(v_t, dtype=float)
    v_inf = np.asarray(v_inf, dtype=float)
    v_inf_T = np.asarray(v_inf_T, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        E = np.exp(-0.1 * v_t / (v_sg - v_t))
    # Clamp the blend to the slug side (see co_smoothed for the reasoning).
    E = np.where(v_sg > v_t, E, 0.0)
    return v_inf * (1.0 - E) + v_inf_T * E


def co_smoothed(v_sg, v_t, C_ob=C_O_BUBBLY, C_os=C_O_SLUG):
    """Distribution parameter C_o smoothed across the bubbly/slug boundary
    (Hasan-Kabir Eq 5.7).

        C_o = C_ob (1 - E) + C_os E,   E = exp(-0.1 v_t / (v_sg - v_t))

    For upward cocurrent flow C_ob = C_os = 1.2, so C_o is identically 1.2 and
    this is a no-op — the smoothing only bites for countercurrent (C_ob = 2.0)
    or downflow (C_os = 1.12). Provided for completeness and for the eventual
    direction-aware solver; the analogous churn (Eq 5.8) and annular (Eq 5.9)
    smoothing reuse the same exponential-blend structure with their own
    threshold velocities.

    Defined only for v_sg > v_t (slug side), where the blend E runs 0 -> 1; on
    the bubbly side (v_sg <= v_t) E is clamped to 0 so C_o = C_ob, the
    continuous limit as v_sg -> v_t from above. C_o is thus finite for every
    input, including the v_sg < v_t and v_sg == v_t cases a direction-aware
    solver would reach.
    """
    v_sg = np.asarray(v_sg, dtype=float)
    v_t = np.asarray(v_t, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        E = np.exp(-0.1 * v_t / (v_sg - v_t))
    # Clamp the blend to the slug side: on the bubbly side (v_sg <= v_t) the
    # exponent flips sign and E overflows / cancels, so force E = 0 (fully
    # bubbly, C_o = C_ob) — the continuous v_sg -> v_t+ limit of the blend.
    E = np.where(v_sg > v_t, E, 0.0)
    return C_ob * (1.0 - E) + C_os * E


# ---------------------------------------------------------------------------
# Transition criteria
# ---------------------------------------------------------------------------

def bubbly_slug_transition_velocity(v_sL, v_inf, alpha=np.pi / 2, C_o=C_O_BUBBLY):
    """Superficial gas velocity v_t at the bubbly->slug boundary [ft/s]
    (Hasan-Kabir Eq 5.6, the inclination-aware generalization of Eq 3.5).

        v_t = (C_o v_sL + v_inf) / (4 - C_o) * sin(alpha)

    With C_o = 1.2 this is (0.4286 v_sL + 0.357 v_inf) sin(alpha); for a vertical
    well (alpha = pi/2) it reduces to the classic Eq 3.5 ``0.429 v_sL + 0.357
    v_inf`` (gas volume fraction 0.25 criterion). If v_sg < v_t the flow is
    bubbly.
    """
    v_sL = np.asarray(v_sL, dtype=float)
    v_inf = np.asarray(v_inf, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    return (C_o * v_sL + v_inf) / (4.0 - C_o) * np.sin(alpha)


def dispersed_bubbly_transition_velocity(d, rho_L, rho_g, sigma, mu_L):
    """Mixture velocity above which dispersed-bubbly flow exists [ft/s].

    Closed-form Hasan-Kabir correlation:

        v_m,DB = ( 4.68 d^0.48 (sigma/rho_L)^0.6
                   [ (rho_L - rho_g) g / sigma ]^0.5
                   [ rho_L / (mu_L * 6.72e-4) ]^0.08 )^(1/1.12)

    This is the explicit form of the book's implicit dispersed-bubbly onset
    criterion (Eq 3.10): above this mixture velocity turbulent shear breaks
    bubbles and bubbly flow persists past f_g = 0.25 (up to 0.52). The factor
    6.72e-4 converts viscosity cp -> lbm/(ft*s).

    Parameters
    ----------
    d : array_like
        Pipe inner diameter, ft.
    rho_L, rho_g : array_like
        Densities, lbm/ft^3.
    sigma : array_like
        Surface tension, lbm/s^2.
    mu_L : array_like
        Liquid viscosity, cp.
    """
    d = np.asarray(d, dtype=float)
    rho_L = np.asarray(rho_L, dtype=float)
    rho_g = np.asarray(rho_g, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    mu_L = np.asarray(mu_L, dtype=float)
    inner = (
        4.68
        * d**0.48
        * (sigma / rho_L) ** 0.6
        * ((rho_L - rho_g) * G_FT_S2 / sigma) ** 0.5
        * (rho_L / (mu_L * CP_TO_LBM_FT_S)) ** 0.08
    )
    return inner ** (1.0 / 1.12)


def churn_annular_transition_velocity(rho_L, rho_g, sigma):
    """Superficial gas velocity at the churn->annular boundary [ft/s]
    (Hasan-Kabir Eq 3.12, Taitel et al. 1980).

        v_gc = 3.1 * [ g sigma (rho_L - rho_g) / rho_g^2 ]^(1/4)

    Above this, gas velocity keeps liquid droplets suspended -> annular.
    """
    rho_L = np.asarray(rho_L, dtype=float)
    rho_g = np.asarray(rho_g, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    return 3.1 * (G_FT_S2 * sigma * (rho_L - rho_g) / rho_g**2) ** 0.25


# ---------------------------------------------------------------------------
# Pattern classification + holdup
# ---------------------------------------------------------------------------

def flow_pattern(v_sL, v_sg, d, rho_L, rho_g, mu_L, sigma, alpha=np.pi / 2):
    """Classify the two-phase flow pattern. Returns integer code(s).

    Implements the book's decision tree (Ch 3 section 3.2.2, generalized in Ch 5
    section 5.1.5), in this branch order:

        0 liquid             v_sg == 0
        5 annular            v_sg > v_gc            (Eq 3.12)
        1 bubbly             v_sg < v_t   and v_m < v_m,DB
        2 slug               v_sg >= v_t  and v_m < v_m,DB
        3 dispersed bubbly   v_sg <= 1.08 v_sL and v_m >= v_m,DB
        4 churn              v_sg >  1.08 v_sL and v_m >= v_m,DB

    where v_t = bubbly->slug threshold (Eq 5.6), v_m,DB = dispersed-bubbly
    mixture-velocity threshold, v_gc = churn->annular threshold, and the
    1.08 v_sL test is the f_g > 0.52 slug->churn criterion (Eq 3.11b).

    Returns a scalar int for scalar inputs, otherwise an int ndarray. Use
    ``PATTERN_LABELS`` to map codes to names.
    """
    v_sL = np.asarray(v_sL, dtype=float)
    v_sg = np.asarray(v_sg, dtype=float)
    v_m = v_sL + v_sg

    v_inf = harmathy_bubble_rise_velocity(rho_L, rho_g, sigma)
    v_t = bubbly_slug_transition_velocity(v_sL, v_inf, alpha)
    v_m_db = dispersed_bubbly_transition_velocity(d, rho_L, rho_g, sigma, mu_L)
    v_gc = churn_annular_transition_velocity(rho_L, rho_g, sigma)

    v_sL_b, v_sg_b, v_m_b, v_t_b, v_db_b, v_gc_b = np.broadcast_arrays(
        v_sL, v_sg, v_m, v_t, v_m_db, v_gc
    )

    conditions = [
        v_sg_b <= 0.0,
        v_sg_b > v_gc_b,
        (v_sg_b < v_t_b) & (v_m_b < v_db_b),
        (v_sg_b >= v_t_b) & (v_m_b < v_db_b),
        (v_sg_b <= 1.08 * v_sL_b) & (v_m_b >= v_db_b),
        (v_sg_b > 1.08 * v_sL_b) & (v_m_b >= v_db_b),
    ]
    choices = [
        PATTERN_LIQUID,
        PATTERN_ANNULAR,
        PATTERN_BUBBLY,
        PATTERN_SLUG,
        PATTERN_DISPERSED_BUBBLY,
        PATTERN_CHURN,
    ]
    code = np.select(conditions, choices, default=PATTERN_SLUG).astype(int)
    if code.ndim == 0:
        return int(code)
    return code


def gas_holdup(v_sL, v_sg, d, rho_L, rho_g, mu_L, sigma, alpha=np.pi / 2):
    """In-situ gas volume fraction f_g (holdup), pattern-dependent (paper Eq. 1
    with the Table 2 per-pattern (C_o, v_d) selections; code v_drift = paper v_d).

    Uses the unified drift-flux kernel f_g = v_sg / (C_o v_m + v_drift) (Eq 5.1),
    with C_o and v_drift selected by the pattern (Table 5.1):

        liquid             f_g = 0
        bubbly / dispersed C_o = 1.2,  v_drift = v_inf (Harmathy)      [Eq 3.21]
        slug               C_o = 1.2,  v_drift = v_bar (blended)       [Eq 3.27/3.28]
        churn              C_o = 1.15, v_drift = v_infT (Taylor)
        annular            C_o = 1.0,  v_drift = 0  (homogeneous)      [Table 5.1]

    Returns f_g as a float for scalar inputs, otherwise an ndarray.
    """
    v_sL = np.asarray(v_sL, dtype=float)
    v_sg = np.asarray(v_sg, dtype=float)
    v_m = v_sL + v_sg

    v_inf = harmathy_bubble_rise_velocity(rho_L, rho_g, sigma)
    v_inf_T = taylor_bubble_rise_velocity(d, rho_L, rho_g, alpha)
    v_t = bubbly_slug_transition_velocity(v_sL, v_inf, alpha)
    v_bar = average_rise_velocity(v_sg, v_t, v_inf, v_inf_T)

    code = flow_pattern(v_sL, v_sg, d, rho_L, rho_g, mu_L, sigma, alpha)
    code = np.asarray(code)

    with np.errstate(divide="ignore", invalid="ignore"):
        fg_bubbly = v_sg / (C_O_BUBBLY * v_m + v_inf)
        fg_slug = v_sg / (C_O_SLUG * v_m + v_bar)
        fg_churn = v_sg / (C_O_CHURN * v_m + v_inf_T)
        fg_annular = np.where(v_m > 0, v_sg / (C_O_ANNULAR * v_m), 0.0)

    # Broadcast all candidates to the common shape before selecting.
    shape = np.broadcast_shapes(
        code.shape,
        np.asarray(fg_bubbly).shape,
        np.asarray(fg_slug).shape,
        np.asarray(fg_churn).shape,
        np.asarray(fg_annular).shape,
    )
    code_b = np.broadcast_to(code, shape)
    fg = np.select(
        [
            code_b == PATTERN_LIQUID,
            (code_b == PATTERN_BUBBLY) | (code_b == PATTERN_DISPERSED_BUBBLY),
            code_b == PATTERN_SLUG,
            code_b == PATTERN_CHURN,
            code_b == PATTERN_ANNULAR,
        ],
        [
            0.0,
            np.broadcast_to(fg_bubbly, shape),
            np.broadcast_to(fg_slug, shape),
            np.broadcast_to(fg_churn, shape),
            np.broadcast_to(fg_annular, shape),
        ],
        default=np.nan,
    )
    fg = np.clip(fg, 0.0, 1.0)
    if fg.ndim == 0:
        return float(fg)
    return fg
