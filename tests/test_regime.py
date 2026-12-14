"""Tests for src/das/physics/regime.py.

Mix of sanity checks (monotonicity, limits, sign/inclination conventions) and a
reference case from Hasan & Kabir (2018) 2nd ed Field Example 3.1 (the 5,151-ft
production well, wellhead flow-pattern determination).

The published worked values are hand-computed and rounded, so reference
assertions are tolerant by design.
"""

from __future__ import annotations

import numpy as np
import pytest

from das.physics import regime

# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------

def test_surface_tension_conversion():
    # 31.6 dynes/cm is the Field Example 3.1 value; book quotes 0.0696 lbm/s^2.
    assert regime.surface_tension_to_lbm_s2(31.6) == pytest.approx(0.0696, abs=1e-3)


# ---------------------------------------------------------------------------
# Harmathy small-bubble rise velocity (Eq 3.6)
# ---------------------------------------------------------------------------

def test_harmathy_vanishes_when_densities_equal():
    v = regime.harmathy_bubble_rise_velocity(rho_L=50.0, rho_g=50.0, sigma=0.07)
    assert v == pytest.approx(0.0, abs=1e-12)


def test_harmathy_increases_with_density_contrast():
    drho = np.linspace(1.0, 50.0, 20)
    v = regime.harmathy_bubble_rise_velocity(rho_L=55.0, rho_g=55.0 - drho, sigma=0.07)
    assert np.all(np.diff(v) > 0)


# ---------------------------------------------------------------------------
# Taylor-bubble rise velocity + inclination/annulus factors (Eqs 5.2-5.4)
# ---------------------------------------------------------------------------

def test_deviation_factor_vertical_is_one():
    assert regime.deviation_factor(np.pi / 2) == pytest.approx(1.0, rel=1e-12)


def test_deviation_factor_horizontal_is_zero():
    # Horizontal: Taylor bubbles cannot form, slip term vanishes.
    assert regime.deviation_factor(0.0) == pytest.approx(0.0, abs=1e-12)


def test_taylor_velocity_vertical_reduces_to_simple_form():
    d, rho_L, rho_g = 0.25, 55.0, 2.0
    expected = 0.35 * np.sqrt(regime.G_FT_S2 * d * (rho_L - rho_g) / rho_L)
    got = regime.taylor_bubble_rise_velocity(d, rho_L, rho_g, alpha=np.pi / 2)
    assert got == pytest.approx(expected, rel=1e-12)


def test_taylor_velocity_zero_when_horizontal():
    v = regime.taylor_bubble_rise_velocity(0.25, 55.0, 2.0, alpha=0.0)
    assert v == pytest.approx(0.0, abs=1e-12)


def test_annulus_factor_increases_rise_velocity():
    v_pipe = regime.taylor_bubble_rise_velocity(0.25, 55.0, 2.0)
    v_ann = regime.taylor_bubble_rise_velocity(0.25, 55.0, 2.0, d_outer=0.5)
    assert v_ann > v_pipe
    assert v_ann == pytest.approx(v_pipe * (1.0 + 0.286 * 0.25 / 0.5), rel=1e-12)


# ---------------------------------------------------------------------------
# Rise-velocity blend + C_o smoothing
# ---------------------------------------------------------------------------

def test_average_rise_velocity_recovers_bubbly_at_transition():
    # As v_sg -> v_t from above, v_bar -> v_inf (bubbly).
    v_t, v_inf, v_inf_T = 0.93, 0.68, 0.97
    v_bar = regime.average_rise_velocity(v_sg=v_t + 1e-6, v_t=v_t, v_inf=v_inf, v_inf_T=v_inf_T)
    assert v_bar == pytest.approx(v_inf, abs=1e-3)


def test_average_rise_velocity_approaches_taylor_far_above():
    v_t, v_inf, v_inf_T = 0.93, 0.68, 0.97
    v_bar = regime.average_rise_velocity(v_sg=100.0, v_t=v_t, v_inf=v_inf, v_inf_T=v_inf_T)
    assert v_bar == pytest.approx(v_inf_T, rel=1e-2)


def test_co_smoothed_is_constant_for_upward_cocurrent():
    # C_ob = C_os = 1.2 -> C_o identically 1.2 regardless of v_sg.
    v_sg = np.linspace(1.0, 10.0, 20)
    C_o = regime.co_smoothed(v_sg, v_t=0.9)
    assert np.allclose(C_o, 1.2)


# Direction-aware coefficients (countercurrent C_ob = 2.0, downflow C_os = 1.12)
# so the blend actually bites and the bubbly-side guard is exercised.
CO_KW = dict(C_ob=2.0, C_os=1.12)


def test_co_smoothed_bubbly_side_is_cob():
    # v_sg < v_t (bubbly): E clamps to 0, so C_o = C_ob, finite (no overflow /
    # catastrophic cancellation from the sign-flipped exponent).
    v_sg = np.linspace(0.0, 0.89, 30)  # all strictly below v_t = 0.9
    C_o = regime.co_smoothed(v_sg, v_t=0.9, **CO_KW)
    assert np.all(np.isfinite(C_o))
    assert np.allclose(C_o, 2.0)


def test_co_smoothed_at_boundary_equals_cob():
    # v_sg == v_t: division by zero in the exponent, but the guard forces the
    # bubbly value C_ob rather than a nan/inf.
    C_o = regime.co_smoothed(0.9, v_t=0.9, **CO_KW)
    assert np.isfinite(C_o)
    assert C_o == pytest.approx(2.0, abs=1e-12)


def test_co_smoothed_continuous_across_boundary():
    # Approaching v_t from below, at, and from above all give C_ob (the blend
    # limit E -> 0), so C_o is continuous through the bubbly/slug boundary.
    v_t = 0.9
    below = regime.co_smoothed(v_t - 1e-9, v_t=v_t, **CO_KW)
    at = regime.co_smoothed(v_t, v_t=v_t, **CO_KW)
    above = regime.co_smoothed(v_t + 1e-9, v_t=v_t, **CO_KW)
    assert below == pytest.approx(at, abs=1e-9)
    assert above == pytest.approx(at, abs=1e-9)
    assert at == pytest.approx(2.0, abs=1e-12)


def test_average_rise_velocity_bubbly_side_is_vinf():
    # Same guard as co_smoothed: for v_sg <= v_t the blend clamps to E = 0,
    # so v_bar = v_inf, finite, continuous with the v_sg -> v_t+ limit.
    v_sg = np.array([0.0, 0.5, 0.89, 0.9])
    v_bar = regime.average_rise_velocity(v_sg, v_t=0.9, v_inf=0.5, v_inf_T=1.4)
    assert np.all(np.isfinite(v_bar))
    assert np.allclose(v_bar, 0.5)


def test_co_smoothed_slug_side_unchanged_bitforbit():
    # On the slug side (v_sg > v_t) the guard must not perturb the original
    # exponential blend: reproduce it directly and require exact equality.
    v_sg = np.linspace(0.91, 20.0, 50)  # all strictly above v_t = 0.9
    v_t = 0.9
    E = np.exp(-0.1 * v_t / (v_sg - v_t))
    expected = CO_KW["C_ob"] * (1.0 - E) + CO_KW["C_os"] * E
    got = regime.co_smoothed(v_sg, v_t=v_t, **CO_KW)
    assert np.array_equal(got, expected)


# ---------------------------------------------------------------------------
# Transition velocities
# ---------------------------------------------------------------------------

def test_bubbly_slug_threshold_vertical_classic_form():
    # Vertical (alpha=pi/2), C_o=1.2: v_t = 0.4286 v_sL + 0.357 v_inf.
    v_sL, v_inf = 1.6, 0.68
    v_t = regime.bubbly_slug_transition_velocity(v_sL, v_inf, alpha=np.pi / 2)
    assert v_t == pytest.approx(1.2 / 2.8 * v_sL + 1.0 / 2.8 * v_inf, rel=1e-12)


def test_bubbly_slug_threshold_scales_with_sin_alpha():
    v_vert = regime.bubbly_slug_transition_velocity(1.6, 0.68, alpha=np.pi / 2)
    v_45 = regime.bubbly_slug_transition_velocity(1.6, 0.68, alpha=np.pi / 4)
    assert v_45 == pytest.approx(v_vert * np.sin(np.pi / 4), rel=1e-12)


# ---------------------------------------------------------------------------
# Pattern classification — qualitative behavior
# ---------------------------------------------------------------------------

def test_pattern_liquid_when_no_gas():
    code = regime.flow_pattern(
        v_sL=2.0, v_sg=0.0, d=0.25, rho_L=55.0, rho_g=2.0, mu_L=10.0, sigma=0.07
    )
    assert code == regime.PATTERN_LIQUID


def test_pattern_progression_with_increasing_gas_rate():
    # Sweeping v_sg upward should move bubbly -> ... -> annular (codes non-decreasing
    # in the dominant sense; final state is annular at very high v_sg).
    v_sg = np.array([0.5, 2.0, 8.0, 40.0])
    codes = regime.flow_pattern(
        v_sL=1.5, v_sg=v_sg, d=0.25, rho_L=55.0, rho_g=2.0, mu_L=10.0, sigma=0.07
    )
    assert codes[0] == regime.PATTERN_BUBBLY
    assert codes[-1] == regime.PATTERN_ANNULAR
    # The very-high-gas case must exceed the churn->annular threshold.
    v_gc = regime.churn_annular_transition_velocity(55.0, 2.0, 0.07)
    assert v_sg[-1] > v_gc


def test_pattern_array_matches_elementwise_scalar():
    v_sg = np.array([0.5, 2.0, 8.0, 40.0])
    arr = regime.flow_pattern(1.5, v_sg, 0.25, 55.0, 2.0, 10.0, 0.07)
    scal = [
        regime.flow_pattern(1.5, float(g), 0.25, 55.0, 2.0, 10.0, 0.07) for g in v_sg
    ]
    assert list(arr) == scal


# ---------------------------------------------------------------------------
# Holdup limits
# ---------------------------------------------------------------------------

def test_holdup_zero_without_gas():
    fg = regime.gas_holdup(2.0, 0.0, 0.25, 55.0, 2.0, 10.0, 0.07)
    assert fg == pytest.approx(0.0, abs=1e-12)


def test_holdup_annular_is_homogeneous():
    # Very high gas rate -> annular -> f_g = v_sg / v_m (C_o = 1, no slip).
    v_sL, v_sg = 1.0, 60.0
    fg = regime.gas_holdup(v_sL, v_sg, 0.25, 55.0, 2.0, 10.0, 0.07)
    assert fg == pytest.approx(v_sg / (v_sL + v_sg), rel=1e-9)


def test_holdup_between_zero_and_one():
    v_sg = np.linspace(0.1, 80.0, 50)
    fg = regime.gas_holdup(1.5, v_sg, 0.25, 55.0, 2.0, 10.0, 0.07)
    assert np.all((fg >= 0.0) & (fg <= 1.0))


# ---------------------------------------------------------------------------
# Field Example 3.1 reference (Hasan-Kabir 2018, wellhead)
# ---------------------------------------------------------------------------

# Wellhead inputs (Hasan & Kabir 2018, Field Example 3.1).
FE31 = dict(
    v_sL=1.601,      # ft/s
    v_sg=2.784,      # ft/s
    d=2.99 / 12.0,   # 2.99 in -> ft
    rho_L=55.042,    # lbm/ft^3
    rho_g=2.17,      # lbm/ft^3
    mu_L=13.09,      # cp
    sigma=0.0696,    # lbm/s^2  (31.6 dynes/cm)
)


def test_fe31_harmathy_rise_velocity():
    v_inf = regime.harmathy_bubble_rise_velocity(FE31["rho_L"], FE31["rho_g"], FE31["sigma"])
    assert v_inf == pytest.approx(0.680, abs=0.005)


def test_fe31_taylor_rise_velocity():
    v_inf_T = regime.taylor_bubble_rise_velocity(
        FE31["d"], FE31["rho_L"], FE31["rho_g"], alpha=np.pi / 2
    )
    assert v_inf_T == pytest.approx(0.971, abs=0.005)


def test_fe31_bubbly_slug_threshold():
    v_inf = regime.harmathy_bubble_rise_velocity(FE31["rho_L"], FE31["rho_g"], FE31["sigma"])
    v_t = regime.bubbly_slug_transition_velocity(FE31["v_sL"], v_inf, alpha=np.pi / 2)
    assert v_t == pytest.approx(0.930, abs=0.005)


def test_fe31_annular_threshold():
    v_gc = regime.churn_annular_transition_velocity(
        FE31["rho_L"], FE31["rho_g"], FE31["sigma"]
    )
    assert v_gc == pytest.approx(6.939, abs=0.02)


def test_fe31_pattern_is_slug():
    code = regime.flow_pattern(
        FE31["v_sL"], FE31["v_sg"], FE31["d"], FE31["rho_L"],
        FE31["rho_g"], FE31["mu_L"], FE31["sigma"], alpha=np.pi / 2,
    )
    assert code == regime.PATTERN_SLUG


def test_fe31_gas_holdup():
    # Book reports f_g = 0.457 at the wellhead. f_g is insensitive to the slug
    # drift velocity here (the 1.2 v_m term dominates), so tolerance is loose
    # enough to absorb the book's v_bar ambiguity.
    fg = regime.gas_holdup(
        FE31["v_sL"], FE31["v_sg"], FE31["d"], FE31["rho_L"],
        FE31["rho_g"], FE31["mu_L"], FE31["sigma"], alpha=np.pi / 2,
    )
    assert fg == pytest.approx(0.457, abs=0.02)
