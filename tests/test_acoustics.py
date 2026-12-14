"""Tests for das.physics.acoustics -- mixture acoustics.

References are physical limits and textbook constants (there is no published
worked example for the Korteweg term):

* Wood's air-water minimum: c_m bottoms out near 23.5 m/s at ~50% void -- the
  classic result that a two-phase mixture is acoustically far slower than either
  pure phase (Wood 1930; reproduced in every multiphase-acoustics text).
* Korteweg water-hammer: water in a thin-walled steel pipe (D/h = 100) gives a
  tube-wave speed ~1000 m/s, below the ~1440 m/s open-water value.

Both checks are run in SI (Wood is unit-agnostic; Korteweg with g_c = 1) so the
reference numbers are the familiar metric ones; the field-unit path is checked
separately on the FE 3.1 / Sagar wellbore solutions.
"""

import numpy as np
import pytest

from das.physics import acoustics
from das.physics import wellbore as wb
from das.io.wellcase import load_named_case

# Field Example 3.1 wellhead in-situ state (from test_gradient.py).
FE31 = dict(f_g=0.457, rho_g=2.17, rho_L=55.042, v_sg=2.784, v_sL=1.601)


# ---------------------------------------------------------------------------
# Wood's equation -- mixture sound speed
# ---------------------------------------------------------------------------

def test_wood_pure_liquid_recovers_liquid_speed():
    assert acoustics.wood_sound_speed(0.0, 2.0, 55.0, 1400.0, 4200.0) == pytest.approx(4200.0)


def test_wood_pure_gas_recovers_gas_speed():
    assert acoustics.wood_sound_speed(1.0, 2.0, 55.0, 1400.0, 4200.0) == pytest.approx(1400.0)


def test_wood_air_water_minimum_si():
    # rho in kg/m^3, c in m/s -> c_m in m/s (Wood carries no g_c).
    c_m = acoustics.wood_sound_speed(f_g=0.5, rho_g=1.2, rho_L=1000.0, c_g=340.0, c_L=1480.0)
    assert c_m == pytest.approx(23.5, abs=0.5)


def test_wood_mixture_slower_than_both_phases():
    # The defining feature: at intermediate void the mixture is slower than the
    # slower pure phase. Field-unit two-phase wellhead (FE 3.1 holdup).
    c_g, c_L = 1400.0, 4200.0
    c_m = acoustics.wood_sound_speed(FE31["f_g"], FE31["rho_g"], FE31["rho_L"], c_g, c_L)
    assert c_m < c_g
    assert c_m < c_L
    assert 400.0 < c_m < 700.0   # ~548 ft/s for this case


def test_wood_broadcasts_over_holdup():
    fg = np.linspace(0.0, 1.0, 11)
    c_m = acoustics.wood_sound_speed(fg, 2.0, 55.0, 1400.0, 4200.0)
    assert c_m.shape == fg.shape
    # endpoints pinned to the pure-phase speeds
    assert c_m[0] == pytest.approx(4200.0)
    assert c_m[-1] == pytest.approx(1400.0)
    # interior dips below both -> the global min is strictly inside
    assert c_m.min() < min(1400.0, 4200.0)
    assert 0 < np.argmin(c_m) < len(c_m) - 1


# ---------------------------------------------------------------------------
# Korteweg / tube-wave correction
# ---------------------------------------------------------------------------

def test_korteweg_rigid_pipe_recovers_cm():
    # E -> very large: wall does not breathe, c_t -> c_m.
    c_t = acoustics.korteweg_sound_speed(
        c_m=1480.0, rho_m=1000.0, diameter=0.5, wall_thickness=0.005,
        youngs_modulus=1e20, g_c=1.0,
    )
    assert c_t == pytest.approx(1480.0, rel=1e-6)


def test_korteweg_compliant_wall_slows_wave():
    c_m = 1480.0
    c_t = acoustics.korteweg_sound_speed(
        c_m=c_m, rho_m=1000.0, diameter=0.5, wall_thickness=0.005,
        youngs_modulus=2e11, g_c=1.0,
    )
    assert c_t < c_m


def test_korteweg_water_hammer_si_reference():
    # Water in a steel pipe, D/h = 100: classic water-hammer wave speed ~1000 m/s.
    c_t = acoustics.korteweg_sound_speed(
        c_m=1440.0, rho_m=1000.0, diameter=0.5, wall_thickness=0.005,
        youngs_modulus=2e11, g_c=1.0,
    )
    assert c_t == pytest.approx(1009.0, abs=5.0)


def test_korteweg_stiffer_wall_gives_faster_wave():
    args = dict(c_m=1480.0, rho_m=1000.0, diameter=0.5, wall_thickness=0.005, g_c=1.0)
    soft = acoustics.korteweg_sound_speed(youngs_modulus=1e11, **args)
    stiff = acoustics.korteweg_sound_speed(youngs_modulus=4e11, **args)
    assert stiff > soft


# ---------------------------------------------------------------------------
# Advection velocity: bulk volumetric flux j (default) + center-of-mass (alt)
# ---------------------------------------------------------------------------

def test_volumetric_flux_is_superficial_sum():
    # j = v_sg + v_sL -- the kinematic convection velocity, default advection.
    j = acoustics.volumetric_flux(v_sg=2.784, v_sL=1.601)
    assert j == pytest.approx(4.385)


def test_volumetric_flux_broadcasts():
    j = acoustics.volumetric_flux(np.array([1.0, 2.0]), np.array([0.5, 1.5]))
    assert np.all(j == pytest.approx([1.5, 3.5]))


def test_volumetric_flux_exceeds_barycentric_when_gas_light():
    # Light fast gas: j (volume) > v_cm (mass-weighted), the FE 3.1 contrast.
    j = acoustics.volumetric_flux(FE31["v_sg"], FE31["v_sL"])
    v_cm = acoustics.center_of_mass_velocity(
        FE31["rho_g"], FE31["rho_L"], FE31["v_sg"], FE31["v_sL"], FE31["f_g"]
    )
    assert j > v_cm


def test_vcm_reduces_to_noslip_sum_when_densities_equal():
    # rho_g == rho_L -> mass weighting == volume weighting -> v_cm = v_sg + v_sL.
    v_cm = acoustics.center_of_mass_velocity(
        rho_g=40.0, rho_L=40.0, v_sg=3.0, v_sL=2.0, f_g=0.3
    )
    assert v_cm == pytest.approx(5.0)


def test_vcm_below_noslip_sum_when_gas_is_light_and_fast():
    # FE 3.1: light fast gas carries little momentum, so the barycentric velocity
    # sits well below the no-slip sum.
    v_m = FE31["v_sg"] + FE31["v_sL"]
    v_cm = acoustics.center_of_mass_velocity(
        FE31["rho_g"], FE31["rho_L"], FE31["v_sg"], FE31["v_sL"], FE31["f_g"]
    )
    assert v_cm < v_m
    assert v_cm == pytest.approx(3.05, abs=0.05)   # vs v_m = 4.385


def test_vcm_equals_mass_flux_over_rho_m():
    rho_g, rho_L, v_sg, v_sL, f_g = 2.17, 55.042, 2.784, 1.601, 0.457
    rho_m = rho_g * f_g + rho_L * (1.0 - f_g)
    expected = (rho_g * v_sg + rho_L * v_sL) / rho_m
    v_cm = acoustics.center_of_mass_velocity(rho_g, rho_L, v_sg, v_sL, f_g)
    assert v_cm == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Advected wave speeds v+/-
# ---------------------------------------------------------------------------

def test_advected_wave_speeds_basic():
    w = acoustics.advected_wave_speeds(j=3.0, c_t=500.0)
    assert w["c_plus"] == pytest.approx(503.0)
    assert w["c_minus"] == pytest.approx(-497.0)


def test_advected_wave_minus_sign_flip_not_clamped():
    # Mach > 1 (gas-rich Wood collapse): upstream wave swept downstream, c_minus > 0.
    w = acoustics.advected_wave_speeds(j=100.0, c_t=60.0)
    assert w["c_minus"] == pytest.approx(40.0)
    assert w["c_minus"] > 0


# ---------------------------------------------------------------------------
# Phase sound-speed leaves
# ---------------------------------------------------------------------------

def test_gas_sound_speed_methane_reference():
    # Lean natural gas (gamma_g = 0.55) at 60 degF ~ 1450 ft/s (~440 m/s).
    c_g = acoustics.sound_speed_ideal_gas(T_degF=60.0, gamma_g=0.55, k=1.3, Z=1.0)
    assert c_g == pytest.approx(1453.0, abs=30.0)


def test_gas_sound_speed_increases_with_temperature():
    cold = acoustics.sound_speed_ideal_gas(60.0, 0.65)
    hot = acoustics.sound_speed_ideal_gas(250.0, 0.65)
    assert hot > cold


def test_liquid_sound_speed_from_bulk_modulus_roundtrips():
    K, rho = 3.0e7, 55.0   # lbf/ft^2 (~1.4 GPa crude bulk modulus), lbm/ft^3
    c_L = acoustics.sound_speed_liquid(K, rho)
    assert c_L == pytest.approx(np.sqrt(K * acoustics.G_C / rho))
    assert 3000.0 < c_L < 6000.0   # physical crude-liquid range, ft/s


def test_tubing_wall_from_completion():
    c = wb.Completion.from_inches(d_ti=2.99, d_to=3.5, d_ci=6.0, d_co=6.6, d_wb=8.5)
    d, h = acoustics.tubing_wall(c)
    assert d == pytest.approx(2.99 / 12.0)
    assert h == pytest.approx(0.5 * (3.5 - 2.99) / 12.0)


# ---------------------------------------------------------------------------
# Flow model -> acoustic model bridge: sound_speed_profile on a solved wellbore
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sagar_profile():
    case = load_named_case("sagar1991")
    sol = wb.solve(case)
    prof = acoustics.sound_speed_profile(sol, case.fluids, case.completion)
    return sol, prof


def test_profile_shapes_match_solution(sagar_profile):
    sol, prof = sagar_profile
    n = sol.md.shape[0]
    for arr in (prof.md, prof.c_g, prof.c_m, prof.c_t, prof.j,
                prof.c_plus, prof.c_minus, prof.mach):
        assert arr.shape == (n,)


def test_profile_tube_wave_at_or_below_mixture_speed(sagar_profile):
    _, prof = sagar_profile
    # Pipe compliance can only slow the wave: c_t <= c_m everywhere.
    assert np.all(prof.c_t <= prof.c_m + 1e-9)


def test_profile_speeds_positive_and_finite(sagar_profile):
    _, prof = sagar_profile
    for arr in (prof.c_g, prof.c_m, prof.c_t):
        assert np.all(np.isfinite(arr))
        assert np.all(arr > 0)


def test_profile_wave_ordering_and_advection(sagar_profile):
    sol, prof = sagar_profile
    # c_plus > c_minus by 2*c_t.
    assert np.all(prof.c_plus - prof.c_minus == pytest.approx(2.0 * prof.c_t))
    # Default advection is the kinematic bulk volumetric flux j = v_sg + v_sL,
    # signed along MD: a producer flows toward the wellhead, so it is negative.
    expected = -acoustics.volumetric_flux(sol.v_sg, sol.v_sL)
    assert np.all(prof.j == pytest.approx(expected))
    # Producer: the up-going wave runs with the flow and is the faster arm.
    assert np.all(np.abs(prof.c_minus) >= np.abs(prof.c_plus))


def test_profile_barycentric_advection_opt_in(sagar_profile):
    sol, _ = sagar_profile
    case = load_named_case("sagar1991")
    prof_bary = acoustics.sound_speed_profile(
        sol, case.fluids, case.completion, advection="barycentric"
    )
    expected = acoustics.center_of_mass_velocity(
        sol.rho_g, sol.rho_L, sol.v_sg, sol.v_sL, sol.f_g
    )
    assert np.all(prof_bary.j == pytest.approx(-expected))
    # Barycentric sits below the volumetric flux (in magnitude) wherever gas is lighter.
    assert np.all(np.abs(prof_bary.j) <= acoustics.volumetric_flux(sol.v_sg, sol.v_sL) + 1e-9)


def test_profile_invalid_advection_raises(sagar_profile):
    sol, _ = sagar_profile
    case = load_named_case("sagar1991")
    with pytest.raises(ValueError):
        acoustics.sound_speed_profile(
            sol, case.fluids, case.completion, advection="bogus"
        )


def test_profile_subsonic_in_validity_envelope(sagar_profile):
    _, prof = sagar_profile
    # A normal production well is deeply subsonic; the v+/- picture holds.
    assert np.all(prof.mach < 0.1)


# ---------------------------------------------------------------------------
# Batzle-Wang (1992) live-oil & water sound-speed leaves
# ---------------------------------------------------------------------------

def test_oil_sound_speed_dead_reference():
    # api=23, 120 degF, 520 psia, no dissolved gas: Batzle-Wang dead oil ~4440 ft/s
    # (~1354 m/s), in the same ballpark as the old DEFAULT_OIL_SOUND_SPEED constant.
    c = float(acoustics.sound_speed_oil_live(520.0, 120.0, api=23.0, gamma_g=0.8, rs=0.0))
    assert c == pytest.approx(4444.0, abs=60.0)
    assert 3000.0 < c < 6000.0


def test_oil_sound_speed_drops_with_dissolved_gas():
    # Dissolved gas makes oil more compressible -> c_L falls monotonically with rs.
    rs = np.array([0.0, 100.0, 250.0, 450.0])
    c = acoustics.sound_speed_oil_live(520.0, 120.0, api=23.0, gamma_g=0.8, rs=rs)
    assert np.all(np.diff(c) < 0.0)
    # The live (saturated) oil is well below the dead-oil reference -- the bias the
    # blend removes is tens of percent at full GOR.
    assert c[-1] < 0.90 * c[0]


def test_water_sound_speed_reference():
    # Pure water at 20 degC (68 degF), ~1 atm: Batzle-Wang ~1482 m/s = 4862 ft/s.
    c = float(acoustics.sound_speed_water(14.7, 68.0))
    assert c == pytest.approx(4862.0, abs=20.0)
    assert c / acoustics.M_PER_S_TO_FT_PER_S == pytest.approx(1482.0, abs=6.0)


def test_water_sound_speed_brine_exceeds_pure():
    pure = float(acoustics.sound_speed_water(14.7, 68.0, salinity_ppm=0.0))
    brine = float(acoustics.sound_speed_water(14.7, 68.0, salinity_ppm=35000.0))
    assert brine > pure


def test_phase_sound_speeds_broadcast():
    p = np.array([500.0, 2000.0])
    T = np.array([120.0, 180.0])
    assert acoustics.sound_speed_oil_live(p, T, 23.0, 0.8, rs=np.array([200.0, 400.0])).shape == (2,)
    assert acoustics.sound_speed_water(p, T).shape == (2,)


# ---------------------------------------------------------------------------
# Real-gas c_g + live-oil/water Wood-blended c_L as sound_speed_profile defaults
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fe31_solution():
    case = load_named_case("fe31")
    return case, wb.solve(case)


def test_profile_realgas_cg_below_ideal(sagar_profile):
    # Default real-gas Z (< 1 at wellbore pressure) lowers c_g vs the ideal-gas
    # form; ideal over-predicts the gas sound speed Wood then amplifies.
    sol, prof_real = sagar_profile
    case = load_named_case("sagar1991")
    prof_ideal = acoustics.sound_speed_profile(sol, case.fluids, case.completion, Z=1.0)
    assert np.all(prof_real.c_g < prof_ideal.c_g)


def test_profile_liquid_blend_water_dominated(fe31_solution):
    # Sagar makes ~90% water -> the blended liquid sound speed is pulled toward
    # water (~5000 ft/s), well ABOVE the dead-oil constant: dead-oil under-predicts.
    case = load_named_case("sagar1991")
    sol = wb.solve(case)
    c_oil = acoustics.sound_speed_oil_live(sol.p, sol.T_f, case.fluids.api, case.fluids.gamma_g, rs=sol.R_s)
    c_water = acoustics.sound_speed_water(sol.p, sol.T_f)
    c_L = acoustics.wood_sound_speed(sol.f_oil, sol.rho_o, case.fluids.gamma_w * 62.4, c_oil, c_water)
    assert np.all(sol.f_oil < 0.2)                       # water-dominated liquid
    assert np.all(c_L > acoustics.DEFAULT_OIL_SOUND_SPEED)  # above dead-oil 4200
    assert np.all(c_L < c_water)                          # but below pure water


def test_profile_liquid_blend_below_deadoil_for_gassy_oil(fe31_solution):
    # FE 3.1 is dry oil (f_oil = 1) with dissolved gas -> the live-oil blend sits
    # BELOW the dead-oil reference at the same conditions (gas softens the oil).
    case, sol = fe31_solution
    assert np.all(sol.f_oil == pytest.approx(1.0))
    c_live = acoustics.sound_speed_oil_live(sol.p, sol.T_f, case.fluids.api, case.fluids.gamma_g, rs=sol.R_s)
    c_dead = acoustics.sound_speed_oil_live(sol.p, sol.T_f, case.fluids.api, case.fluids.gamma_g, rs=0.0)
    assert np.all(c_live < c_dead)


def test_profile_cL_scalar_override_path(fe31_solution):
    # Passing an explicit c_L reproduces the old constant-liquid Wood mixture and
    # overrides the Batzle-Wang blend.
    case, sol = fe31_solution
    prof_override = acoustics.sound_speed_profile(sol, case.fluids, case.completion, c_L=4200.0)
    c_g = acoustics.sound_speed_ideal_gas(
        sol.T_f, case.fluids.gamma_g, Z=acoustics.pvt.z_factor_dak(sol.p, sol.T_f, case.fluids.gamma_g)
    )
    expected_c_m = acoustics.wood_sound_speed(sol.f_g, sol.rho_g, sol.rho_L, c_g, 4200.0)
    assert np.all(prof_override.c_m == pytest.approx(expected_c_m))


def test_profile_injection_liquid_is_water():
    # Single-phase injection (f_oil = 0, R_s = 0): the liquid sound speed reduces
    # to pure water, and with f_g = 0 the mixture speed equals it.
    case = wb.WellboreCase(
        name="inj", md_total=5000.0, n_segments=50, inclination=np.pi / 2,
        p_wh=1000.0 + wb.ATM_PSI,
        completion=wb.Completion.from_inches(2.99, 3.5, 6.0, 6.625, 8.0),
        fluids=wb.Fluids(api=30.0, gamma_g=0.7, gamma_w=1.0, mu_water=0.5),
        rates=wb.Rates(q_oil=0.0, q_water=5000.0, q_gas=0.0),
        thermal=wb.ThermalProps(
            T_es=70.0, T_bottomhole=170.0, production_time=240.0,
            k_e=1.4, diffusivity=0.04, cp=1.0, U_to=2.0, T_injection=60.0,
        ),
        well_type="injection",
    )
    sol = wb.solve(case)
    assert np.all(sol.f_oil == 0.0) and np.all(sol.R_s == 0.0)
    prof = acoustics.sound_speed_profile(sol, case.fluids, case.completion)
    c_water = acoustics.sound_speed_water(sol.p, sol.T_f)
    assert np.all(prof.c_m == pytest.approx(c_water))
