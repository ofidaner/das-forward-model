"""Tests for src/das/physics/thermal.py.

Sanity checks (limits, monotonicity, sign conventions) plus leaf reference
values derivable from Hasan & Kabir (2018) 2nd ed Chapter 6 Field Example
(Sagar et al. 1991).

The full Table 6.1 fluid-temperature profile reproduction needs the coupled
PVT + flow-regime + thermal chain, so it is the multi-segment solver's
integration validation case, not a unit test here. These tests validate the thermal
building blocks in isolation.
"""

from __future__ import annotations

import numpy as np
import pytest

from das.physics import thermal

# Field Example geometry (Sagar et al. 1991), radii in ft.
GEOM = dict(
    r_ti=2.875 / 24.0,
    r_to=3.00 / 24.0,
    r_ci=6.46 / 24.0,
    r_co=7.00 / 24.0,
    r_wb=9.00 / 24.0,
)
ANNULUS = dict(k_a=0.2, rho_a=62.0, cp_a=1.0, mu_a=0.5, beta_a=2.0e-4, T_to=100.0)


# ---------------------------------------------------------------------------
# Dimensionless time + formation temperature (Eqs 6.7, 6.10, 6.11)
# ---------------------------------------------------------------------------

def test_dimensionless_time_field_example():
    # diffusivity 0.04 ft^2/hr, t 158 hr, r_wb 0.375 ft -> t_D ~ 44.9.
    t_D = thermal.dimensionless_time(0.04, 158.0, GEOM["r_wb"])
    assert t_D == pytest.approx(44.94, rel=1e-3)


def test_formation_temp_dimensionless_field_example():
    t_D = thermal.dimensionless_time(0.04, 158.0, GEOM["r_wb"])
    T_D = thermal.formation_temp_dimensionless(t_D)
    assert pytest.approx(2.31, abs=0.02) == T_D


def test_formation_temp_dimensionless_monotonic():
    t_D = np.linspace(0.05, 200.0, 200)
    T_D = thermal.formation_temp_dimensionless(t_D)
    assert np.all(np.diff(T_D) > 0)


def test_formation_temp_matches_asymptote_at_large_tD():
    t_D = np.array([50.0, 100.0, 200.0])
    exact = thermal.formation_temp_dimensionless(t_D)
    asym = thermal.formation_temp_dimensionless_asymptote(t_D)
    assert np.allclose(exact, asym, rtol=0.01)


# ---------------------------------------------------------------------------
# Grashof / natural convection h_a (Eqs 6-A-22, 6-A-23)
# ---------------------------------------------------------------------------

def test_grashof_zero_at_zero_delta_T():
    Gr = thermal.grashof_number(
        GEOM["r_ci"], GEOM["r_to"], ANNULUS["rho_a"], ANNULUS["beta_a"],
        ANNULUS["mu_a"], delta_T=0.0,
    )
    assert Gr == pytest.approx(0.0, abs=1e-12)


def test_grashof_increases_with_delta_T():
    dT = np.linspace(0.5, 20.0, 20)
    Gr = thermal.grashof_number(
        GEOM["r_ci"], GEOM["r_to"], ANNULUS["rho_a"], ANNULUS["beta_a"],
        ANNULUS["mu_a"], dT,
    )
    assert np.all(np.diff(Gr) > 0)


def test_h_a_positive_and_increases_with_delta_T():
    dT = np.array([2.0, 5.0, 10.0])
    h_a = thermal.natural_convection_coefficient(
        dT, GEOM["r_ci"], GEOM["r_to"], ANNULUS["k_a"], ANNULUS["rho_a"],
        ANNULUS["cp_a"], ANNULUS["mu_a"], ANNULUS["beta_a"],
    )
    assert np.all(h_a > 0)
    assert np.all(np.diff(h_a) > 0)


def test_h_a_correction_factor_is_full():
    # 2nd-edition convention: full h_a, not the 1st-edition quarter.
    assert thermal.H_A_CORRECTION_FACTOR == 1.0


# ---------------------------------------------------------------------------
# Forced convection h_t (Dittus-Boelter)
# ---------------------------------------------------------------------------

def test_h_t_injection_exceeds_production():
    # Heating exponent n=0.4 vs cooling n=0.3; with Pr>1, n=0.4 gives larger Nu.
    args = dict(d=GEOM["r_ti"] * 2, v=3.0, rho=62.0, mu=0.5, cp=1.0, k=0.35)
    h_inj = thermal.forced_convection_coefficient(**args, heating=True)
    h_prod = thermal.forced_convection_coefficient(**args, heating=False)
    assert h_inj > h_prod


def test_h_t_increases_with_velocity():
    v = np.array([1.0, 3.0, 6.0])
    h_t = thermal.forced_convection_coefficient(
        d=GEOM["r_ti"] * 2, v=v, rho=62.0, mu=0.5, cp=1.0, k=0.35
    )
    assert np.all(np.diff(h_t) > 0)


# ---------------------------------------------------------------------------
# Overall U_to (Eq 6.17) + annulus dominance + the App 6-A iteration
# ---------------------------------------------------------------------------

def test_U_to_annulus_resistance_dominates():
    # The 1/(h_a+h_r) term should be the largest contributor to 1/U_to.
    h_t, h_a, h_r = 120.0, 5.0, 0.5
    k_t = k_c = 25.0
    k_cem = 4.021
    r = GEOM
    annulus_res = 1.0 / (h_a + h_r)
    tubing_film = r["r_to"] / (r["r_ti"] * h_t)
    tubing_wall = r["r_to"] * np.log(r["r_to"] / r["r_ti"]) / k_t
    casing_wall = r["r_to"] * np.log(r["r_co"] / r["r_ci"]) / k_c
    cement = r["r_to"] * np.log(r["r_wb"] / r["r_co"]) / k_cem
    assert annulus_res > 10 * max(tubing_film, tubing_wall, casing_wall, cement)


def test_U_to_increases_with_h_a():
    r = GEOM
    common = dict(
        r_ti=r["r_ti"], r_to=r["r_to"], r_ci=r["r_ci"], r_co=r["r_co"],
        r_wb=r["r_wb"], h_t=120.0, h_r=0.5, k_t=25.0, k_c=25.0, k_cem=4.021,
    )
    U_low = thermal.overall_heat_transfer_coefficient(h_a=2.0, **common)
    U_high = thermal.overall_heat_transfer_coefficient(h_a=8.0, **common)
    assert U_high > U_low


def test_annulus_delta_T_iteration_converges():
    res = thermal.solve_annulus_delta_T(
        delta_T_total=30.0, geom=GEOM, annulus=ANNULUS,
        h_t=120.0, k_t=25.0, k_c=25.0, k_cem=4.021,
    )
    assert res["converged"]
    assert res["iterations"] < 20
    # The annulus carries only a fraction of the total drop.
    assert 0.0 < res["delta_T_ann"] < 30.0
    assert res["U_to"] > 0.0


# ---------------------------------------------------------------------------
# Relaxation distance L_R (Eq 6.20)
# ---------------------------------------------------------------------------

def test_L_R_positive():
    L_R = thermal.relaxation_distance(
        w=50000.0, cp=0.947, r_to=GEOM["r_to"], U_to=10.0, k_e=1.40, T_D=2.31
    )
    assert L_R > 0


def test_L_R_decreases_with_mass_rate():
    # Higher throughput -> longer thermal relaxation length -> smaller L_R.
    w = np.array([2.0e4, 5.0e4, 1.0e5])
    L_R = thermal.relaxation_distance(
        w=w, cp=0.947, r_to=GEOM["r_to"], U_to=10.0, k_e=1.40, T_D=2.31
    )
    assert np.all(np.diff(L_R) < 0)


def test_L_R_increases_with_U_to():
    U = np.array([5.0, 10.0, 20.0])
    L_R = thermal.relaxation_distance(
        w=50000.0, cp=0.947, r_to=GEOM["r_to"], U_to=U, k_e=1.40, T_D=2.31
    )
    assert np.all(np.diff(L_R) > 0)


# ---------------------------------------------------------------------------
# Fluid temperature relaxation solution (Eq 6.46 family)
# ---------------------------------------------------------------------------

def test_fluid_temperature_inlet_boundary_condition():
    T = thermal.fluid_temperature(
        s=0.0, T_f_in=135.0, T_ei_in=50.0, g_G=0.022, L_R=1e-3
    )
    assert pytest.approx(135.0, abs=1e-9) == T


def test_fluid_temperature_relaxes_toward_formation_lag():
    # Far downstream, T_f trails the formation by the constant offset G/L_R
    # (phi = 0). Check the limiting difference.
    G, L_R = 0.022, 5e-3
    s = 1.0e5  # effectively infinite vs 1/L_R = 200 ft
    T = thermal.fluid_temperature(s=s, T_f_in=135.0, T_ei_in=50.0, g_G=G, L_R=L_R)
    T_ei_s = 50.0 + G * s
    assert (T_ei_s - T) == pytest.approx(G / L_R, rel=1e-6)


def test_fluid_temperature_isothermal_formation_relaxes_to_constant():
    # No gradient, no source: fluid relaxes exponentially to the formation temp.
    T = thermal.fluid_temperature(
        s=2000.0, T_f_in=135.0, T_ei_in=80.0, g_G=0.0, L_R=5e-3
    )
    expected = 80.0 + (135.0 - 80.0) * np.exp(-5e-3 * 2000.0)
    assert pytest.approx(expected, rel=1e-9) == T


def test_fluid_temperature_monotonic_along_path():
    # Clean cold injection: fluid enters cooler than the local formation
    # (70 vs 80 degF) and warms monotonically toward the rising geotherm.
    s = np.linspace(0, 6000, 200)
    T = thermal.fluid_temperature(
        s=s, T_f_in=70.0, T_ei_in=80.0, g_G=0.022, L_R=1e-3
    )
    assert np.all(np.diff(T) > 0)


def test_fluid_temperature_hot_fluid_cools_then_warms():
    # Fluid much hotter than the cold near-surface formation (135 vs 50) first
    # relaxes downward, then follows the geothermal rise -> non-monotonic.
    s = np.linspace(0, 6000, 200)
    T = thermal.fluid_temperature(
        s=s, T_f_in=135.0, T_ei_in=50.0, g_G=0.022, L_R=1e-3
    )
    assert T[0] == pytest.approx(135.0)
    assert np.any(np.diff(T) < 0) and np.any(np.diff(T) > 0)


def test_phi_sagar_field_example():
    # Ch 6 Field Example: w = 2.41 lbm/s -> phi ~ 0.00074 degF/ft.
    phi = thermal.phi_sagar(p_wh=113.0, w=2.41, glr=68.2, api=34.3, gamma_g=1.04, g_G=(108 - 76) / 5355.0)
    assert phi == pytest.approx(0.00074, abs=1e-4)


def test_phi_sagar_zero_above_5_lbm_s():
    assert thermal.phi_sagar(p_wh=300.0, w=8.0, glr=500.0, api=30.0, gamma_g=0.8, g_G=0.01) == 0.0
