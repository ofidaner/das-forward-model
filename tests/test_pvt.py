"""Tests for src/das/physics/pvt.py.

Mix of sanity checks (monotonicity, limits, sign conventions) and reference
values from published examples in the PVT-correlation literature.

Reference points used here come from worked examples in standard petroleum
engineering texts (e.g. Ahmed, *Reservoir Engineering Handbook*) and from the
original Standing / Dranchuk-Abou-Kassem papers. The values are tolerant by
design (a few percent) because the published reference values themselves
were hand-computed in the 1970s-80s.
"""

from __future__ import annotations

import numpy as np
import pytest

from das.physics import pvt


# ---------------------------------------------------------------------------
# Oil gravity utilities
# ---------------------------------------------------------------------------

def test_specific_gravity_oil_known_values():
    # 10 degAPI = heavy oil, gamma_o = 141.5 / 141.5 = 1.0
    assert pvt.specific_gravity_oil(10.0) == pytest.approx(1.0, rel=1e-12)
    # 40 degAPI light oil
    assert pvt.specific_gravity_oil(40.0) == pytest.approx(141.5 / 171.5, rel=1e-12)


def test_api_specific_gravity_roundtrip():
    for api in [10.0, 25.0, 35.5, 50.0]:
        g = pvt.specific_gravity_oil(api)
        assert pvt.api_from_specific_gravity(g) == pytest.approx(api, rel=1e-12)


# ---------------------------------------------------------------------------
# Standing R_s, p_b, B_o
# ---------------------------------------------------------------------------

def test_rs_standing_monotonic_in_pressure():
    p = np.linspace(100.0, 3000.0, 30)
    rs = pvt.rs_standing(p, T=200.0, gamma_g=0.85, api=35.0)
    assert np.all(np.diff(rs) > 0), "R_s should increase monotonically with p"


def test_rs_standing_clamped_at_bubblepoint():
    # Above bubblepoint, R_s should equal R_s(p_b) and not grow.
    p_b = 2000.0
    rs_b = pvt.rs_standing(p_b, T=200.0, gamma_g=0.85, api=35.0, p_b=p_b)
    rs_above = pvt.rs_standing(3500.0, T=200.0, gamma_g=0.85, api=35.0, p_b=p_b)
    assert rs_above == pytest.approx(rs_b, rel=1e-10)


def test_bubblepoint_rs_roundtrip():
    # Inverting Standing's R_s correlation should round-trip cleanly.
    rs = 600.0  # scf/STB
    T = 180.0
    gamma_g = 0.80
    api = 32.0
    p_b = pvt.bubblepoint_standing(rs, T, gamma_g, api)
    rs_check = pvt.rs_standing(p_b, T, gamma_g, api)
    assert rs_check == pytest.approx(rs, rel=1e-6)


def test_bo_standing_above_one_in_reservoir():
    # B_o > 1 in reservoir (oil shrinks at surface as gas comes out).
    rs = 500.0
    Bo = pvt.bo_standing(rs, T=200.0, gamma_g=0.85, api=35.0)
    assert Bo > 1.0
    # Hand-computed reference (Standing's correlation):
    #   gamma_o = 141.5 / (131.5 + 35) = 0.8499
    #   F       = 500 * sqrt(0.85 / 0.8499) + 1.25 * 200
    #           = 500 * 1.00006 + 250 = 750.03
    #   F^1.2   = 750.03^1.2 = 2818.5
    #   B_o     = 0.9759 + 1.2e-4 * 2818.5 = 0.9759 + 0.3382 = 1.314
    assert Bo == pytest.approx(1.314, rel=0.01)


def test_bo_standing_vector():
    rs = np.array([100.0, 300.0, 600.0])
    Bo = pvt.bo_standing(rs, T=200.0, gamma_g=0.85, api=35.0)
    assert Bo.shape == rs.shape
    assert np.all(np.diff(Bo) > 0), "B_o should grow with R_s"


# ---------------------------------------------------------------------------
# Dranchuk-Abou-Kassem Z-factor
# ---------------------------------------------------------------------------

def test_pseudocritical_sutton_values():
    # gamma_g = 0.7: p_pc ~ 663, T_pc ~ 378 (Sutton)
    p_pc, T_pc = pvt.pseudocritical_sutton(0.7)
    assert p_pc == pytest.approx(663.34, rel=0.01)
    assert T_pc == pytest.approx(377.79, rel=0.01)


def test_z_factor_low_p_limit():
    # At very low pressure, Z -> 1 (ideal gas limit).
    Z = pvt.z_factor_dak(p=50.0, T=200.0, gamma_g=0.7)
    assert Z == pytest.approx(1.0, abs=0.02)


def test_z_factor_typical_well_conditions():
    # Typical well: 3000 psia, 200 degF, gamma_g=0.7.
    # Published value (e.g., Ahmed Reservoir Eng. Handbook): Z ~ 0.83-0.85.
    Z = pvt.z_factor_dak(p=3000.0, T=200.0, gamma_g=0.7)
    assert 0.80 < Z < 0.90


def test_z_factor_vector():
    p = np.array([500.0, 1500.0, 3000.0, 5000.0])
    Z = pvt.z_factor_dak(p, T=200.0, gamma_g=0.7)
    assert Z.shape == p.shape
    # Z dips through ~0.8 at intermediate p, recovers at very high p.
    assert np.all((Z > 0.5) & (Z < 1.2))


def test_z_factor_high_p_above_one():
    # At very high pressure (well above pseudocritical), Z exceeds 1.
    Z = pvt.z_factor_dak(p=10000.0, T=200.0, gamma_g=0.7)
    assert Z > 1.0


# ---------------------------------------------------------------------------
# Beggs-Robinson viscosity
# ---------------------------------------------------------------------------

def test_viscosity_dead_oil_decreases_with_T():
    T = np.array([100.0, 150.0, 200.0, 250.0])
    mu = pvt.viscosity_oil_dead(T, api=35.0)
    assert np.all(np.diff(mu) < 0), "Dead-oil viscosity decreases with T"


def test_viscosity_dead_oil_decreases_with_api():
    # Lighter (higher API) oil is less viscous at the same temperature.
    api = np.array([20.0, 30.0, 40.0])
    mu = np.array([pvt.viscosity_oil_dead(150.0, a) for a in api])
    assert np.all(np.diff(mu) < 0)


def test_viscosity_live_lower_than_dead():
    # Dissolved gas reduces oil viscosity.
    mu_dead = pvt.viscosity_oil_dead(T=200.0, api=35.0)
    mu_live = pvt.viscosity_oil_live(rs=500.0, T=200.0, api=35.0)
    assert mu_live < mu_dead


def test_viscosity_live_decreases_with_rs():
    # More dissolved gas = less viscous oil.
    rs = np.array([100.0, 300.0, 600.0])
    mu = np.array([pvt.viscosity_oil_live(r, T=200.0, api=35.0) for r in rs])
    assert np.all(np.diff(mu) < 0)


# ---------------------------------------------------------------------------
# Baker-Swerdloff surface tension
# ---------------------------------------------------------------------------

def test_surface_tension_decreases_with_pressure():
    # Higher pressure -> more gas dissolves -> lower interfacial tension.
    p = np.array([50.0, 500.0, 2000.0, 4000.0])
    sigma = pvt.surface_tension_oil_gas(p, T=100.0, api=35.0)
    assert np.all(np.diff(sigma) < 0)


def test_surface_tension_decreases_with_api():
    # Lighter oil has lower oil-gas interfacial tension at the same conditions.
    api = np.array([20.0, 30.0, 40.0])
    sigma = np.array([pvt.surface_tension_oil_gas(500.0, T=100.0, api=a) for a in api])
    assert np.all(np.diff(sigma) < 0)


def test_surface_tension_at_anchor_T():
    # At T=68 degF and atmospheric p, sigma should equal sigma_68 to within
    # the (~1.5%) pressure correction at 14.7 psia.
    sigma = pvt.surface_tension_oil_gas(14.7, T=68.0, api=35.0)
    expected_68 = 39.0 - 0.2571 * 35.0  # = 30.0
    # Pressure correction at 14.7 psia: factor = 1 - 0.024 * 14.7^0.45 ~ 0.926
    assert sigma == pytest.approx(expected_68 * (1.0 - 0.024 * 14.7**0.45), rel=1e-6)


def test_surface_tension_always_positive():
    # Even at extreme pressure, the clamped value stays positive.
    sigma = pvt.surface_tension_oil_gas(p=20000.0, T=200.0, api=35.0)
    assert sigma > 0.0


# ---------------------------------------------------------------------------
# Density helpers
# ---------------------------------------------------------------------------

def test_density_gas_increases_with_pressure():
    p = np.array([100.0, 500.0, 2000.0, 4000.0])
    rho = pvt.density_gas(p, T=200.0, gamma_g=0.7)
    assert np.all(np.diff(rho) > 0)


def test_density_gas_sanity_atmospheric():
    # At standard conditions (14.7 psia, 60 degF, gamma_g=1.0=air),
    # rho_air should be ~0.0764 lbm/ft^3.
    rho_air = pvt.density_gas(p=14.7, T=60.0, gamma_g=1.0)
    assert rho_air == pytest.approx(0.0764, rel=0.01)


def test_density_oil_below_water_at_typical_api():
    # 35 degAPI oil with light gas dissolved should be lighter than water (62.4).
    rs = 500.0
    Bo = pvt.bo_standing(rs, T=200.0, gamma_g=0.85, api=35.0)
    rho_o = pvt.density_oil(rs, Bo, api=35.0, gamma_g=0.85)
    assert 30.0 < rho_o < 55.0


def test_density_oil_heavier_when_less_gas_in_solution():
    # As R_s drops (gas comes out of solution), in-situ oil is denser
    # (B_o shrinks faster than the gas mass loss reduces density).
    Bo_high = pvt.bo_standing(800.0, T=200.0, gamma_g=0.85, api=35.0)
    Bo_low = pvt.bo_standing(100.0, T=200.0, gamma_g=0.85, api=35.0)
    rho_high_gas = pvt.density_oil(800.0, Bo_high, api=35.0, gamma_g=0.85)
    rho_low_gas = pvt.density_oil(100.0, Bo_low, api=35.0, gamma_g=0.85)
    assert rho_low_gas > rho_high_gas


# ---------------------------------------------------------------------------
# Vector / broadcasting sanity
# ---------------------------------------------------------------------------

def test_rs_standing_handles_scalar_and_array_T():
    p = np.linspace(500.0, 2500.0, 5)
    T_scalar = pvt.rs_standing(p, T=200.0, gamma_g=0.85, api=35.0)
    T_array = pvt.rs_standing(p, T=np.full_like(p, 200.0), gamma_g=0.85, api=35.0)
    np.testing.assert_allclose(T_scalar, T_array, rtol=1e-12)


def test_gas_fvf_real_gas_law():
    # B_g = 0.02827 Z (T+459.67)/p; at Z=0.9, T=200, p=2000 -> ~0.00839 ft^3/scf
    Bg = pvt.gas_fvf(2000.0, 200.0, 0.7, Z=0.9)
    assert float(Bg) == pytest.approx(0.0282793 * 0.9 * (200 + 459.67) / 2000.0)


def test_gas_fvf_decreases_with_pressure():
    p = np.array([500.0, 1000.0, 3000.0])
    Bg = pvt.gas_fvf(p, 150.0, 0.7)
    assert np.all(np.diff(Bg) < 0)
