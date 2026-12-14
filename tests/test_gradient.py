"""Tests for das.physics.gradient -- two-phase pressure-gradient closure.

Reference: Hasan-Kabir (2018) Field Example 3.1 wellhead (Ch 3):
rho_m = 30.9 lbm/ft^3, -(dp/dz)_hydrostatic = 0.2146 psi/ft,
-(dp/dz)_friction = 0.0105 psi/ft, total = 0.221 psi/ft.
"""

import numpy as np
import pytest

from das.physics import gradient

# Field Example 3.1 wellhead conditions.
FE31 = dict(
    rho_g=2.17, rho_L=55.042, f_g=0.457,
    v_sL=1.601, v_sg=2.784,
    d=2.99 / 12.0,          # 2.99 in tubing ID, ft
    p=505.0 + 14.7,         # 505 psig -> psia
    mu_m=7.0,               # holdup-weighted mixture viscosity, cp
    roughness=0.0006,       # commercial-steel tubing, ft
)


# ---------------------------------------------------------------------------
# Mixture density
# ---------------------------------------------------------------------------

def test_mixture_density_limits():
    rho_g, rho_L = 2.0, 55.0
    assert gradient.mixture_density(rho_g, rho_L, 0.0) == pytest.approx(rho_L)
    assert gradient.mixture_density(rho_g, rho_L, 1.0) == pytest.approx(rho_g)


def test_mixture_density_monotonic_in_holdup():
    rho = gradient.mixture_density(2.0, 55.0, np.linspace(0, 1, 11))
    assert np.all(np.diff(rho) < 0)  # more gas -> lighter


def test_mixture_density_fe31():
    rho_m = gradient.mixture_density(FE31["rho_g"], FE31["rho_L"], FE31["f_g"])
    assert rho_m == pytest.approx(30.9, abs=0.1)


# ---------------------------------------------------------------------------
# Friction factor: explicit Zigrang-Sylvester vs implicit Colebrook
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("Re", [4e3, 1e4, 1e5, 1e6, 1e7, 1e8])
@pytest.mark.parametrize("rr", [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 5e-2])
def test_zigrang_matches_colebrook(Re, rr):
    f_explicit = float(gradient.friction_factor_zigrang(Re, rr))
    f_implicit = gradient.friction_factor_colebrook(Re, rr)
    # Zigrang-Sylvester is accurate to ~1.3% of Colebrook; the smooth-pipe
    # limit (rr=0) is its weakest corner.
    assert f_explicit == pytest.approx(f_implicit, rel=0.015)


def test_friction_factor_laminar_branch():
    Re = 1000.0
    assert float(gradient.friction_factor_zigrang(Re, 0.0)) == pytest.approx(64.0 / Re)
    assert gradient.friction_factor_colebrook(Re, 0.0) == pytest.approx(64.0 / Re)


def test_friction_factor_increases_with_roughness():
    Re = 1e5
    f = gradient.friction_factor_zigrang(Re, [0.0, 1e-4, 1e-3, 1e-2])
    assert np.all(np.diff(f) > 0)


def test_friction_factor_vectorized():
    Re = np.array([1e4, 1e5, 1e6])
    f = gradient.friction_factor_zigrang(Re, 1e-3)
    assert f.shape == (3,)
    assert np.all(f > 0)


# ---------------------------------------------------------------------------
# Total pressure gradient: Field Example 3.1 wellhead reference
# ---------------------------------------------------------------------------

def _fe31_gradient():
    rho_m = gradient.mixture_density(FE31["rho_g"], FE31["rho_L"], FE31["f_g"])
    v_m = FE31["v_sL"] + FE31["v_sg"]
    return gradient.pressure_gradient(
        rho_m=rho_m, v_m=v_m, v_sg=FE31["v_sg"], d=FE31["d"],
        p=FE31["p"], alpha=np.pi / 2, mu_m=FE31["mu_m"], roughness=FE31["roughness"],
    )


def test_fe31_hydrostatic_exact():
    g = _fe31_gradient()
    # hydrostatic = rho_m / 144 for a vertical well; rho_m = 30.88 -> 0.2144
    assert float(g["hydrostatic"]) == pytest.approx(0.2146, abs=0.001)


def test_fe31_friction_small_and_positive():
    g = _fe31_gradient()
    assert 0.004 < float(g["friction"]) < 0.015


def test_fe31_total_gradient():
    g = _fe31_gradient()
    # Book reports 0.221 psi/ft; friction depends on the (under-specified)
    # mixture viscosity and roughness, so allow a few percent.
    assert float(g["total"]) == pytest.approx(0.221, abs=0.006)


def test_fe31_kinetic_term_negligible_here():
    g = _fe31_gradient()
    # Low gas velocity / high pressure -> kinetic correction is tiny.
    assert float(g["kinetic_factor"]) == pytest.approx(1.0, abs=1e-3)


# ---------------------------------------------------------------------------
# Inclination behaviour
# ---------------------------------------------------------------------------

def test_horizontal_kills_hydrostatic():
    rho_m = 30.0
    g = gradient.pressure_gradient(
        rho_m=rho_m, v_m=4.0, v_sg=2.0, d=0.25, p=500.0,
        alpha=0.0, mu_m=5.0, roughness=0.0006,
    )
    assert float(g["hydrostatic"]) == pytest.approx(0.0)
    assert float(g["friction"]) > 0  # friction survives in a horizontal pipe


def test_hydrostatic_scales_with_sin_alpha():
    rho_m = 40.0
    full = gradient.pressure_gradient(
        rho_m=rho_m, v_m=2.0, v_sg=0.0, d=0.25, p=500.0,
        alpha=np.pi / 2, mu_m=5.0, roughness=0.0006,
    )["hydrostatic"]
    half = gradient.pressure_gradient(
        rho_m=rho_m, v_m=2.0, v_sg=0.0, d=0.25, p=500.0,
        alpha=np.pi / 6, mu_m=5.0, roughness=0.0006,
    )["hydrostatic"]
    assert float(half) == pytest.approx(0.5 * float(full), rel=1e-6)
