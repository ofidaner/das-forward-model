"""Tests for das.physics.tube_wall: limits, monotonicity, textbook values (SI throughout)."""

import numpy as np
import pytest

from das.physics import acoustics
from das.physics.tube_wall import (Layer, coupled_tube_wave_speeds, layered_area_compliance,
                                   tube_wave_speed)

E_ST, NU_ST = 207e9, 0.30
K_W, RHO_W = 2.25e9, 1000.0
C_W = np.sqrt(K_W / RHO_W)
IN = 0.0254


def test_open_hole_is_white():
    """Cavity in an unbounded elastic medium: C_A = 1/mu (White 1983), any radius."""
    for mu in (1e9, 5e9, 20e9):
        nu = 0.25
        E = 2 * mu * (1 + nu)
        C = layered_area_compliance(0.1, [Layer(np.inf, E, nu)], plane="strain")
        assert C == pytest.approx(1 / mu, rel=1e-12)


def test_thin_free_pipe_is_korteweg():
    """Plane stress, thin free pipe -> d/(E h); the error is O(h/d)."""
    a, h = 0.1, 0.001
    C = layered_area_compliance(a, [Layer(a + h, E_ST, NU_ST)], plane="stress")
    assert C == pytest.approx(2 * a / (E_ST * h), rel=2 * h / a)


def test_thick_free_pipe_lame():
    """Plane stress Lame: u(a) = p a / E [ (b^2 + a^2)/(b^2 - a^2) + nu ]."""
    a, b = 0.06, 0.07
    C = layered_area_compliance(a, [Layer(b, E_ST, NU_ST)], plane="stress")
    exact = 2 / E_ST * ((b**2 + a**2) / (b**2 - a**2) + NU_ST)
    assert C == pytest.approx(exact, rel=1e-12)


def test_plane_strain_factor():
    """Thin pipe: plane strain / plane stress -> (1 - nu^2)."""
    a, h = 0.1, 0.0005
    s = layered_area_compliance(a, [Layer(a + h, E_ST, NU_ST)], plane="stress")
    e = layered_area_compliance(a, [Layer(a + h, E_ST, NU_ST)], plane="strain")
    assert e / s == pytest.approx(1 - NU_ST**2, rel=5e-3)


def test_thin_casing_in_rock_adds_stiffness():
    """Bonded thin casing in unbounded rock: C_A ~ 1/(E h/(d (1 - nu^2)) + mu)."""
    a, h, mu, nu = 0.06, 0.0005, 5e9, 0.25
    C = layered_area_compliance(a, [Layer(a + h, E_ST, NU_ST), Layer(np.inf, 2 * mu * (1 + nu), nu)])
    approx = 1 / (E_ST * h / (2 * a * (1 - NU_ST**2)) + mu)
    assert C == pytest.approx(approx, rel=0.02)


def test_monotone_adding_and_stiffening_layers():
    a = 4.778 / 2 * IN
    casing = Layer(5.5 / 2 * IN, E_ST, NU_ST)
    free = layered_area_compliance(a, [casing])
    prev = free
    for E_cem in (1e9, 5e9, 15e9):
        c = layered_area_compliance(a, [casing, Layer(8.5 / 2 * IN, E_cem, 0.2), Layer(np.inf, 10e9, 0.25)])
        assert c < free and c < prev
        prev = c
    soft = layered_area_compliance(a, [casing, Layer(8.5 / 2 * IN, 5e9, 0.2), Layer(np.inf, 2e9, 0.25)])
    stiff = layered_area_compliance(a, [casing, Layer(8.5 / 2 * IN, 5e9, 0.2), Layer(np.inf, 40e9, 0.25)])
    assert stiff < soft < free


def test_tube_wave_speed_matches_eq9_and_bracket():
    """Free thin pipe compliance reproduces acoustics.korteweg_sound_speed (Eq. 9); layered in bracket."""
    d, h = 0.1, 0.008
    ct9 = acoustics.korteweg_sound_speed(C_W, RHO_W, d, h, E_ST, g_c=1.0)
    assert tube_wave_speed(C_W, RHO_W, d / (E_ST * h), g_c=1.0) == pytest.approx(ct9, rel=1e-12)
    a = d / 2
    free = layered_area_compliance(a, [Layer(a + h, E_ST, NU_ST)], plane="stress")
    bonded = layered_area_compliance(a, [Layer(a + h, E_ST, NU_ST), Layer(a + 0.04, 5e9, 0.2),
                                         Layer(np.inf, 5e9, 0.25)], plane="strain")
    assert tube_wave_speed(C_W, RHO_W, free, 1.0) < tube_wave_speed(C_W, RHO_W, bonded, 1.0) < C_W


def test_coupled_limits():
    rt, rto, rc = 2.441 / 2 * IN, 2.875 / 2 * IN, 6.0 / 2 * IN
    Ct = layered_area_compliance(rt, [Layer(rto, E_ST, NU_ST)], plane="stress")
    Co = layered_area_compliance(rc, [Layer(6.625 / 2 * IN, E_ST, NU_ST)], plane="stress")
    free_tubing = tube_wave_speed(C_W, RHO_W, Ct, 1.0)
    # annulus of vanishing stiffness -> the tubing-dominated mode = free tubing Korteweg
    m = coupled_tube_wave_speeds(rt, Ct, K_W, RHO_W, rc, Co, 1e-3, 1.0, r_t_out=rto)
    i = int(np.argmax(m.tubing_share))
    assert m.tubing_share[i] > 0.999
    assert m.speeds[i] == pytest.approx(free_tubing, rel=1e-6)
    # rigid tubing wall -> decoupled columns
    m = coupled_tube_wave_speeds(rt, 0.0, K_W, RHO_W, rc, Co, K_W, RHO_W, r_t_out=rto)
    assert m.speeds.max() == pytest.approx(C_W, rel=1e-9)
    assert m.speeds.min() == pytest.approx(tube_wave_speed(C_W, RHO_W, Co * (rc**2) / (rc**2 - rto**2), 1.0), rel=1e-9)


def test_field_units_consistency():
    """Same physics in US field units (rho lbm/ft3, compliance 1/psf, g_c) as in SI."""
    from das.physics.constants import G_C, PSF_PER_PSI
    a, h = 4.778 / 24, (5.5 - 4.778) / 24          # ft
    E = 30e6 * PSF_PER_PSI
    C = layered_area_compliance(a, [Layer(a + h, E, NU_ST)], plane="stress")
    c_ft = tube_wave_speed(C_W * 3.280839895, RHO_W * 0.062428, C, g_c=G_C)
    aS, hS = a * 0.3048, h * 0.3048
    CS = layered_area_compliance(aS, [Layer(aS + hS, 30e6 * 6894.757, NU_ST)], plane="stress")
    c_si = tube_wave_speed(C_W, RHO_W, CS, g_c=1.0)
    assert c_ft == pytest.approx(c_si * 3.280839895, rel=1e-4)


def test_white_1965_cased_hole_closed_form():
    """Casing bonded to rock vs White (1965) as given in Daley et al. (2002, Eq. 3):
    1/C^2 = rho [1/K + 1/(mu + E h/(2 b))]. Thin-wall closed form vs our exact layered solution:
    agreement within 1% for 5.5-in. casing (ID 121.4 mm, h 9.17 mm, E 200 GPa), water, mu 5-30 GPa."""
    rho, c = 1000.0, 1483.0
    K = rho * c**2
    ri, h, E = 0.1214 / 2, 0.00917, 200e9
    for mu in (5e9, 15e9, 30e9):
        white = 1 / np.sqrt(rho * (1 / K + 1 / (mu + E * h / (2 * ri))))
        C = layered_area_compliance(ri, [Layer(ri + h, E, 0.3), Layer(np.inf, 2 * mu * 1.25, 0.25)])
        assert tube_wave_speed(c, rho, C, 1.0) == pytest.approx(white, rel=0.01)


def test_ziatdinov_2005_tubing_casing_modes():
    """Two-mode tubing-in-casing speeds vs the full elastic (100 Hz) results of Ziatdinov et al.
    (SEG 2005, Table 1). Steel Vp 6000 / Vs 3600 / 7800 kg/m3; rock Vp 4200 / Vs 2500 / 2700 kg/m3.
    Uses the exact Lame tubing triple, axially free (plane stress) and constrained (plane strain),
    as the paper's model does (Supplement S-8: "within about 1%" tubing-dominated, "4%" annulus-
    dominated). Quasi-static agreement: oil/gas within 0.8% (both modes, both axial cases); oil/oil
    fast mode +1.2% (1,457 vs 1,440); annulus-dominated slow mode +3.2 to +3.6% (1,316-1,321 vs 1,275)."""
    from das.physics.tube_wall import free_tube_area_compliances
    def e_nu(vp, vs, rho):
        mu = rho * vs**2
        return mu * (3 * vp**2 - 4 * vs**2) / (vp**2 - vs**2), (vp**2 - 2 * vs**2) / (2 * (vp**2 - vs**2))
    Es, nus = e_nu(6000, 3600, 7800)
    Er, nur = e_nu(4200, 2500, 2700)
    cases = {"oil/oil": (0.031, 0.054, 0.0055, 0.0055, 1500, 1000, 1440, 1275),
             "oil/gas": (0.106, 0.20, 0.004, 0.04, 330, 15, 1226, 329)}
    for rt, rc, ht, hc, c2, rho2, fast, slow in cases.values():
        Co = layered_area_compliance(rc, [Layer(rc + hc, Es, nus), Layer(np.inf, Er, nur)], "stress")
        for plane in ("stress", "strain"):
            Ct = free_tube_area_compliances(rt, rt + ht, Es, nus, plane)
            m = coupled_tube_wave_speeds(rt, Ct, 1000 * 1500**2, 1000, rc, Co, rho2 * c2**2, rho2,
                                         r_t_out=rt + ht)
            assert m.speeds[0] == pytest.approx(fast, rel=0.015)   # paper: "within about 1%"
            assert m.speeds[1] == pytest.approx(slow, rel=0.04)    # paper: "4%"


def test_lame_free_tube_compliances_thin_limit_and_consistency():
    """Exact Lame triple: reciprocal cross terms (checked inside), thin-wall limit -> d/(E h) A for
    all three terms, and c11 equals the single-layer layered_area_compliance times the inner area."""
    from das.physics.tube_wall import free_tube_area_compliances
    E, nu, a = 200e9, 0.3, 0.05
    b = a * 1.0005
    c11, c12, c22 = free_tube_area_compliances(a, b, E, nu, "stress")
    thin = np.pi * a**2 * 2 * a / (E * (b - a))
    for c in (c11, c12, c22):
        assert c == pytest.approx(thin, rel=2e-3)
    b = a * 1.2
    for plane in ("stress", "strain"):
        c11, _, _ = free_tube_area_compliances(a, b, E, nu, plane)
        assert c11 == pytest.approx(np.pi * a**2 * layered_area_compliance(a, [Layer(b, E, nu)], plane),
                                    rel=1e-9)


def test_lame_triple_matches_thin_scalar_in_coupled_solver():
    """Passing the thin-wall triple reproduces the scalar C_tubing path exactly."""
    rt, rto, rc = 0.031, 0.0315, 0.054
    Ct = 2 * rt / (200e9 * (rto - rt))
    A1 = np.pi * rt**2
    Co = layered_area_compliance(rc, [Layer(rc + 0.0055, 200e9, 0.3)], "stress")
    m1 = coupled_tube_wave_speeds(rt, Ct, 2.25e9, 1000, rc, Co, 1e7, 60, r_t_out=rto)
    m2 = coupled_tube_wave_speeds(rt, (Ct * A1,) * 3, 2.25e9, 1000, rc, Co, 1e7, 60, r_t_out=rto)
    assert np.allclose(m1.speeds, m2.speeds, rtol=1e-12)
