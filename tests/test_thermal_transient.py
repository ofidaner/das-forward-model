"""Tests for das.physics.thermal_transient -- Appendix 7-D transient injection.

Reference: the App 7-D worked example (Hasan & Kabir 2018). The example
anchors the lumped relaxation constants and surface temperatures:

    g_G = 0.01526 degF/ft     T_es (= T_ewh) = 70 degF
    L_R = 0.0001834 1/ft       psi/L_R = 76.1977
    T_fwh = 40 degF (injected) diffusivity = 0.04 ft^2/hr, r_wb = 0.5 ft
    shut-in decay coefficient on sqrt(t_D) = 1.9195

so T_ei(z) = 70 + 0.01526 z. Eq 7-D-17 (steady injection) and Eq 7-D-18 (shut-in)
are the published closed forms; the expected temperatures below are those forms
evaluated by hand at sample depths/times. ``psi_injection`` is checked against
the anchored psi/L_R directly.
"""

import numpy as np
import pytest

from das.physics import thermal, thermal_transient as tt

# Worked-example anchored constants.
G_G = 0.01526
T_ES = 70.0
T_FWH = 40.0
L_R = 0.0001834
PSI_OVER_L_R = 76.1977
ALPHA_VERT = np.pi / 2
DIFFUSIVITY = 0.04
R_WB = 0.5
SHUT_IN_COEFF = 1.9195


def T_ei(z):
    return T_ES + G_G * z


# ---------------------------------------------------------------------------
# psi (Eq 7-D-5) -- pinned by the example via psi/L_R = 76.1977
# ---------------------------------------------------------------------------

def test_psi_injection_reproduces_anchored_ratio():
    # Water injection: c_p = 1.0 Btu/lbm-degF, negligible kinetic/J-T term.
    psi = tt.psi_injection(g_G=G_G, alpha=ALPHA_VERT, cp=1.0, phi=0.0)
    assert psi / L_R == pytest.approx(76.1977, abs=0.05)


def test_psi_injection_phi_and_inclination_effects():
    psi0 = tt.psi_injection(G_G, ALPHA_VERT, cp=1.0, phi=0.0)
    # Adding a positive kinetic/J-T term raises psi one-for-one.
    assert tt.psi_injection(G_G, ALPHA_VERT, 1.0, phi=0.002) == pytest.approx(psi0 + 0.002)
    # Horizontal: both sin(alpha) terms vanish (no vertical projection), so psi = phi.
    assert tt.psi_injection(G_G, 0.0, cp=1.0, phi=0.0) == pytest.approx(0.0)
    assert tt.psi_injection(G_G, 0.0, cp=1.0, phi=0.003) == pytest.approx(0.003)


# ---------------------------------------------------------------------------
# Steady-state injection profile (Eq 7-D-7 / 7-D-17)
# ---------------------------------------------------------------------------

def test_steady_injection_wellhead_is_injected_temperature():
    # At z = 0 the fluid is at the injected wellhead temperature, 40 degF.
    T = tt.steady_injection_temperature(0.0, T_ei(0.0), T_FWH, T_ES, L_R, PSI_OVER_L_R)
    assert T == pytest.approx(T_FWH, abs=1e-9)


@pytest.mark.parametrize("z,T_expected", [(5000.0, 88.57), (10000.0, 153.78)])
def test_steady_injection_profile_matches_eq_7D17(z, T_expected):
    T = tt.steady_injection_temperature(z, T_ei(z), T_FWH, T_ES, L_R, PSI_OVER_L_R)
    assert T == pytest.approx(T_expected, abs=0.1)


def test_steady_injection_fluid_colder_than_formation_at_depth():
    z = np.linspace(0.0, 10000.0, 50)
    T = tt.steady_injection_temperature(z, T_ei(z), T_FWH, T_ES, L_R, PSI_OVER_L_R)
    # Cold injected water stays below the formation temperature everywhere below
    # the wellhead, and the deficit grows with depth.
    assert np.all(T[1:] < T_ei(z)[1:])


# ---------------------------------------------------------------------------
# Transient injection (Eq 7-D-6): limits and monotonicity
# ---------------------------------------------------------------------------

def test_injection_t0_equals_formation_temperature():
    z = np.linspace(0.0, 10000.0, 25)
    T = tt.injection_temperature(z, 0.0, T_ei(z), T_FWH, T_ES, L_R, PSI_OVER_L_R, a=0.01)
    assert np.allclose(T, T_ei(z))


def test_injection_tinf_equals_steady_profile():
    z = np.linspace(0.0, 10000.0, 25)
    T_inf = tt.injection_temperature(z, 1e6, T_ei(z), T_FWH, T_ES, L_R, PSI_OVER_L_R, a=0.01)
    T_steady = tt.steady_injection_temperature(z, T_ei(z), T_FWH, T_ES, L_R, PSI_OVER_L_R)
    assert np.allclose(T_inf, T_steady)


def test_injection_cools_monotonically_in_time():
    t = np.linspace(0.0, 500.0, 40)
    z = 5000.0
    T = tt.injection_temperature(z, t, T_ei(z), T_FWH, T_ES, L_R, PSI_OVER_L_R, a=0.01)
    assert np.all(np.diff(T) < 0)               # fluid cools as injection proceeds
    assert T[0] == pytest.approx(T_ei(z))


# ---------------------------------------------------------------------------
# Shut-in falloff (Eq 7-D-16 / 7-D-18)
# ---------------------------------------------------------------------------

def _T_fo(z):
    return tt.steady_injection_temperature(z, T_ei(z), T_FWH, T_ES, L_R, PSI_OVER_L_R)


def test_shut_in_t0_equals_end_of_injection():
    z = 5000.0
    T = tt.shut_in_temperature(z, 0.0, T_ei(z), _T_fo(z), SHUT_IN_COEFF, DIFFUSIVITY, R_WB)
    assert T == pytest.approx(_T_fo(z), abs=1e-9)


def test_shut_in_relaxes_to_formation():
    z = 5000.0
    T = tt.shut_in_temperature(z, 1.0e4, T_ei(z), _T_fo(z), SHUT_IN_COEFF, DIFFUSIVITY, R_WB)
    assert T == pytest.approx(T_ei(z), abs=0.5)


def test_shut_in_matches_eq_7D18_at_sample_time():
    z = 5000.0
    # t_si = 2 hr -> t_D = 0.32; Eq 7-D-18 gives 126.81 degF (hand-evaluated).
    T = tt.shut_in_temperature(z, 2.0, T_ei(z), _T_fo(z), SHUT_IN_COEFF, DIFFUSIVITY, R_WB)
    assert T == pytest.approx(126.81, abs=0.1)


def test_shut_in_monotonic_warming_back():
    z = 5000.0
    t_si = np.linspace(0.0, 50.0, 40)
    T = tt.shut_in_temperature(z, t_si, T_ei(z), _T_fo(z), SHUT_IN_COEFF, DIFFUSIVITY, R_WB)
    # Fluid was colder than formation, so it warms monotonically back toward T_ei.
    assert np.all(np.diff(T) > 0)
    assert T[-1] < T_ei(z)


# ---------------------------------------------------------------------------
# Early-time T_D (Eq 6.9 / 7-D-14) added to thermal.py
# ---------------------------------------------------------------------------

def test_early_time_TD_form_and_monotonicity():
    # At t_D = 0, T_D = 0; increases through the valid window t_D < 1.5.
    assert thermal.formation_temp_dimensionless_early(0.0) == pytest.approx(0.0)
    t_D = np.linspace(1e-4, 1.5, 50)
    T_D = thermal.formation_temp_dimensionless_early(t_D)
    assert np.all(np.diff(T_D) > 0)
    # Small-t_D: dominated by the leading 1.1282 sqrt(t_D) term.
    assert thermal.formation_temp_dimensionless_early(0.01) == pytest.approx(
        1.1282 * 0.1 * (1.0 - 0.3 * 0.1), abs=1e-6
    )


def test_injection_time_constant_scales_as_expected():
    # a = w L_R / (m (1 + C_T)); doubling C_T+1 halves a; C_T lengthens the const.
    a1 = tt.injection_time_constant(w=1.0e5, L_R=L_R, m=20.0, C_T=0.0)
    a2 = tt.injection_time_constant(w=1.0e5, L_R=L_R, m=20.0, C_T=1.0)
    assert a2 == pytest.approx(a1 / 2.0)
