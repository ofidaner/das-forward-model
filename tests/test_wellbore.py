"""Integration tests for das.physics.wellbore -- the coupled flow and thermal solver.

Two published validation cases:
  * FE 3.1 -- Hasan-Kabir (2018) Field Example 3.1 (Ch 3): isothermal
    production pressure traverse, 5,151 ft vertical. Validates the rate->velocity
    conversion + regime + gradient through the solver.
  * Sagar -- Ch 6 Field Example / Sagar et al. 1991 (Hasan & Kabir 2018, Ch 6;
    full inputs in Hasan & Kabir 2002, Ch 5): coupled P-T
    march, Table 6.1 fluid temperatures. Validates the L_R + relaxation +
    segment-loop machinery end to end.

Data-gap note: the Sagar case anchors U_to at the book-reported 9.79 Btu/hr-ft^2-degF
because the Sagar annulus density/expansivity (needed to compute h_a from
scratch) are not published with the example -- only mu_a and k_a are. The relaxation
and segment loop (the new code here) are still exercised fully.
"""

import numpy as np
import pytest

from das.physics import acoustics, thermal, thermal_transient as tt, wellbore as wb


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------

def _fe31_case(T=120.0):
    """Field Example 3.1: 5,151 ft vertical oil well, isothermal."""
    return wb.WellboreCase(
        name="FE3.1", md_total=5151.0, n_segments=40, inclination=np.pi / 2,
        p_wh=505.0 + wb.ATM_PSI,
        completion=wb.Completion.from_inches(2.99, 3.5, 6.0, 6.625, 8.0),
        fluids=wb.Fluids(api=23.0, gamma_g=0.80, gamma_w=1.0),
        rates=wb.Rates(q_oil=1140.0, q_water=0.0, q_gas=1140.0 * 450 / 1000.0),
        thermal=None, isothermal_T=T,
    )


def _sagar_case():
    """Ch 6 Field Example / Sagar 1991: two-phase production, coupled P-T."""
    return wb.WellboreCase(
        name="Sagar1991", md_total=5355.0, n_segments=40, inclination=np.pi / 2,
        p_wh=113.0 + wb.ATM_PSI,
        completion=wb.Completion.from_inches(2.875, 3.00, 6.46, 7.00, 9.00),
        fluids=wb.Fluids(api=34.3, gamma_g=1.04, gamma_w=1.01),
        rates=wb.Rates(q_oil=59.0, q_water=542.0, q_gas=41.0),
        thermal=wb.ThermalProps(
            T_es=76.0, T_bottomhole=108.0, production_time=158.0,
            k_e=1.40, diffusivity=0.04, cp=0.947, U_to=9.79,
        ),
    )


# ---------------------------------------------------------------------------
# Validation case FE 3.1 -- Field Example 3.1 (isothermal pressure traverse)
# ---------------------------------------------------------------------------

def test_fe31_wellhead_leaf_values():
    sol = wb.solve(_fe31_case())
    assert sol.v_sL[0] == pytest.approx(1.601, abs=0.05)
    assert sol.rho_L[0] == pytest.approx(55.04, abs=0.5)
    assert sol.rho_g[0] == pytest.approx(2.17, abs=0.15)
    assert sol.f_g[0] == pytest.approx(0.457, abs=0.01)
    assert sol.rho_m[0] == pytest.approx(30.9, abs=0.5)
    assert sol.grad_total[0] == pytest.approx(0.221, abs=0.006)
    assert sol.pattern_labels()[0] == "slug"


def test_fe31_pressure_traverse_monotonic():
    sol = wb.solve(_fe31_case())
    assert np.all(np.diff(sol.p) > 0)            # pressure rises with depth
    assert sol.p[0] == pytest.approx(505.0 + wb.ATM_PSI)


def test_fe31_bottomhole_pressure():
    sol = wb.solve(_fe31_case())
    bhp_psig = sol.p[-1] - wb.ATM_PSI
    # Book Hasan-Kabir column: 2,075 psig (data 2,105). Allow ~3%.
    assert bhp_psig == pytest.approx(2075.0, rel=0.03)


def test_fe31_isothermal_temperature_constant():
    sol = wb.solve(_fe31_case(T=120.0))
    assert np.allclose(sol.T_f, 120.0)


def test_fe31_slug_at_wellhead_bubbly_deep():
    # Slug at the low-pressure wellhead; transitions to bubbly with depth as
    # rising pressure dissolves the free gas (R_s grows toward the producing GOR).
    sol = wb.solve(_fe31_case())
    assert sol.pattern_labels()[0] == "slug"
    assert set(sol.pattern_labels()) <= {"slug", "bubbly"}
    transitions = sol.regime_transitions()
    assert len(transitions) == 1 and transitions[0][1:] == ("slug", "bubbly")


# ---------------------------------------------------------------------------
# Validation case Sagar -- Sagar et al. 1991 (coupled P-T march, Table 6.1)
# ---------------------------------------------------------------------------

# Depth (ft) -> book Table 6.1 calculated fluid T (degF).
SAGAR_TABLE_6_1 = {0: 90.2, 1000: 95.1, 2500: 101.3, 5000: 107.7, 5355: 108.0}


@pytest.mark.parametrize("depth,T_book", SAGAR_TABLE_6_1.items())
def test_sagar_table_6_1(depth, T_book):
    sol = wb.solve(_sagar_case())
    T_calc = np.interp(depth, sol.tvd, sol.T_f)
    assert T_calc == pytest.approx(T_book, abs=0.5)


def test_sagar_thermal_coefficients():
    sol = wb.solve(_sagar_case())
    # t_D = 44.9 -> T_D = 2.31; L_R from Eq 6.20 with U_to = 9.79.
    assert sol.U_to == pytest.approx(9.79)
    assert sol.L_R == pytest.approx(3.04e-4, rel=0.05)


def test_sagar_temperature_between_surface_and_bottom():
    sol = wb.solve(_sagar_case())
    assert sol.T_f[-1] == pytest.approx(108.0)        # bottomhole BC
    assert np.all(sol.T_f >= sol.T_ei - 1e-6)         # producing fluid >= formation
    assert np.all(np.diff(sol.T_f) > 0)               # cools as it ascends


def test_sagar_fluid_lags_formation_at_wellhead():
    sol = wb.solve(_sagar_case())
    # Fluid arrives at the wellhead hotter than the surface formation (the lag).
    assert sol.T_f[0] - sol.T_ei[0] == pytest.approx(14.0, abs=1.0)


def test_sagar_converges():
    sol = wb.solve(_sagar_case())
    assert sol.iterations < 25
    assert np.all(np.diff(sol.p) > 0)                 # pressure rises with depth


def test_sagar_regime_transitions_with_depth():
    sol = wb.solve(_sagar_case())
    labels = set(sol.pattern_labels())
    # Slug near the low-pressure wellhead, single-phase liquid near bottomhole.
    assert "slug" in labels
    assert sol.pattern_labels()[0] == "slug"
    assert sol.pattern_labels()[-1] == "liquid"


# ---------------------------------------------------------------------------
# Structure / guard rails
# ---------------------------------------------------------------------------

def test_solution_array_shapes():
    sol = wb.solve(_sagar_case())
    n = 41
    for arr in (sol.md, sol.tvd, sol.p, sol.T_f, sol.T_ei, sol.f_g, sol.rho_m):
        assert arr.shape == (n,)


def test_mass_rate_sagar():
    # w ~ 2.41-2.46 lbm/s for the Sagar example.
    w = wb._mass_rate_lbm_hr(_sagar_case())
    assert w / 3600.0 == pytest.approx(2.46, abs=0.1)


# ---------------------------------------------------------------------------
# Injection wells (single-phase liquid; App 7-D thermal)
# ---------------------------------------------------------------------------

def _injection_case(q_water=5000.0, inclination=np.pi / 2, T_injection=60.0,
                    T_es=70.0, T_bottomhole=170.0, U_to=2.0, md_total=5000.0):
    """Vertical single-phase water-injection well (App 7-D analog)."""
    return wb.WellboreCase(
        name="inj", md_total=md_total, n_segments=50, inclination=inclination,
        p_wh=1000.0 + wb.ATM_PSI,
        completion=wb.Completion.from_inches(2.99, 3.5, 6.0, 6.625, 8.0),
        fluids=wb.Fluids(api=30.0, gamma_g=0.7, gamma_w=1.0, mu_water=0.5),
        rates=wb.Rates(q_oil=0.0, q_water=q_water, q_gas=0.0),
        thermal=wb.ThermalProps(
            T_es=T_es, T_bottomhole=T_bottomhole, production_time=240.0,
            k_e=1.4, diffusivity=0.04, cp=1.0, U_to=U_to, T_injection=T_injection,
        ),
        well_type="injection",
    )


def test_injection_march_reproduces_app7d_steady():
    # The solver's injection march must equal the App 7-D steady closed form
    # (Eq 7-D-7), itself validated in test_thermal_transient. This pins the
    # wiring: top-down march, lag sign, wellhead BC, sin(alpha) projection.
    case = _injection_case()
    sol = wb.solve(case)
    g_G = (case.thermal.T_bottomhole - case.thermal.T_es) / sol.tvd[-1]
    psi = float(thermal.psi(g_G, case.inclination, case.thermal.cp, phi=0.0))
    expected = tt.steady_injection_temperature(
        z=sol.tvd, T_ei=sol.T_ei, T_fwh=case.thermal.T_injection,
        T_ewh=case.thermal.T_es, L_R=sol.L_R, psi_over_L_R=psi / sol.L_R,
    )
    assert np.allclose(sol.T_f, expected, atol=1e-6)


def test_injection_wellhead_temperature_bc():
    sol = wb.solve(_injection_case(T_injection=55.0))
    assert sol.T_f[0] == pytest.approx(55.0)          # fluid BC at the wellhead


def test_injection_fluid_below_formation_and_warms_down():
    sol = wb.solve(_injection_case())
    assert np.all(sol.T_f[1:] < sol.T_ei[1:])         # cold fluid trails below formation
    assert np.all(np.diff(sol.T_f) > 0)               # warms with depth toward formation


def test_injection_single_phase_state():
    sol = wb.solve(_injection_case())
    assert np.all(sol.f_g == 0.0)
    assert np.all(sol.v_sg == 0.0)
    assert np.all(sol.pattern == wb.regime.PATTERN_LIQUID)
    assert np.allclose(sol.rho_m, sol.rho_L)
    assert np.all(sol.rho_L > 60.0)                   # water ~62.4 lbm/ft^3


def test_injection_pressure_increases_downward():
    case = _injection_case()
    sol = wb.solve(case)
    assert np.all(np.diff(sol.p) > 0)                 # hydrostatic dominates friction
    assert sol.p[0] == pytest.approx(case.p_wh)


def test_injection_horizontal_relaxation_length_grows_with_rate():
    # In a flat lateral (no geothermal slope) the flow rate is
    # encoded in the spatial relaxation length 1/L_R ~ w cp.
    low = wb.solve(_injection_case(q_water=2000.0, inclination=0.0,
                                   T_es=200.0, T_bottomhole=200.0))
    high = wb.solve(_injection_case(q_water=8000.0, inclination=0.0,
                                    T_es=200.0, T_bottomhole=200.0))
    assert high.L_R < low.L_R                         # higher rate -> longer 1/L_R
    mid = low.md.size // 2
    assert high.T_f[mid] < low.T_f[mid]               # cold front penetrates further


def test_injection_feeds_block_b_single_phase_sound_speed():
    case = _injection_case()
    sol = wb.solve(case)
    prof = acoustics.sound_speed_profile(sol, case.fluids, case.completion, c_L=4800.0)
    assert np.allclose(prof.c_m, 4800.0)              # f_g = 0 -> Wood c_m collapses to c_L
    assert np.all(np.isfinite(prof.c_plus))


def test_unknown_well_type_raises():
    case = _injection_case()
    bad = wb.WellboreCase(
        name=case.name, md_total=case.md_total, n_segments=case.n_segments,
        inclination=case.inclination, p_wh=case.p_wh, completion=case.completion,
        fluids=case.fluids, rates=case.rates, thermal=case.thermal,
        well_type="sideways",
    )
    with pytest.raises(NotImplementedError):
        wb.solve(bad)


def test_isothermal_requires_temperature():
    case = wb.WellboreCase(
        name="bad", md_total=1000.0, n_segments=10, inclination=np.pi / 2,
        p_wh=500.0, completion=wb.Completion.from_inches(2.99, 3.5, 6.0, 6.625, 8.0),
        fluids=wb.Fluids(api=23.0, gamma_g=0.8), rates=wb.Rates(1000.0, 0.0, 500.0),
        thermal=None, isothermal_T=None,
    )
    with pytest.raises(ValueError):
        wb.solve(case)
