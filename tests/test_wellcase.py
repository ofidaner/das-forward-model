"""Tests for das.io.wellcase -- the standardized wellbore-solver case loader.

Two layers:
  * round-trip fidelity -- a loaded YAML reproduces the hardcoded WellboreCase
    fields used as validation-case inputs in test_wellbore.py (units converted correctly);
  * solve reproduction -- re-solving from the loaded case reproduces the same
    reference leaf / temperature values, so the file format is faithful end to end.
"""

import numpy as np
import pytest

from das.io.wellcase import load_named_case
from das.physics import wellbore as wb


# ---------------------------------------------------------------------------
# Round-trip fidelity: YAML -> WellboreCase fields
# ---------------------------------------------------------------------------

def test_fe31_roundtrip_fields():
    case = load_named_case("fe31")
    assert case.name == "FE3.1"
    assert case.well_type == "production"
    assert case.md_total == 5151.0
    assert case.n_segments == 40
    assert case.inclination == pytest.approx(np.pi / 2)        # 90 deg -> rad
    assert case.p_wh == pytest.approx(505.0 + wb.ATM_PSI)      # psig -> psia
    # inches -> ft on every diameter
    assert case.completion.d_ti == pytest.approx(2.99 / 12.0)
    assert case.completion.d_wb == pytest.approx(8.0 / 12.0)
    # untouched wall-property defaults
    assert case.completion.roughness == pytest.approx(0.0006)
    assert case.completion.k_cement == pytest.approx(4.021)
    assert case.fluids.api == 23.0
    assert case.fluids.gamma_g == 0.80
    assert case.fluids.gamma_w == 1.0
    assert case.fluids.p_bubble is None
    assert case.fluids.mu_water == pytest.approx(0.5)          # default
    assert (case.rates.q_oil, case.rates.q_water, case.rates.q_gas) == (1140.0, 0.0, 513.0)
    assert case.thermal is None
    assert case.isothermal_T == 120.0


def test_sagar_roundtrip_fields():
    case = load_named_case("sagar1991")
    assert case.name == "Sagar1991"
    assert case.inclination == pytest.approx(np.pi / 2)
    assert case.p_wh == pytest.approx(113.0 + wb.ATM_PSI)
    assert case.completion.d_ti == pytest.approx(2.875 / 12.0)
    assert (case.fluids.api, case.fluids.gamma_g, case.fluids.gamma_w) == (34.3, 1.04, 1.01)
    assert (case.rates.q_oil, case.rates.q_water, case.rates.q_gas) == (59.0, 542.0, 41.0)
    assert case.isothermal_T is None
    th = case.thermal
    assert th is not None
    assert th.T_es == 76.0
    assert th.T_bottomhole == 108.0
    assert th.production_time == 158.0
    assert th.k_e == 1.40
    assert th.diffusivity == 0.04
    assert th.cp == 0.947
    assert th.U_to == 9.79
    assert th.annulus is None


# ---------------------------------------------------------------------------
# Solve reproduction: loaded case re-solves to the published reference values
# ---------------------------------------------------------------------------

def test_fe31_loaded_case_solves_to_oracle():
    sol = wb.solve(load_named_case("fe31"))
    assert sol.v_sL[0] == pytest.approx(1.601, abs=0.05)
    assert sol.f_g[0] == pytest.approx(0.457, abs=0.01)
    assert sol.grad_total[0] == pytest.approx(0.221, abs=0.006)
    assert sol.pattern_labels()[0] == "slug"
    assert (sol.p[-1] - wb.ATM_PSI) == pytest.approx(2075.0, rel=0.03)


SAGAR_TABLE_6_1 = {0: 90.2, 1000: 95.1, 2500: 101.3, 5000: 107.7, 5355: 108.0}


def test_sagar_loaded_case_solves_to_oracle():
    sol = wb.solve(load_named_case("sagar1991"))
    assert sol.U_to == pytest.approx(9.79)
    assert sol.L_R == pytest.approx(3.04e-4, rel=0.05)
    assert sol.T_f[-1] == pytest.approx(108.0)
    for depth, T_book in SAGAR_TABLE_6_1.items():
        assert np.interp(depth, sol.tvd, sol.T_f) == pytest.approx(T_book, abs=0.5)


# ---------------------------------------------------------------------------
# Schema guard rails
# ---------------------------------------------------------------------------

_MINIMAL = """
geometry: {{md_total_ft: 1000.0, n_segments: 10, inclination_deg: 90.0}}
boundary: {{p_wh_psig: 500.0, {bc}}}
completion: {{d_ti_in: 2.99, d_to_in: 3.5, d_ci_in: 6.0, d_co_in: 6.625, d_wb_in: 8.0}}
fluids: {{api: 23.0, gamma_g: 0.8}}
rates: {{q_oil_stbd: 1000.0, q_water_stbd: 0.0, q_gas_mscfd: 500.0}}
"""


def _write(tmp_path, text):
    p = tmp_path / "case.yaml"
    p.write_text(text)
    return p


def test_isothermal_case_loads(tmp_path):
    from das.io.wellcase import load_case

    case = load_case(_write(tmp_path, _MINIMAL.format(bc="isothermal_T_degF: 110.0")))
    assert case.thermal is None
    assert case.isothermal_T == 110.0
    assert case.name == "case"          # falls back to file stem


def test_both_boundary_modes_is_error(tmp_path):
    from das.io.wellcase import load_case

    bc = "isothermal_T_degF: 110.0, thermal: {T_surface_degF: 76, T_bottomhole_degF: 108, production_time_hr: 158, k_e: 1.4, diffusivity_ft2_hr: 0.04, cp: 0.947}"
    with pytest.raises(ValueError, match="exactly one"):
        load_case(_write(tmp_path, _MINIMAL.format(bc=bc)))


def test_neither_boundary_mode_is_error(tmp_path):
    from das.io.wellcase import load_case

    text = _MINIMAL.format(bc="").replace(", }", "}")
    with pytest.raises(ValueError, match="exactly one"):
        load_case(_write(tmp_path, text))


def test_missing_required_key_is_error(tmp_path):
    from das.io.wellcase import load_case

    text = """
geometry: {md_total_ft: 1000.0, n_segments: 10, inclination_deg: 90.0}
boundary: {p_wh_psig: 500.0, isothermal_T_degF: 110.0}
completion: {d_ti_in: 2.99, d_to_in: 3.5, d_ci_in: 6.0, d_co_in: 6.625, d_wb_in: 8.0}
fluids: {gamma_g: 0.8}
rates: {q_oil_stbd: 1000.0, q_water_stbd: 0.0, q_gas_mscfd: 500.0}
"""
    with pytest.raises(ValueError, match="fluids.'api'"):
        load_case(_write(tmp_path, text))


def test_injection_case_loads_and_solves(tmp_path):
    from das.io.wellcase import load_case

    text = """
case: {name: inj-test, well_type: injection}
geometry: {md_total_ft: 5000.0, n_segments: 40, inclination_deg: 90.0}
boundary:
  p_wh_psig: 1000.0
  thermal: {T_surface_degF: 70, T_bottomhole_degF: 170, production_time_hr: 240,
            k_e: 1.4, diffusivity_ft2_hr: 0.04, cp: 1.0, U_to: 2.0,
            T_injection_degF: 60.0}
completion: {d_ti_in: 2.99, d_to_in: 3.5, d_ci_in: 6.0, d_co_in: 6.625, d_wb_in: 8.0}
fluids: {api: 30.0, gamma_g: 0.7, gamma_w: 1.0, mu_water_cp: 0.5}
rates: {q_oil_stbd: 0.0, q_water_stbd: 5000.0, q_gas_mscfd: 0.0}
"""
    case = load_case(_write(tmp_path, text))
    assert case.well_type == "injection"
    assert case.thermal.T_injection == 60.0
    sol = wb.solve(case)
    assert sol.T_f[0] == pytest.approx(60.0)          # wellhead injection BC
    assert np.all(sol.f_g == 0.0)                     # single-phase liquid
