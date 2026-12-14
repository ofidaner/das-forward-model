"""Uncertainty-propagation study: physics shape + provenance.

Locks the resolution physics -- best at low void, worst
at the Wood minimum -- so a future refactor can't silently re-break it, plus the
slope-invariance strength and the provenance record contract.
"""

import numpy as np
import pytest

from das.analysis import provenance
from das.analysis import uncertainty as un
from das.analysis.uncertainty import StudyConfig, c_t_of_fg, operating_point


@pytest.fixture(scope="module")
def cfg():
    return StudyConfig(
        base_case="sagar1991",
        fg_min=0.005, fg_max=0.9, fg_n=120,
        c_g_frac=0.07, c_L_frac=0.07, rho_g_frac=0.03, rho_L_frac=0.01,
        wall_E_cement_gpa=(3, 15), wall_nu_cement=0.2, wall_mu_rock_gpa=(3, 15), wall_nu_rock=0.25,
        depth_cal_frac=0.015, optical_snr_frac=0.02, resolution_floor_frac=0.01,
        n_samples=2000, seed=1,
    )


@pytest.fixture(scope="module")
def curve(cfg):
    return un.resolution_curve(cfg)


def test_config_round_trips_from_yaml():
    c = StudyConfig.from_yaml()
    assert c.base_case == "sagar1991"
    assert c.fg_n > 1 and c.n_samples > 0


def test_single_phase_limit_recovers_liquid():
    """f_g -> 0: Wood c_m -> c_L, and Korteweg pulls c_t below c_L (compliant pipe)."""
    op = operating_point("sagar1991")
    ct0 = float(c_t_of_fg(1e-6, op))
    assert 0.0 < ct0 < op.c_L


def test_wood_minimum_is_interior(curve):
    i = int(curve["c_t"].values.argmin())
    assert 0 < i < len(curve) - 1  # c_t bottoms out at an interior void fraction


def test_jacobian_vanishes_at_minimum_large_at_low_void(curve):
    absJ = curve["dct_dfg"].abs().values
    imin = int(curve["c_t"].values.argmin())
    assert absJ[imin] < 0.05 * absJ[2]  # flat bowl-bottom vs steep onset


def test_resolution_best_at_low_void_worst_at_minimum(curve):
    """The corrected physics: Delta f_g blows up at the Wood minimum, small at low void."""
    imin = int(curve["c_t"].values.argmin())
    assert curve["dfg_total"].values[imin] > 10.0 * curve["dfg_total"].values[2]


def test_physics_uncertainty_shape(curve):
    """Delta c_t > 0; absolute Delta c_t tracks c_t magnitude (biggest at low void);
    but the *fractional* uncertainty GROWS toward the ~7% input level as gas takes
    over compressibility -- the Wood amplification, in fractional terms."""
    dct = curve["dct_physics"].values
    ct = curve["c_t"].values
    assert np.all(dct > 0)
    imin = int(ct.argmin())
    assert dct[0] > dct[imin]              # absolute: largest where c_t is largest
    frac = dct / ct
    assert frac[2] < frac[len(frac) // 4]  # fractional leverage grows with gas control
    assert frac[len(frac) // 4] == pytest.approx(0.071, abs=0.02)


def test_fractional_resolution_invariant_to_amplitude_scale():
    """A pure amplitude scaling of c_t (e.g. the absent gauge-factor calibration)
    scales c_t and its Jacobian together, leaving the *fractional*-band resolution
    Delta f_g unchanged -- the slope-invariance property."""
    op = operating_point("sagar1991")
    fg = np.linspace(0.05, 0.6, 40)
    eps = 1e-4
    base = c_t_of_fg(fg, op)
    scaled = c_t_of_fg(fg, op, bias=0.25)  # uniform x1.25 on c_t and on J
    J_base = (c_t_of_fg(fg + eps, op) - c_t_of_fg(fg - eps, op)) / (2 * eps)
    J_scaled = (c_t_of_fg(fg + eps, op, bias=0.25)
                - c_t_of_fg(fg - eps, op, bias=0.25)) / (2 * eps)
    frac = 0.07
    dfg_base = (frac * base) / np.abs(J_base)
    dfg_scaled = (frac * scaled) / np.abs(J_scaled)
    np.testing.assert_allclose(dfg_base, dfg_scaled, rtol=1e-9)


def test_provenance_record_contract():
    rec = provenance.capture(config_path=un.CONFIG_DEFAULT, seed=7, source="test")
    for key in ("git_commit", "git_dirty", "timestamp_utc", "seed", "config_sha256"):
        assert key in rec
    assert rec["seed"] == 7
    assert len(rec["config_sha256"]) == 64  # sha256 hex


def test_git_dirty_ignores_outputs_even_on_first_porcelain_line(monkeypatch):
    """Regression: _git() strips its output, so the first ' M path' line loses its leading
    space. Output paths (results/, rendered paper figures) must still be ignored."""
    out = "M results/x.md\n M doc/figures_v3/fig.png\n?? outputs/a.npz"
    monkeypatch.setattr(provenance, "_git", lambda *a: out)
    assert provenance.git_dirty() is False
    monkeypatch.setattr(provenance, "_git", lambda *a: out + "\n M src/das/x.py")
    assert provenance.git_dirty() is True
    monkeypatch.setattr(provenance, "_git",
                        lambda *a: "M doc/figures_v3/render_figures.py")
    assert provenance.git_dirty() is True
