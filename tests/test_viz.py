"""Smoke + structure tests for the forward-model figures.

These confirm the figures build without error and carry the expected structure
(axes, lines, regime segments, diameter callouts). Pixel-level appearance is
checked by eye against Hasan-Kabir Fig 5.4 / Fig 5.6, not asserted here.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from das.physics import regime
from das.physics import wellbore as wb
from das.viz.profile import _segment_edges, plot_profile


def _completion():
    return wb.Completion.from_inches(2.875, 3.00, 6.46, 7.00, 9.00)


def _sagar_case():
    return wb.WellboreCase(
        name="Sagar1991", md_total=5355.0, n_segments=40, inclination=np.pi / 2,
        p_wh=113.0 + wb.ATM_PSI,
        completion=_completion(),
        fluids=wb.Fluids(api=34.3, gamma_g=1.04, gamma_w=1.01),
        rates=wb.Rates(q_oil=59.0, q_water=542.0, q_gas=41.0),
        thermal=wb.ThermalProps(
            T_es=76.0, T_bottomhole=108.0, production_time=158.0,
            k_e=1.40, diffusivity=0.04, cp=0.947, U_to=9.79,
        ),
    )


# ---------------------------------------------------------------------------
# cross-section
# ---------------------------------------------------------------------------









# ---------------------------------------------------------------------------
# profile
# ---------------------------------------------------------------------------

def test_segment_edges_span_data_and_bracket_nodes():
    x = np.array([0.0, 10.0, 30.0, 60.0])
    edges = _segment_edges(x)
    assert edges.size == x.size + 1
    assert edges[0] == x[0] and edges[-1] == x[-1]
    assert np.all(np.diff(edges) > 0)


def test_profile_builds_two_panels_and_lines():
    sol = wb.solve(_sagar_case())
    fig = plot_profile(sol, title="Sagar 1991")
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2               # temperature panel + regime strip
    temp_ax = fig.axes[0]
    labels = {ln.get_label() for ln in temp_ax.get_lines() if ln.get_label().startswith("$T")}
    assert labels == {r"$T_f$ (flowing fluid)", r"$T_{ei}$ (formation)"}


def test_profile_strip_covers_all_regimes_present():
    sol = wb.solve(_sagar_case())
    fig = plot_profile(sol)
    strip = fig.axes[1]
    # One axvspan polygon per node.
    assert len(strip.patches) == sol.pattern.size
    # Legend lists exactly the distinct patterns in the solution.
    present = {regime.PATTERN_LABELS[int(c)].replace("_", " ") for c in sol.pattern}
    legend_texts = {t.get_text() for t in strip.get_legend().get_texts()}
    assert legend_texts == present


def test_profile_tvd_axis_option():
    sol = wb.solve(_sagar_case())
    fig = plot_profile(sol, x_axis="tvd")
    assert fig.axes[1].get_xlabel() == "TVD (ft)"


def test_profile_rejects_bad_axis():
    sol = wb.solve(_sagar_case())
    with pytest.raises(ValueError, match="x_axis"):
        plot_profile(sol, x_axis="fiber")
