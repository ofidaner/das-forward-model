"""Fluid- and formation-temperature profile with a flow-regime strip.

Hasan-Kabir Fig 5.6 style, extended to horizontal wells: the flowing-fluid
temperature ``T_f`` and the undisturbed formation temperature ``T_ei`` versus
measured depth, with a colored flow-pattern strip beneath sharing the depth
axis. Consumes a :class:`das.physics.wellbore.WellboreSolution`.

H-K Fig 5.6 is a vertical well plotted against TVD; for a horizontal well TVD
collapses the lateral, so measured depth is the natural independent axis (and
it matches the DAS fiber-distance view). MD runs left -> right from the
wellhead.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from das.physics import regime
from das.physics.wellbore import WellboreSolution

# Flow-pattern strip colors, keyed by regime pattern code.
REGIME_COLORS = {
    regime.PATTERN_LIQUID: "#2b6cb0",            # blue
    regime.PATTERN_BUBBLY: "#63b3ed",            # light blue
    regime.PATTERN_SLUG: "#ed8936",              # orange
    regime.PATTERN_DISPERSED_BUBBLY: "#38a169",  # green
    regime.PATTERN_CHURN: "#e53e3e",             # red
    regime.PATTERN_ANNULAR: "#805ad5",           # purple
}

COLOR_TF = "#c0392b"     # flowing fluid temperature
COLOR_TEI = "#7f8c8d"    # undisturbed formation temperature


def _segment_edges(x: np.ndarray) -> np.ndarray:
    """Cell edges for a node-centered strip: interior edges at node midpoints,
    outer edges clamped to the data ends."""
    edges = np.empty(x.size + 1)
    edges[1:-1] = 0.5 * (x[:-1] + x[1:])
    edges[0] = x[0]
    edges[-1] = x[-1]
    return edges


def plot_profile(
    sol: WellboreSolution,
    *,
    x_axis: str = "md",
    fig: Figure | None = None,
    fig_size: tuple[float, float] = (11, 6.5),
    title: str | None = None,
    mark_transitions: bool = True,
) -> Figure:
    """Plot ``T_f`` and ``T_ei`` vs depth with a flow-regime strip beneath.

    Parameters
    ----------
    sol : WellboreSolution
        Solved profiles from :func:`das.physics.wellbore.solve`.
    x_axis : {"md", "tvd"}
        Independent axis. ``md`` (default) is the natural horizontal-well
        coordinate; ``tvd`` reproduces the classic vertical-well Fig 5.6.
    fig : matplotlib Figure, optional
        Existing figure to draw into; otherwise one is created.
    title : str, optional
        Figure suptitle.
    mark_transitions : bool
        Draw light vertical guides on the temperature panel at each flow-pattern
        change.
    """
    if x_axis == "md":
        x, xlabel = sol.md, "MD from wellhead (ft)"
    elif x_axis == "tvd":
        x, xlabel = sol.tvd, "TVD (ft)"
    else:
        raise ValueError(f"x_axis must be 'md' or 'tvd', got {x_axis!r}")

    if fig is None:
        fig = plt.figure(figsize=fig_size)
    gs = fig.add_gridspec(2, 1, height_ratios=[8, 1], hspace=0.08)
    ax = fig.add_subplot(gs[0])
    strip = fig.add_subplot(gs[1], sharex=ax)

    # --- temperature panel ---
    ax.plot(x, sol.T_ei, color=COLOR_TEI, lw=2.0, ls="--", label=r"$T_{ei}$ (formation)")
    ax.plot(x, sol.T_f, color=COLOR_TF, lw=2.5, label=r"$T_f$ (flowing fluid)")
    ax.set_ylabel("Temperature (°F)")
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.get_xticklabels(), visible=False)

    transitions = sol.regime_transitions()
    if mark_transitions and x_axis == "md":
        for md_t, _, _ in transitions:
            ax.axvline(md_t, color="0.6", lw=0.8, ls=":", zorder=0)

    # --- regime strip ---
    patt = sol.pattern.astype(int)
    edges = _segment_edges(x)
    present: list[int] = []
    for i, code in enumerate(patt):
        strip.axvspan(edges[i], edges[i + 1], color=REGIME_COLORS.get(code, "0.7"))
        if code not in present:
            present.append(code)
    strip.set_yticks([])
    strip.set_ylabel("regime", rotation=0, ha="right", va="center", fontsize=10)
    strip.set_xlabel(xlabel)
    strip.set_xlim(x[0], x[-1])

    strip_handles = [
        Patch(facecolor=REGIME_COLORS.get(c, "0.7"), edgecolor="black", lw=0.4,
              label=regime.PATTERN_LABELS[c].replace("_", " "))
        for c in present
    ]
    strip.legend(
        handles=strip_handles, loc="upper center", bbox_to_anchor=(0.5, -0.55),
        ncol=min(len(present), 6), fontsize=9, frameon=False,
    )

    if title:
        fig.suptitle(title, fontsize=13)
    # tight_layout can't place the strip's external legend; set margins directly.
    fig.subplots_adjust(left=0.08, right=0.97, top=0.92 if title else 0.97, bottom=0.18)
    return fig
