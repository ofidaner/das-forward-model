"""Publication figure style for the paper's figure set.

One place for everything that makes a figure print-ready: SPE column widths,
font sizes chosen for the final printed size, a colorblind-safe categorical
palette (validated: worst adjacent CVD deltaE 24.2 on white, target >= 12),
single-hue sequential and blue<->red diverging colormaps, regime colors shared
across figures, and a ``save()`` helper that writes PNG + vector PDF into
the figure directory declared via ``set_output_dir``, with the standard
provenance manifest.

Usage in a render script::

    from das.viz import paperstyle as ps
    ps.apply()                          # set rcParams once, at import/run start
    fig, ax = plt.subplots(figsize=(ps.WIDTH_SINGLE, 2.6))
    ...
    ps.save(fig, "fig03_validation_sagar", record=prov_record)

Design rules encoded here (don't fight them in the scripts):
  * No figure titles -- the caption carries that; panel letters via ``panel_label``.
  * Direct labels preferred over legends; legends frameless when unavoidable.
  * Categorical hues assigned in the fixed CAT order, never cycled.
  * Text never wears a series color; use INK/INK2/MUTED.
  * Grid is a solid hairline in GRID, drawn beneath the data.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from das import config
from das.physics import regime

# ---------------------------------------------------------------- dimensions
# SPE two-column layout: column ~3.4 in, full page width ~7.0 in. Design each
# figure at the size it will print; fonts below are sized for that assumption.
WIDTH_SINGLE = 3.4
WIDTH_FULL = 7.0

DPI_PRINT = 600          # line art
DPI_IMAGE = 400          # imshow-heavy panels (waterfalls, spectra)

# ---------------------------------------------------------------- palette
# Categorical slots, fixed order (validated set -- see module docstring).
COLORS = {
    "blue": "#2a78d6",
    "aqua": "#1baf7a",
    "yellow": "#eda100",
    "green": "#008300",
    "violet": "#4a3aa7",
    "red": "#e34948",
    "magenta": "#e87ba4",
    "orange": "#eb6834",
}
CAT = list(COLORS.values())

# Ink / chrome (print, white surface).
INK = "#0b0b0b"          # primary text
INK2 = "#52514e"         # secondary text
MUTED = "#898781"        # axis/tick labels, de-emphasized lines
GRID = "#e1e0d9"         # hairline gridlines
BASELINE = "#c3c2b7"     # axis spines, zero lines

# Sequential blue ramp (light -> dark), for magnitude fills and ordinal series.
SEQ_BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf",
             "#1c5cab", "#104281", "#0d366b"]

# Flow-regime colors, shared by every figure that shows a regime strip or
# regime-keyed series. Ordered warm-with-gas: liquid cool/neutral, bubbly blue,
# slug yellow, churn orange, annular red.
REGIME_COLORS = {
    regime.PATTERN_LIQUID: "#9ec5f4",
    regime.PATTERN_BUBBLY: "#2a78d6",
    regime.PATTERN_DISPERSED_BUBBLY: "#6da7ec",
    regime.PATTERN_SLUG: "#eda100",
    regime.PATTERN_CHURN: "#eb6834",
    regime.PATTERN_ANNULAR: "#e34948",
}

# Print-facing regime names (PATTERN_LABELS has code-style underscores).
REGIME_NAMES = {
    regime.PATTERN_LIQUID: "liquid",
    regime.PATTERN_BUBBLY: "bubbly",
    regime.PATTERN_DISPERSED_BUBBLY: "disp. bubbly",
    regime.PATTERN_SLUG: "slug",
    regime.PATTERN_CHURN: "churn",
    regime.PATTERN_ANNULAR: "annular",
}

# ---------------------------------------------------------------- colormaps


def cmap_diverging(name: str = "paper_div") -> LinearSegmentedColormap:
    """Blue <-> red diverging map with a near-white neutral midpoint.

    For signed fields (DAS phase). Poles are darker steps of the categorical
    blue/red so extremes stay saturated in print.
    """
    stops = ["#0d366b", "#2a78d6", "#9ec5f4", "#f0efec", "#f0a8a0", "#e34948",
             "#8f1d1d"]
    return LinearSegmentedColormap.from_list(name, stops)


def cmap_sequential(name: str = "paper_seq") -> LinearSegmentedColormap:
    """Single-hue blue map, light -> dark, for unsigned magnitude (f-k power)."""
    return LinearSegmentedColormap.from_list(name, ["#ffffff"] + SEQ_BLUES)


# ---------------------------------------------------------------- rcParams


def apply() -> None:
    """Set global rcParams for publication rendering. Call once per script."""
    mpl.rcParams.update({
        # fonts -- sized for the final printed width, not the screen
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.0,        # panel titles unused; keep = label size
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "mathtext.fontset": "dejavusans",
        # geometry
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "lines.linewidth": 1.4,
        "lines.markersize": 4.0,
        # chrome
        "text.color": INK,
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": INK,
        "xtick.color": BASELINE,
        "ytick.color": BASELINE,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.5,
        "legend.labelspacing": 0.35,
        "legend.borderaxespad": 0.2,
        # output
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,          # embed TrueType -> editable/searchable text
        "ps.fonttype": 42,
        "figure.dpi": 110,
    })


# ---------------------------------------------------------------- helpers


def panel_label(ax, letter: str, *, x: float = -0.08, y: float = 1.02) -> None:
    """Bold panel letter '(a)' at the top-left, outside the axes frame."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9,
            fontweight="bold", color=INK, ha="right", va="bottom")


def grid(ax, axis: str = "both") -> None:
    """Recessive hairline grid, beneath the data."""
    ax.grid(True, axis=axis, color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)


def direct_label(ax, x, y, text, color=INK2, *, dx=0.0, dy=0.0, ha="left",
                 va="center", fontsize=7.0, weight="normal"):
    """A short in-plot series label in ink (never the series color for text)."""
    return ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                       ha=ha, va=va, fontsize=fontsize, color=color,
                       fontweight=weight)


def regime_strip(ax, md, patterns, *, labels: bool = True) -> None:
    """Draw the shared flow-regime strip onto a thin axes.

    ``md`` node coordinates, ``patterns`` integer codes. The strip is a set of
    colored spans with centered small labels; the caller supplies a dedicated
    thin axes (height ~0.14 in) sharing x with the main panel.
    """
    md = np.asarray(md, dtype=float)
    patterns = np.asarray(patterns)
    # segment boundaries where the pattern changes
    change = np.nonzero(np.diff(patterns) != 0)[0]
    starts = np.concatenate([[0], change + 1])
    ends = np.concatenate([change, [len(md) - 1]])
    for s, e in zip(starts, ends):
        x0 = md[s] if s == 0 else 0.5 * (md[s - 1] + md[s])
        x1 = md[e] if e == len(md) - 1 else 0.5 * (md[e] + md[e + 1])
        code = int(patterns[s])
        ax.axvspan(x0, x1, color=REGIME_COLORS.get(code, MUTED), lw=0)
        if labels and abs(x1 - x0) > 0.09 * (md[-1] - md[0]):
            ax.text(0.5 * (x0 + x1), 0.5, REGIME_NAMES[code],
                    ha="center", va="center", fontsize=6.2, color=INK,
                    transform=ax.get_xaxis_transform())
    ax.set_yticks([])
    ax.set_ylim(0, 1)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


# ---------------------------------------------------------------- output

# Set by the figure driver (render script) via ``set_output_dir`` before any
# ``save`` call. No repo-level default, so a stale driver cannot silently write
# into the wrong figure set.
PAPER_FIGURES_DIR = None
MANIFEST_JSON = None
MANIFEST_MD = None


def set_output_dir(path: Path) -> None:
    """Point ``save`` at one revision's figure directory (created on first save)."""
    global PAPER_FIGURES_DIR, MANIFEST_JSON, MANIFEST_MD
    PAPER_FIGURES_DIR = Path(path)
    MANIFEST_JSON = PAPER_FIGURES_DIR / "manifest.json"
    MANIFEST_MD = PAPER_FIGURES_DIR / "MANIFEST.md"


def save(fig, stem: str, *, record: dict | None = None, dpi: int = DPI_PRINT,
         close: bool = True) -> Path:
    """Write ``<stem>.png`` (print dpi) + ``<stem>.pdf`` (vector) to the paper set.

    ``record`` is a provenance record from ``das.analysis.provenance.capture``;
    when given it is embedded in the PNG metadata and upserted into the paper
    manifest. Returns the PNG path.
    """
    from das.analysis import provenance

    if PAPER_FIGURES_DIR is None:
        raise RuntimeError("paperstyle.set_output_dir(...) must be called before save()")
    PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png = PAPER_FIGURES_DIR / f"{stem}.png"
    pdf = PAPER_FIGURES_DIR / f"{stem}.pdf"
    meta = provenance.png_metadata(record) if record else None
    fig.savefig(png, dpi=dpi, bbox_inches="tight", pad_inches=0.02,
                metadata=meta)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
    if record:
        provenance.update_manifest(png, record, MANIFEST_JSON)
        provenance.render_manifest_md(MANIFEST_JSON, MANIFEST_MD)
    if close:
        plt.close(fig)
    return png
