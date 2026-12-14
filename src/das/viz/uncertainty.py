"""Uncertainty-study figures (paper section 'Accuracy and noise limits of the acoustic prediction', Supplement S-9).

Pure plotting: reads the tidy DataFrame produced by ``analysis.uncertainty`` (or
its persisted CSV) and renders. No compute here -- the figures never recompute,
they read the artifact, per the package-traceability convention. Follows the viz
convention (pure fn, ``axes`` injection, returns ``Figure``).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

# Usable-resolution threshold: void fraction resolved to better than 5 points.
USABLE_DFG = 0.05


def plot_resolution_curve(df, *, fg_base=None, axes=None) -> Figure:
    """Void-fraction resolution vs void fraction, with the Wood curve for context.

    Top panel: c_t(f_g) (Wood -> Korteweg), marking the Wood minimum where c_t is
    locally insensitive to f_g. Bottom panel: Delta f_g by uncertainty group
    (physics-input MC, DAS-measurement band, derived wall-model bracket, and the
    combined total), log-y because it spans ~0.002 to >1 across the Wood minimum.

    Parameters
    ----------
    df : DataFrame from ``analysis.uncertainty.resolution_curve``.
    fg_base : optional operating-point void fraction to annotate (e.g. Sagar ~0.025).
    axes : optional (ax_top, ax_bot); created if None.
    """
    fg = df["f_g"].to_numpy()
    c_t = df["c_t"].to_numpy()
    i_min = int(np.argmin(c_t))
    fg_min = fg[i_min]

    if axes is None:
        fig, (ax_t, ax_b) = plt.subplots(
            2, 1, figsize=(7.6, 6.4), sharex=True,
            gridspec_kw={"height_ratios": [1, 1.5], "hspace": 0.08},
        )
    else:
        ax_t, ax_b = axes
        fig = ax_t.figure

    # --- top: the Wood -> Korteweg tube-wave speed ---
    ax_t.plot(fg, c_t, color="#1f3b6e", lw=2)
    ax_t.axvline(fg_min, color="#999", ls="--", lw=1)
    ax_t.annotate(
        f"Wood minimum\nf_g = {fg_min:.2f}, c_t = {c_t[i_min]:.0f} ft/s",
        xy=(fg_min, c_t[i_min]), xytext=(fg_min + 0.06, c_t[i_min] + 0.35 * np.ptp(c_t)),
        fontsize=8, color="#555",
        arrowprops=dict(arrowstyle="->", color="#999", lw=1),
    )
    ax_t.set_ylabel("tube-wave speed\n$c_t$ (ft/s)")
    ax_t.set_title("Multiphase measurement accuracy: void-fraction resolution vs void fraction",
                   fontsize=11)
    ax_t.grid(alpha=0.25)

    # --- bottom: resolution by uncertainty group ---
    ax_b.semilogy(fg, df["dfg_total"], color="#111", lw=2.2, label="combined")
    ax_b.semilogy(fg, df["dfg_physics"], color="#c1452b", lw=1.6, label="physics inputs (MC)")
    ax_b.semilogy(fg, df["dfg_das"], color="#2b7bba", lw=1.6, label="DAS measurement")
    ax_b.semilogy(fg, df["dfg_wall"], color="#6a9a3a", lw=1.4, ls="--",
                  label="wall model (derived bracket)")
    ax_b.axhline(USABLE_DFG, color="#888", ls=":", lw=1)
    ax_b.text(0.012, USABLE_DFG * 1.15, f"usable: Δf_g < {USABLE_DFG:g}",
              fontsize=7.5, color="#666")
    ax_b.axvspan(fg[0], fg[np.argmax(df["dfg_total"].to_numpy() > USABLE_DFG)],
                 color="#2e7d32", alpha=0.06)
    ax_b.axvline(fg_min, color="#999", ls="--", lw=1)

    if fg_base is not None:
        ax_b.axvline(fg_base, color="#444", lw=1)
        ax_b.text(fg_base + 0.005, ax_b.get_ylim()[0] * 2.0,
                  f"operating point\nf_g = {fg_base:.3f}", fontsize=7.5, color="#444")

    ax_b.set_xlabel("in-situ gas volume fraction  $f_g$")
    ax_b.set_ylabel("void-fraction resolution\n$\\Delta f_g = \\Delta c_t / |dc_t/df_g|$")
    ax_b.set_xlim(fg[0], fg[-1])
    ax_b.grid(alpha=0.25, which="both")
    ax_b.legend(fontsize=8, loc="upper center", ncol=2, framealpha=0.9)

    return fig


# Display labels + colours for the uncertainty inputs (tornado / decomposition).
_INPUTS = [
    ("wall_model", "wall model (derived bracket)", "#6a9a3a"),
    ("c_g", "gas sound speed $c_g$", "#c1452b"),
    ("c_L", "liquid sound speed $c_L$", "#e08214"),
    ("rho_g", "gas density $\\rho_g$", "#8c6bb1"),
    ("rho_L", "liquid density $\\rho_L$", "#b3589a"),
    ("depth_cal", "depth calibration", "#2b7bba"),
    ("optical_snr", "slant-stack estimator (noise, gauge, sampling)", "#5aa2d6"),
    ("resolution_floor", "extra resolution floor", "#9ecae1"),
]


def plot_sensitivity(df, *, fg_base=None, axes=None) -> Figure:
    """Variance decomposition: per-input |Delta c_t| (%) by void fraction.

    Left: tornado at the operating point (nearest f_g to ``fg_base``) -- the
    snapshot "what dominates". Right: each input's leverage vs f_g -- the
    "what makes it susceptible" view (c_g leverage rising as gas takes over c_t,
    DAS bands flat, wall-model term largest in the liquid zone).
    """
    fg = df["f_g"].to_numpy()
    if axes is None:
        fig, (ax_t, ax_r) = plt.subplots(1, 2, figsize=(11.0, 4.8),
                                         gridspec_kw={"width_ratios": [1, 1.2]})
    else:
        ax_t, ax_r = axes
        fig = ax_t.figure

    # --- left: tornado at the operating point ---
    j = int(np.argmin(np.abs(fg - fg_base))) if fg_base is not None else len(fg) // 8
    vals = [(lab, float(df[key].iloc[j]), col) for key, lab, col in _INPUTS]
    vals.sort(key=lambda t: t[1])
    y = np.arange(len(vals))
    ax_t.barh(y, [v for _, v, _ in vals], color=[c for *_, c in vals])
    ax_t.set_yticks(y)
    ax_t.set_yticklabels([lab for lab, *_ in vals], fontsize=8)
    ax_t.set_xlabel("|$\\Delta c_t$| (%)")
    ax_t.set_title(f"Tornado at operating point  $f_g$ = {fg[j]:.3f}", fontsize=10)
    ax_t.grid(alpha=0.25, axis="x")

    # --- right: leverage vs void fraction ---
    for key, lab, col in _INPUTS:
        ax_r.plot(fg, df[key], color=col, lw=1.7, label=lab)
    ax_r.set_xlabel("in-situ gas volume fraction  $f_g$")
    ax_r.set_ylabel("|$\\Delta c_t$| (%)")
    ax_r.set_title("Leverage vs void fraction", fontsize=10)
    ax_r.set_xlim(fg[0], fg[-1])
    ax_r.grid(alpha=0.25)
    ax_r.legend(fontsize=7.5, ncol=2, loc="upper right", framealpha=0.9)
    if fg_base is not None:
        ax_r.axvline(fg_base, color="#444", lw=1, ls=":")

    fig.suptitle("Acoustic uncertainty budget: input sensitivities", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def plot_depth_profile(df, *, axes=None) -> Figure:
    """Depth-varying acoustic propagation with a propagated c_t band.

    The mixture sound speed c_m collapses in the two-phase zones; the tube wave
    c_t sits below it; the advected V arms v+/- = j +/- c_t are what the
    f-k DAS image reads. The shaded band is the propagated random uncertainty on
    c_t, including the derived wall-model bracket half-width.
    """
    md = df["md"].to_numpy()
    if axes is None:
        fig, ax = plt.subplots(figsize=(8.2, 5.2))
    else:
        ax = axes
        fig = ax.figure

    ax.axhline(0, color="#bbb", lw=0.8)
    ax.plot(md, df["c_m"], color="#1f3b6e", lw=1.6, label="mixture SOS $c_m$ (Wood)")

    # V arms with the propagated random band.
    ax.fill_between(md, df["vplus_lo"], df["vplus_hi"], color="#c1452b", alpha=0.20)
    ax.fill_between(md, df["vminus_lo"], df["vminus_hi"], color="#c1452b", alpha=0.20)
    ax.plot(md, df["c_plus"], color="#c1452b", lw=1.8,
            label="V arm $v_+ = v_{adv}+c_t$  (±band)")
    ax.plot(md, df["c_minus"], color="#c1452b", lw=1.8)

    ax.set_xlabel("measured depth MD (ft)")
    ax.set_ylabel("propagation speed (ft/s)")
    ax.set_title("Depth-varying acoustic propagation with propagated $c_t$ band",
                 fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    return fig
