"""Render the synthetic and verification figures of the paper, under their paper numbers.

    python figures/render_p1_figures.py                      # all figures below
    python figures/render_p1_figures.py fig09_das_image      # one figure

    fig08_sound_speed_profile   Fig. 8    gas fraction and propagation speeds with uncertainty band
                                          (input results/uncertainty_mc/depth_profile.csv)
    fig09_das_image             Fig. 9    simulated DAS phase image and f-k transform
    fig10_window_resolution     Fig. 10   window-limited speed resolution (Eq. 14)
    fig11_speed_gauge           Fig. 11   speed error and noise tolerance vs gauge length
                                          (input results/p01_speed_range.csv)
    figS2_validation_fe31       Fig. S-2  Hasan and Kabir oil producer, verification
    figS3_validation_sagar      Fig. S-3  Sagar et al. (1991) producer, verification
    figS5_noise_robustness      Fig. S-5  noise, interference and fading tolerance
                                          (input results/p01_noise_robustness.csv)

The field figures (Figs. 2-7) use operator-owned data and are not part of this package. The
schematic figures (Figs. 1, S-1, S-4) are drawings, not results, and are not included either.
Output: PNG + vector PDF next to this script, with a provenance manifest.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from das.analysis import provenance
from das.config import RESULTS_DIR
from das.viz import paperstyle as ps

ps.set_output_dir(Path(__file__).resolve().parent)
SOURCE = "figures/render_p1_figures.py"
F_MAX = 30.0
TOL_FLOOR = -36.0                   # lowest SNR in the speed-range grid (dB)

GAUGE_STYLE = {32.8: (ps.SEQ_BLUES[6], "o", "10 m"),
               16.4: (ps.SEQ_BLUES[3], "s", "5 m"),
               6.6: (ps.COLORS["orange"], "D", "2 m")}


def _tolerance(g):
    fail = (g.assign(f=g.noise_shift > 5).groupby("level_db").f.mean()
            .sort_index(ascending=False))
    tol = np.nan
    for lvl, fr in fail.items():
        if fr > 0.10:
            break
        tol = lvl
    return tol


def _summary():
    df = pd.read_csv(RESULTS_DIR / "p01_speed_range.csv")
    rows = []
    for (arch, c_t, L), g in df.groupby(["archetype", "c_t", "gauge_ft"], sort=False):
        e = g.drop_duplicates("realization").err_noisefree
        rows.append(dict(archetype=arch, c_t=c_t, gauge_ft=L, x=L * F_MAX / c_t,
                         med=e.median(), p90=e.quantile(0.9), tol=_tolerance(g)))
    return pd.DataFrame(rows)


def fig11_speed_gauge():
    s = _summary()
    # Layout: left column (a) 600-3,830 ft/s and (b) wellhead 232 ft/s on the
    # same L_G/lambda_min axis but separate y scales (full 10.5% bar visible); right (c) noise.
    fig = plt.figure(figsize=(ps.WIDTH_FULL, 3.7))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1],
                          wspace=0.32, hspace=0.30)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1b = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax2 = fig.add_subplot(gs[:, 1])

    # gauge colours/markers as in (c); points sharing an x ratio are nudged apart by a few
    # points so both error bars stay visible. Median/p90 key is in the caption.
    from matplotlib.transforms import offset_copy
    wh = s.c_t == s.c_t.min()
    s = s.assign(xr=s.x.round(3))
    dup = s.groupby("xr").gauge_ft.transform("count") > 1
    rank = s.groupby("xr").gauge_ft.rank(ascending=False) - 1     # 0, 1 within a duplicate pair
    s = s.assign(dx=np.where(dup, np.where(rank == 0, -1.6, 1.6), 0.0))
    for ax, grp, ytop in ((ax1, ~wh, 0.5), (ax1b, wh, 12.0)):
        for _, r_ in s[grp].iterrows():
            col, mk, lbl = GAUGE_STYLE[r_.gauge_ft]
            tr = offset_copy(ax.transData, fig=fig, x=r_.dx, y=0.0, units="points")
            ax.plot([r_.x, r_.x], [r_.med, r_.p90], color=col, lw=1.0, alpha=0.85, transform=tr)
            ax.scatter([r_.x], [r_.p90], marker="_", s=40, color=col, lw=1.3, transform=tr)
            ax.scatter([r_.x], [r_.med], marker=mk, s=22, color=col, zorder=3, transform=tr)
        for xv, lab in ((0.5, "$\\lambda_{min}/2$"), (1.5, "$1.5\\,\\lambda_{min}$")):
            ax.axvline(xv, color=ps.MUTED, lw=0.7, ls=(0, (3, 2)))
            ax.text(xv / 1.05, 0.83 * ytop, lab, rotation=90, fontsize=6.3,
                    color=ps.INK2, ha="right", va="center")
        ax.set_ylim(0, ytop)
        ax.set_ylabel("speed error (%)")
        ps.grid(ax)
    ax1.set_title("600 ft/s $\\leq c_t \\leq$ 3,830 ft/s", fontsize=6.8, color=ps.INK, pad=3)
    ax1b.set_title("$c_t$ = 232 ft/s (wellhead)", fontsize=6.8, color=ps.INK, pad=3)
    from matplotlib.lines import Line2D
    ax1b.legend(handles=[Line2D([], [], color=c, marker=m, ls="none", ms=4.5, label=l)
                         for c, m, l in (GAUGE_STYLE[k] for k in sorted(GAUGE_STYLE))],
                loc="upper left", fontsize=6.2, frameon=True, facecolor="white",
                edgecolor=ps.MUTED, framealpha=1.0, fancybox=False,
                title="gauge length", title_fontsize=6.2, handletextpad=0.3)
    ax1.set_yticks([0, 0.25, 0.5])
    ax1b.set_yticks([0, 4, 8, 12])
    ax1.set_xscale("log")
    ax1.set_xlim(0.03, 6.0)
    ax1.set_xticks([0.1, 1.0])
    ax1.set_xticklabels(["0.1", "1.0"])
    ax1.tick_params(labelbottom=False)
    ax1b.set_xlabel("$L_G/\\lambda_{min}$\ngauge length / shortest acoustic wavelength")
    ax1b.text(0.5, -0.50, "(a)", transform=ax1b.transAxes, ha="center", va="top",
              fontsize=8, fontweight="bold", color=ps.INK)

    # (b) white-noise tolerance: grouped bars per speed (categorical x, so no scale question);
    # inverted y so taller = tolerates more noise. No case reached the -36 dB end of the SNR
    # sweep.
    order = sorted(GAUGE_STYLE)                      # 2, 5, 10 m left to right
    speeds = sorted(s.c_t.unique())
    xs = np.arange(len(speeds))
    w = 0.26
    for k, L in enumerate(order):
        col, mk, lbl = GAUGE_STYLE[L]
        d = s[s.gauge_ft == L].set_index("c_t").loc[speeds]
        ax2.bar(xs + (k - 1) * w, d.tol, width=w * 0.92, color=col, label=lbl, zorder=3)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{c:,.0f}" for c in speeds])
    ax2.set_ylim(0, -44)                              # inverted: up = tolerates more noise
    ax2.set_yticks([0, -10, -20, -30])
    ax2.set_xlabel("$c_t$ (ft/s)\ntube-wave speed")
    ax2.set_ylabel("SNR per sample (dB)")
    ax2.set_title("White-noise tolerance", fontsize=6.8, color=ps.INK, pad=3)
    for y0, y1, lab in ((0.85, 0.98, "more robust"), (0.81, 0.68, "less robust")):
        ax2.annotate("", xy=(0.05, y1), xytext=(0.05, y0), xycoords="axes fraction",
                     arrowprops=dict(arrowstyle="-|>", color=ps.INK2, lw=0.9))
        ax2.text(0.08, 0.5 * (y0 + y1), lab, transform=ax2.transAxes, fontsize=6.2,
                 color=ps.INK2, va="center")
    ax2.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GAUGE_STYLE[L][0]) for L in order],
               labels=[GAUGE_STYLE[L][2] for L in order], loc="upper right",
               bbox_to_anchor=(0.97, 0.955), ncol=3,
               fontsize=6.2, frameon=True, facecolor="white", edgecolor=ps.MUTED,
               framealpha=1.0, fancybox=False, title="gauge length", title_fontsize=6.2,
               handlelength=1.0, handletextpad=0.3, columnspacing=0.8)
    ps.grid(ax2, "y")
    ax2.text(0.5, -0.215, "(b)", transform=ax2.transAxes, ha="center", va="top",
             fontsize=8, fontweight="bold", color=ps.INK)

    rec = provenance.capture(source=SOURCE, extra={
        "input": "results/p01_speed_range.csv", "f_max_hz": F_MAX,
        "tolerance_rule": "lowest SNR with <=10% gross failures (>5% shift) at it and above"})
    ps.save(fig, "fig11_speed_gauge", record=rec)
    print(s.round(2).to_string(index=False))


# ---------------------------------------------------------------------------------------------
# Fig. 8: sound-speed profile with the DERIVED wall-model term in the band (see
# docs/derivations/tube_wave_wall_compliance.md)
# ---------------------------------------------------------------------------------------------
def fig08_sound_speed_profile():
    import json
    csv = RESULTS_DIR / "uncertainty_mc" / "depth_profile.csv"
    df = pd.read_csv(csv)
    meta = json.loads((csv.parent / (csv.name + ".provenance.json")).read_text())
    md = df["md"].to_numpy()

    fig, (ax_g, ax) = plt.subplots(
        2, 1, figsize=(ps.WIDTH_FULL, 4.4), sharex=True,
        gridspec_kw={"height_ratios": [1, 3.4], "hspace": 0.55})
    f_g = df["f_g"].to_numpy()
    bo = float(md[f_g > 0.0].max())

    ax_g.fill_between(md, df["f_g"], color=ps.SEQ_BLUES[1], alpha=0.5, lw=0)
    ax_g.plot(md, df["f_g"], color=ps.SEQ_BLUES[4], lw=1.2)
    ax_g.set_ylabel("$f_g$")
    ax_g.set_ylim(0, 0.42)
    ax_g.set_yticks([0, 0.2, 0.4])
    ps.grid(ax_g, "y")
    ps.direct_label(ax_g, md[8], float(df["f_g"].iloc[8]),
                    "gassy near the wellhead $\\to$ Wood collapse of $c_m$", dx=10, dy=6)
    ax_g.axvline(bo, color=ps.BASELINE, lw=0.7, ls=(0, (3, 2)))
    ax_g.text(bo + 70.0, 0.14, "gas breakout", fontsize=7.0, color=ps.INK, ha="left", va="center")
    ax_g.tick_params(labelbottom=True)
    ax_g.set_xlabel("measured depth (ft)")
    ax_g.text(0.5, -0.72, "(a)", transform=ax_g.transAxes, ha="center", va="top",
              fontsize=8, fontweight="bold", color=ps.INK)

    ax.axhline(0, color=ps.BASELINE, lw=0.7)
    ax.plot(md, df["c_m"], color=ps.COLORS["blue"], lw=1.5)
    for lo, hi in (("vplus_lo", "vplus_hi"), ("vminus_lo", "vminus_hi")):
        ax.fill_between(md, df[lo], df[hi], color=ps.COLORS["red"], alpha=0.16, lw=0)
    ax.plot(md, df["c_plus"], color=ps.COLORS["red"], lw=1.6)
    ax.plot(md, df["c_minus"], color=ps.COLORS["red"], lw=1.6)
    ax.axvline(bo, color=ps.BASELINE, lw=0.7, ls=(0, (3, 2)))
    ax.text(1650.0, 3400.0, "mixture sound speed $c_m$ (Wood)", fontsize=7.0,
            color=ps.COLORS["blue"], ha="left", va="center")
    i_p = int(0.48 * len(md))
    ps.direct_label(ax, md[i_p], float(df["c_plus"].iloc[i_p]), "$c_+ = j + c_t$  (down-going arm)",
                    dx=8, dy=-16, color=ps.COLORS["red"])
    ax.text(2200.0, -3450.0, "$c_- = j - c_t$  (up-going arm)", fontsize=7.0,
            color=ps.COLORS["red"], ha="left", va="center")
    ax.set_xlabel("measured depth (ft)")
    ax.set_ylabel("propagation speed (ft/s)")
    ax.set_xlim(md[0], md[-1])
    ps.grid(ax)
    ax.text(0.5, -0.20, "(b)", transform=ax.transAxes, ha="center", va="top",
            fontsize=8, fontweight="bold", color=ps.INK)

    rec = provenance.capture(source=SOURCE, extra={
        "data_artifact": "results/uncertainty_mc/depth_profile.csv",
        "base_case": meta.get("base_case"), "seed": meta.get("seed"),
        "band": "RSS(fluid properties, DAS measurement, wall-model bracket half-width)"})
    ps.save(fig, "fig08_sound_speed_profile", record=rec)

















# ---------------------------------------------------------------------------------------------
# Fig. S-3: the five black points are the fluid temperatures CALCULATED by
# Hasan and Kabir (2018, Table 6.1), not measurements.
# They are labeled as calculated values, and the figure adds the one measured value we use, the 88 degF wellhead temperature
# (Sagar et al. 1991, as given by Hasan and Kabir 2018, Ch. 6). Drawing from p1_drawings.py.
# ---------------------------------------------------------------------------------------------
SAGAR_T_WH_MEASURED = 88.0   # degF


def figS3_validation_sagar():
    import importlib.util
    import inspect
    drawings_path = Path(__file__).resolve().parent / "p1_drawings.py"
    spec = importlib.util.spec_from_file_location("p1_drawings", drawings_path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ps.set_output_dir(Path(__file__).resolve().parent)
    m.SOURCE = SOURCE + " (figS3 drawing from p1_drawings.py)"
    src = inspect.getsource(m.figS3_validation_sagar)
    subs = {
        'label="published $T_f$\\n(Sagar et al. 1991)")':
            'label="calculated $T_f$\\n(Hasan and Kabir 2018)")\n'
            f'    ax_t.plot([{SAGAR_T_WH_MEASURED}], [0.0], "o", mfc="white", mec=ps.COLORS["red"], mew=1.2,\n'
            '              ms=5.0, zorder=6, ls="none",\n'
            '              label="measured wellhead\\n(Sagar et al. 1991)")',
        'ax_r.set_xlabel("model error (°F)")': 'ax_r.set_xlabel("model − calc. (°F)")',
        # panel letters as in Fig. S-2, (a) profile, (b) difference + regime strip
        '    ps.save(fig, "figS3_validation_sagar", record=_record(':
            '    for a, letter in ((ax_t, "(a)"), (ax_r, "(b)")):\n'
            '        a.text(0.5, -0.17, letter, transform=a.transAxes, ha="center",\n'
            '               va="top", fontsize=8, fontweight="bold", color=ps.INK)\n'
            '\n'
            '    ps.save(fig, "figS3_validation_sagar", record=_record(',
        'oracle="Sagar et al. 1991 / H-K Ch 6 Table 6.1 (0.3 degF)"':
            'oracle="H-K 2018 Ch 6 Table 6.1 calculated T_f (0.3 degF); measured T_wh 88 degF (Sagar 1991)"',
    }
    for a, b in subs.items():
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    exec(src, m.__dict__)
    m.figS3_validation_sagar()


# ---------------------------------------------------------------------------------------------
# Figures drawn in p1_drawings.py are rendered through that module (loaded, not edited), the
# same way as figS3 above; changes are source substitutions applied here, asserted to match once.
# ---------------------------------------------------------------------------------------------
_DRAWINGS = None


def _drawings():
    """Load the drawing module once and point its output at this folder."""
    global _DRAWINGS
    if _DRAWINGS is None:
        import importlib.util
        drawings_path = Path(__file__).resolve().parent / "p1_drawings.py"
        spec = importlib.util.spec_from_file_location("p1_drawings", drawings_path)
        _DRAWINGS = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_DRAWINGS)
        _DRAWINGS.SOURCE = SOURCE + " (drawing from p1_drawings.py)"
    ps.set_output_dir(Path(__file__).resolve().parent)
    return _DRAWINGS


def _redraw(fn_name, subs):
    """Re-define one drawing function with exact source substitutions, then render it."""
    import inspect
    m = _drawings()
    src = inspect.getsource(getattr(m, fn_name))
    for a, b in subs.items():
        assert src.count(a) == 1, (fn_name, a)
        src = src.replace(a, b)
    exec(src, m.__dict__)
    getattr(m, fn_name)()










def fig09_das_image():
    # drawing from p1_drawings.py, saved under its paper figure number. Panel (b) is the f-k transform of the
    # gauge-phase image of panel (a), and the colour bar
    # names what is plotted (log magnitude). The two ridge labels sit lower and closer to the
    # ridge lines, so they stay inside the axes.
    _redraw("fig08_das_image", {
        'ax_fk.text(-0.80 * f_lim / vp, f_lim * 0.52,': 'ax_fk.text(-0.58 * f_lim / vp, f_lim * 0.36,',
        'ax_fk.text(0.80 * f_lim / vp, f_lim * 0.52,': 'ax_fk.text(0.58 * f_lim / vp, f_lim * 0.36,',
        'ps.save(fig, "fig08_das_image"': 'ps.save(fig, "fig09_das_image"',
        'optics.fk_spectrum(img.strain, dz, dt)': 'optics.fk_spectrum(img.phase, dz, dt)',
        '"log$_{10}$ f-k power"': '"log$_{10}$ f-k magnitude"',
    })


def fig10_window_resolution():
    # drawing from p1_drawings.py, saved under its paper figure number
    _redraw("fig09_window_resolution", {'ps.save(fig, "fig09_window_resolution"': 'ps.save(fig, "fig10_window_resolution"'})




def figS2_validation_fe31():
    # panel letters (a) pressure, (b) gas holdup + regime strip, as the caption reads.
    # The transition guide sits between the last slug node and the first bubbly node, so its label
    # carries no depth (the first bubbly node, 2,189 ft, is 64 ft below the drawn line).
    _redraw("figS2_validation_fe31", {
        r'f"slug $\\to$ bubbly\n~{z_t:,.0f} ft"': r'"slug $\\to$ bubbly"',
        # curved arrow from the "published f_g" label to the wellhead point it describes
        'xytext=(-18, -14), textcoords="offset points", ha="right",':
            'xytext=(-16, -27), textcoords="offset points", ha="right",\n'
            '                   arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32",\n'
            '                                   color=ps.MUTED, lw=0.8, shrinkA=1, shrinkB=3,\n'
            '                                   connectionstyle="arc3,rad=-0.35", relpos=(0.55, 1.0)),',
        '    ps.save(fig, "figS2_validation_fe31", record=_record(':
            '    for a, letter in ((ax_p, "(a)"), (ax_fg, "(b)")):\n'
            '        a.text(0.5, -0.17, letter, transform=a.transAxes, ha="center",\n'
            '               va="top", fontsize=8, fontweight="bold", color=ps.INK)\n'
            '\n'
            '    ps.save(fig, "figS2_validation_fe31", record=_record(',
    })


# Fig. S-5: gross-error rate of the speed estimate vs noise (Section S-10, Table S-10). Ported from the
# working figure of scripts/p01/summarize_noise_robustness.py (same data, same Wilson intervals),
# with paper wording: "gross errors", plain-word noise names, channels "excluded", panel letters.
NOISE_ROWS = [   # (a) broadband noise, (b) surface-pump noise; (case, label, color, marker); Tableau 10
    [("white", "white", "tab:blue", "o"),
     ("corr100", "spatially correlated, 100 ft", "tab:orange", "s"),
     ("corr500", "spatially correlated, 500 ft", "tab:green", "D")],
    [("pump", "surface pump", "tab:red", "o"),
     ("pump_pause", "surface pump with pause", "tab:cyan", "s"),
     ("pump_muted", "surface pump, top 1,500 ft excluded", "tab:brown", "D")],
]
CASE_TITLES = {"bubbly": "bubbly (2,400 ft/s)", "slug": "slug (1,200 ft/s)",
               "high_void": "high void (600 ft/s)"}


def figS5_noise_robustness():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "p01"))
    import summarize_noise_robustness as snr
    from matplotlib.ticker import MultipleLocator

    df = pd.read_csv(RESULTS_DIR / "p01_noise_robustness.csv")
    FS = {"tick": 9.5, "label": 10.5, "title": 10.5, "legend": 10.0, "letter": 11.0}   # readable at one-column print
    fig, axes = plt.subplots(3, 3, figsize=(ps.WIDTH_FULL, 9.4), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.925, bottom=0.065, hspace=0.92, wspace=0.14)

    def curve(ax, sub, color, label, marker="o"):
        grp = (sub.noise_shift > snr.FAIL_PCT).groupby(sub.level_db)
        k, n = grp.sum().sort_index(), grp.size().sort_index()
        lo, hi = snr.wilson(k.values, n.values)
        ax.fill_between(k.index, 100 * lo, 100 * hi, color=color, alpha=0.13, lw=0)
        ax.plot(k.index, 100 * k.values / n.values, "-", marker=marker, ms=3.4, lw=1.4, color=color,
                label=label)

    for j, arch in enumerate(snr.ARCH):
        for row, cases in enumerate(NOISE_ROWS):
            for case, label, color, marker in cases:
                curve(axes[row, j], df[(df.case == case) & (df.archetype == arch)], color, label, marker)
            axes[row, j].set_xlabel("per-sample SNR (dB)", fontsize=FS["label"])
        curve(axes[2, j], df[(df.case == "fading") & (df.archetype == arch)], "tab:purple",
              "fading")
        axes[2, j].set_xlabel("optical CNR (dB)", fontsize=FS["label"])
        for i in range(3):
            x = axes[i, j]
            x.set_title(CASE_TITLES[arch], fontsize=FS["title"])
            x.tick_params(labelsize=FS["tick"])
            x.axhline(100 * snr.MAX_FAIL, color=ps.MUTED, lw=0.8, ls="--")
            x.axhline(50, color=ps.MUTED, lw=0.8, ls=":")
            x.invert_xaxis()
            x.set_ylim(-2, 102)
            x.xaxis.set_major_locator(MultipleLocator(10))
            ps.grid(x)
    for x in axes[:, 0]:
        x.set_ylabel(f"gross errors (%)\n(shift > {snr.FAIL_PCT:.0f}%)", fontsize=FS["label"])
    for row in (0, 1):   # one legend per noise group, centered above its row (above the titles)
        h, l = axes[row, 0].get_legend_handles_labels()
        y_top = axes[row, 1].get_position().y1
        fig.legend(h, l, loc="lower center", ncol=3, fontsize=FS["legend"], frameon=False,
                   bbox_to_anchor=(0.5, y_top + 0.026), handlelength=1.8, columnspacing=1.4)
    for row, letter in enumerate("abc"):
        axes[row, 1].text(0.5, -0.40, f"({letter})", transform=axes[row, 1].transAxes, ha="center",
                          va="top", fontsize=FS["letter"], fontweight="bold", color=ps.INK)

    rec = provenance.capture(source=SOURCE, extra={
        "data_artifact": "results/p01_noise_robustness.csv",
        "method": "scripts/p01/noise_robustness.py; Wilson 95% intervals as in "
                  "scripts/p01/summarize_noise_robustness.py"})
    ps.save(fig, "figS5_noise_robustness", record=rec)


ALL_FIGURES = [
    "fig08_sound_speed_profile",
    "fig09_das_image",
    "fig10_window_resolution",
    "fig11_speed_gauge",
    "figS2_validation_fe31",
    "figS3_validation_sagar",
    "figS5_noise_robustness",
]


if __name__ == "__main__":
    ps.apply()
    todo = sys.argv[1:] or ALL_FIGURES
    for name in todo:
        globals()[name]()
        print("rendered", name)
