"""Drawing functions shared by figures/render_p1_figures.py (internal module).

render_p1_figures.py saves each figure under its paper figure number. The function names in this
module do not follow the paper numbering. Run that script, not this one.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from das.analysis import provenance
from das.viz import paperstyle as ps

ps.set_output_dir(Path(__file__).resolve().parent)

SOURCE = "figures/p1_drawings.py"


def _record(**extra):
    return provenance.capture(source=SOURCE, extra=extra or None)


# =====================================================================
# Validation vs the published worked examples
# =====================================================================

def _vertical_regime_strip(ax, tvd, patterns):
    """Thin vertical flow-regime strip sharing the depth axis."""
    tvd = np.asarray(tvd, dtype=float)
    patterns = np.asarray(patterns)
    change = np.nonzero(np.diff(patterns) != 0)[0]
    starts = np.concatenate([[0], change + 1])
    ends = np.concatenate([change, [len(tvd) - 1]])
    for s, e in zip(starts, ends):
        y0 = tvd[s] if s == 0 else 0.5 * (tvd[s - 1] + tvd[s])
        y1 = tvd[e] if e == len(tvd) - 1 else 0.5 * (tvd[e] + tvd[e + 1])
        code = int(patterns[s])
        bg = ps.REGIME_COLORS.get(code, ps.MUTED)
        ax.axhspan(y0, y1, color=bg, lw=0)
        if abs(y1 - y0) > 0.10 * (tvd[-1] - tvd[0]):
            r, g, b = (int(bg[i:i + 2], 16) for i in (1, 3, 5))
            ink = "white" if 0.299 * r + 0.587 * g + 0.114 * b < 150 else ps.INK
            ax.text(0.5, 0.5 * (y0 + y1), ps.REGIME_NAMES[code], rotation=90,
                    ha="center", va="center", fontsize=6.2, color=ink)
    ax.set_xticks([])
    ax.set_xlim(0, 1)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)


def figS2_validation_fe31():
    from das.io.wellcase import load_named_case
    from das.physics import wellbore as wb

    case = load_named_case("fe31")
    sol = wb.solve(case)
    bhp_model = sol.p[-1] - wb.ATM_PSI

    fig, (ax_p, ax_fg, ax_rg) = plt.subplots(
        1, 3, figsize=(ps.WIDTH_SINGLE, 3.7), sharey=True,
        gridspec_kw={"width_ratios": [2.2, 1.4, 0.28], "wspace": 0.22})

    # pressure traverse; bottomhole values in a mini table, one leader arrow
    ax_p.plot(sol.p - wb.ATM_PSI, sol.tvd, color=ps.COLORS["blue"], lw=1.6)
    ax_p.plot(bhp_model, sol.tvd[-1], "D", color=ps.COLORS["blue"], ms=3.5,
              mec="white", mew=0.5, zorder=6)
    ax_p.plot(2075.0, sol.tvd[-1], "o", color=ps.INK, ms=4.5, zorder=5)
    ax_p.plot(2105.0, sol.tvd[-1], "o", mfc="white", mec=ps.INK, ms=4.5,
              zorder=5)
    from matplotlib.patches import Rectangle
    ax_p.add_patch(Rectangle((435, 4330), 1225, 955, facecolor="white",
                             edgecolor=ps.BASELINE, lw=0.8, zorder=4))
    ax_p.text(465, 4775, "model\npublished\nfield data",
              ha="left", va="center", fontsize=6.0, color=ps.INK2,
              linespacing=1.75, zorder=5)
    ax_p.text(1037, 4775, f"{bhp_model:,.0f} psig\n2,075 psig\n2,105 psig",
              ha="left", va="center", fontsize=6.0, color=ps.INK2,
              linespacing=1.75, zorder=5)
    ax_p.annotate("", xy=(2085, 5160), xytext=(1660, 5285),
                  arrowprops=dict(
                      arrowstyle="-|>,head_width=0.16,head_length=0.32",
                      color=ps.MUTED, lw=0.8, shrinkA=1, shrinkB=3,
                      connectionstyle="arc3,rad=0.35"))
    ax_p.set_xlabel("pressure (psig)")
    ax_p.set_ylabel("measured depth (ft)")
    ax_p.set_ylim(-120, sol.tvd[-1] * 1.09)
    ax_p.invert_yaxis()
    ps.grid(ax_p)

    # gas holdup, with the published wellhead value
    ax_fg.plot(sol.f_g, sol.tvd, color=ps.COLORS["aqua"], lw=1.6)
    ax_fg.plot(0.457, sol.tvd[0], "o", color=ps.INK, ms=4.5, zorder=5)
    ax_fg.annotate("published\n$f_g$ = 0.457", (0.457, sol.tvd[0]),
                   xytext=(-18, -14), textcoords="offset points", ha="right",
                   va="top", fontsize=6.3, color=ps.INK2)
    ax_fg.set_xlabel("gas holdup $f_g$")
    ax_fg.set_xlim(0, 0.55)
    ps.grid(ax_fg)

    # regime transition guide across both panels, at the strip's boundary
    trans = sol.regime_transitions()
    if trans:
        z_t = trans[0][0]
        j = int(np.searchsorted(sol.md, z_t))
        z_line = 0.5 * (sol.tvd[j - 1] + sol.tvd[j])
        for ax in (ax_p, ax_fg):
            ax.axhline(z_line, color=ps.BASELINE, lw=0.7, ls=(0, (3, 2)))
        ax_p.annotate(f"slug $\\to$ bubbly\n~{z_t:,.0f} ft",
                      xy=(0.97, z_line), xycoords=("axes fraction", "data"),
                      xytext=(0, -5), textcoords="offset points",
                      ha="right", va="top", fontsize=6.3, color=ps.INK2)

    # formation inlet (bottomhole) guide across all panels incl. the strip
    for ax in (ax_p, ax_fg, ax_rg):
        ax.axhline(sol.tvd[-1], color=ps.BASELINE, lw=0.7, ls=(0, (3, 2)))
    ax_fg.annotate("formation inlet", xy=(0.86, sol.tvd[-1]),
                   xycoords=("axes fraction", "data"), xytext=(0, -5),
                   textcoords="offset points", ha="right", va="top",
                   fontsize=6.3, color=ps.INK2)

    _vertical_regime_strip(ax_rg, sol.tvd, sol.pattern)

    ps.save(fig, "figS2_validation_fe31", record=_record(
        case="data/cases/fe31.yaml",
        oracle="Hasan-Kabir 2018 Field Example 3.1 (BHP 2075 psig published calc)"))


def figS3_validation_sagar():
    from das.io.wellcase import load_named_case
    from das.physics import wellbore as wb

    case = load_named_case("sagar1991")
    sol = wb.solve(case)

    book = {0: 90.2, 1000: 95.1, 2500: 101.3, 5000: 107.7, 5355: 108.0}
    z_book = np.array(sorted(book))
    T_book = np.array([book[z] for z in z_book])
    T_model = np.interp(z_book, sol.tvd, sol.T_f)
    resid = T_model - T_book

    fig, (ax_t, ax_r, ax_rg) = plt.subplots(
        1, 3, figsize=(ps.WIDTH_SINGLE, 3.7), sharey=True,
        gridspec_kw={"width_ratios": [2.6, 1.0, 0.28], "wspace": 0.22})

    # temperature profiles
    ax_t.plot(sol.T_ei, sol.tvd, color=ps.MUTED, lw=1.1, ls=(0, (4, 2)),
              label="geothermal $T_{ei}$")
    ax_t.plot(sol.T_f, sol.tvd, color=ps.COLORS["blue"], lw=1.6,
              label="model $T_f$")
    ax_t.plot(T_book, z_book, "o", color=ps.INK, ms=4.5, zorder=5, ls="none",
              label="published $T_f$\n(Sagar et al. 1991)")
    ax_t.legend(loc="lower left", bbox_to_anchor=(0.02, 0.09),
                fontsize=6.3, handlelength=1.6, frameon=True,
                facecolor="white", edgecolor=ps.BASELINE, framealpha=1.0)
    ax_t.set_xlabel("temperature (°F)")
    ax_t.set_ylabel("measured depth (ft)")
    ax_t.set_ylim(-120, sol.tvd[-1] * 1.05)
    ax_t.invert_yaxis()
    ps.grid(ax_t)

    # residuals at the published depths, with the 0.3 degF claim band
    ax_r.axvspan(-0.3, 0.3, color=ps.SEQ_BLUES[0], alpha=0.45, lw=0)
    ax_r.axvline(0, color=ps.BASELINE, lw=0.7)
    ax_r.plot(resid, z_book, "o", color=ps.COLORS["red"], ms=4, ls="none")
    ax_r.set_xlabel("model error (°F)")
    ax_r.set_xlim(-0.6, 0.6)
    ax_r.set_xticks([-0.5, 0, 0.5])
    ps.grid(ax_r)

    # formation inlet (bottomhole) guide across all panels incl. the strip
    for ax in (ax_t, ax_r, ax_rg):
        ax.axhline(sol.tvd[-1], color=ps.BASELINE, lw=0.7, ls=(0, (3, 2)))
    ax_t.annotate("formation inlet", xy=(0.97, sol.tvd[-1]),
                  xycoords=("axes fraction", "data"), xytext=(0, -5),
                  textcoords="offset points", ha="right", va="top",
                  fontsize=6.3, color=ps.INK2)
    ax_r.text(0.5, 0.42, "±0.3 °F,\nzero fitted\nthermal\nparameters",
              transform=ax_r.transAxes, ha="center", va="center",
              fontsize=6.3, color=ps.INK2)

    _vertical_regime_strip(ax_rg, sol.tvd, sol.pattern)
    # slug interval is too thin for an in-strip label; name it from above,
    # with a hop arrow from the middle of the orange span up to the word
    ax_rg.text(0.5, -180, "slug", ha="center", va="bottom", fontsize=6.2,
               color=ps.INK)
    ax_rg.annotate(
        "", xy=(0.5, -140), xytext=(0.5, 175),
        arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.28",
                        color=ps.MUTED, lw=0.7, shrinkA=1, shrinkB=1,
                        connectionstyle="arc3,rad=-0.4"),
        annotation_clip=False)

    ps.save(fig, "figS3_validation_sagar", record=_record(
        case="data/cases/sagar1991.yaml",
        oracle="Sagar et al. 1991 / H-K Ch 6 Table 6.1 (0.3 degF)"))


# =====================================================================
# Uncertainty study (from the CSV artifacts)
# =====================================================================


# =====================================================================
# Simulated DAS: image, window
# =====================================================================

def _sagar_acoustic_profile():
    from das.io.wellcase import load_named_case
    from das.physics import acoustics, wellbore as wb

    case = load_named_case("sagar1991")
    sol = wb.solve(case)
    return acoustics.sound_speed_profile(sol, case.fluids, case.completion)


def fig08_das_image():
    from das.physics import optics

    prof = _sagar_acoustic_profile()
    n_depth = 600
    grid = np.linspace(prof.md.min(), prof.md.max(), n_depth)
    source = optics.flow_noise_source(grid, f_max=60.0, n_freqs=40,
                                      slope_db_per_decade=-4.0, seed=1)
    img = optics.simulate_das_image(prof.md, prof.c_plus, prof.c_minus,
                                    source=source, n_depth=n_depth,
                                    n_times=512, t_max=1.0, seed=1)

    fig, (ax_w, ax_fk) = plt.subplots(
        1, 2, figsize=(ps.WIDTH_FULL, 3.1),
        gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.50})

    # (a) phase waterfall
    pk = np.percentile(np.abs(img.phase), 98)
    im = ax_w.imshow(img.phase, aspect="auto", cmap=ps.cmap_diverging(),
                     vmin=-pk, vmax=pk,
                     extent=[img.time[0], img.time[-1], img.md[-1], img.md[0]])
    ax_w.set_xlabel("time (s)")
    ax_w.set_ylabel("measured depth (ft)")
    cb = fig.colorbar(im, ax=ax_w, pad=0.02, fraction=0.05)
    cb.set_label("DAS phase (rad)", fontsize=7)
    cb.ax.tick_params(labelsize=6.3)
    cb.outline.set_visible(False)
    ax_w.set_title("Simulated DAS Phase Image", fontsize=7.0,
                   fontweight="bold", color=ps.INK, pad=5)
    ax_w.text(0.5, -0.22, "(a)", transform=ax_w.transAxes, ha="center",
              va="top", fontsize=8, fontweight="bold", color=ps.INK)

    # (b) f-k spectrum of the strain field, with the predicted v± overlaid.
    # Color limits from the in-band (< f_max) region so the ridge has contrast.
    dz = img.md[1] - img.md[0]
    dt = img.time[1] - img.time[0]
    k, f, mag = optics.fk_spectrum(img.strain, dz, dt)
    f_lim, f_band = 66.0, 60.0
    upper = f > 0
    logmag = np.log10(mag[:, upper].T + 1e-9)
    in_band = (f[upper] > 0) & (f[upper] < f_band)
    vmin = np.percentile(logmag[in_band, :], 25)
    vmax = np.percentile(logmag[in_band, :], 99.7)
    pc = ax_fk.pcolormesh(k, f[upper], logmag, cmap=ps.cmap_sequential(),
                          vmin=vmin, vmax=vmax, shading="auto",
                          rasterized=True)
    vp, vm = np.median(prof.c_plus), np.median(prof.c_minus)
    kk = np.linspace(k.min(), 0, 50)
    ax_fk.plot(kk, -vp * kk, color=ps.COLORS["red"], lw=1.0, ls=(0, (5, 3)))
    kk2 = np.linspace(0, k.max(), 50)
    ax_fk.plot(kk2, -vm * kk2, color=ps.COLORS["red"], lw=1.0, ls=(0, (5, 3)))
    ax_fk.axhline(f_band, color=ps.INK2, lw=0.6, ls=(0, (1, 1.5)))
    ax_fk.text(k.min() * 0.96, f_band + 1.0, "source band edge (60 Hz)",
               fontsize=6.0, color=ps.INK2, va="bottom")
    ax_fk.set_ylim(0, f_lim)
    ax_fk.set_xlim(k.min(), k.max())
    ax_fk.text(-0.80 * f_lim / vp, f_lim * 0.52,
               f"predicted $c_+$\n{vp:,.0f} ft/s\n(down-going)", fontsize=6.3,
               color=ps.INK2, ha="right",
               bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.2))
    ax_fk.text(0.80 * f_lim / vp, f_lim * 0.52,
               f"predicted $c_-$\n{abs(vm):,.0f} ft/s\n(up-going)",
               fontsize=6.3, color=ps.INK2, ha="left",
               bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.2))
    ax_fk.set_xlabel("wavenumber $k$ (cycles/ft)")
    ax_fk.set_ylabel("frequency (Hz)")
    cb2 = fig.colorbar(pc, ax=ax_fk, pad=0.02, fraction=0.05)
    cb2.set_label("log$_{10}$ f-k power", fontsize=7)
    cb2.ax.tick_params(labelsize=6.3)
    cb2.outline.set_visible(False)
    ax_fk.set_title("f-k Transform", fontsize=7.0,
                    fontweight="bold", color=ps.INK, pad=5)
    ax_fk.text(0.5, -0.22, "(b)", transform=ax_fk.transAxes, ha="center",
               va="top", fontsize=8, fontweight="bold", color=ps.INK)

    ps.save(fig, "fig08_das_image", record=_record(
        case="data/cases/sagar1991.yaml", seed=1, f_max_hz=60, n_depth=600),
        dpi=ps.DPI_IMAGE)


def fig09_window_resolution():
    """Sliding-window velocity resolution, Eq. 14: Delta_c/c = c/(f L_w)."""
    c = 1300.0
    Lw = np.linspace(100.0, 2000.0, 400)

    fig, ax = plt.subplots(figsize=(ps.WIDTH_SINGLE, 2.9))
    for f, color, dy in ((10.0, ps.SEQ_BLUES[2], -13),
                         (20.0, ps.SEQ_BLUES[4], -13),
                         (40.0, ps.SEQ_BLUES[6], -13)):
        ax.plot(Lw, c / (f * Lw), color=color, lw=1.5)
        x_lbl = 1550.0
        ps.direct_label(ax, x_lbl, c / (f * x_lbl),
                        f"$f$ = {f:.0f} Hz", dx=4, dy=dy)
    ax.axhline(0.10, color=ps.MUTED, lw=0.7, ls=(0, (1, 1.5)))
    ax.text(1930.0, 0.107, "10% resolution", fontsize=6.3, color=ps.INK2,
            ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_xlabel("window length $L_w$ (ft)")
    ax.set_ylabel("velocity resolution $\\Delta_c/c$")
    ax.set_xlim(100.0, 2000.0)
    ax.set_ylim(0.01, 2.0)
    ps.grid(ax)
    ax.text(0.97, 0.90, "$\\Delta_c/c = \\lambda / L_w$\n"
            f"($c$ = {c:,.0f} ft/s)", transform=ax.transAxes, ha="right",
            va="top", fontsize=6.6, color=ps.INK2,
            bbox=dict(fc="white", ec="none", pad=1.5))

    ps.save(fig, "fig09_window_resolution", record=_record(c_ft_s=c))


# =====================================================================
# registry / driver
# =====================================================================
