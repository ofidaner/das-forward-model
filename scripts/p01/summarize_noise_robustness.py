"""Summarize the noise-robustness study (reads results/p01_*.csv).

Gross failure = the added noise moves the estimate by more than FAIL_PCT of
the true speed (noise shift |v_hat - v0| / v > FAIL_PCT), i.e. the slant stack
picks a different peak. Tolerance = the lowest SNR (or CNR) in the grid at
which, at that level and every higher one, at most MAX_FAIL of realizations
fail grossly. It measures what the noise does, separately from the noise-free
error of the estimator.

With 50 realizations the 10% tolerance is a cliff (5 vs 6 failures can move it
by several grid steps), so the summary also reports:
* the bootstrap 5-95% range of each tolerance (realizations resampled with
  replacement, N_BOOT times);
* the 50%-failure level (linear interpolation between grid levels), which is
  stable to a single realization;
* failure-rate curves with Wilson 95% binomial intervals (figure).

Writes results/p01_noise_robustness_summary.md and a working figure
results/noise_robustness.png.
Run from the repo root: python scripts/p01/summarize_noise_robustness.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "results"
FAIL_PCT = 5.0
MAX_FAIL = 0.10
ARCH = ["bubbly", "slug", "high_void"]
CASES = ["white", "corr100", "corr500", "pump", "pump_pause", "pump_muted", "fading"]
N_BOOT = 2000
Z95 = 1.959964


def wilson(k, n, z=Z95):
    """Wilson score interval (lo, hi) for k failures in n trials."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def _fail_matrix(sub, col="noise_shift"):
    """[realization x level] boolean gross-failure matrix, levels descending."""
    m = (sub.assign(f=sub[col] > FAIL_PCT)
         .pivot_table(index="realization", columns="level_db", values="f", aggfunc="first"))
    return m[sorted(m.columns, reverse=True)]


def _tol_from_rates(levels, rates):
    """Vectorized tolerance: rates [n_boot x n_levels], levels descending."""
    ok = np.cumprod(rates <= MAX_FAIL, axis=1).astype(bool)
    n_ok = ok.sum(axis=1)
    out = np.full(rates.shape[0], np.nan)
    has = n_ok > 0
    out[has] = np.asarray(levels)[n_ok[has] - 1]
    return out


def _level50(levels, rates):
    """Level where the failure rate first reaches 50% (descending levels, linear interpolation)."""
    levels = np.asarray(levels, float)
    out = np.full(rates.shape[0], np.nan)
    for i, r in enumerate(rates):
        idx = np.nonzero(r >= 0.5)[0]
        if idx.size == 0:
            continue
        j = idx[0]
        if j == 0:
            out[i] = levels[0]
            continue
        r0, r1 = r[j - 1], r[j]
        out[i] = levels[j - 1] + (0.5 - r0) / (r1 - r0) * (levels[j] - levels[j - 1])
    return out


def boot_stats(sub, col="noise_shift", seed=0):
    """Point tolerance, bootstrap 5-95% tolerance range, 50% level (+ range)."""
    m = _fail_matrix(sub, col)
    lv, F = list(m.columns), m.to_numpy(dtype=float)
    rate = F.mean(axis=0)[None, :]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, F.shape[0], size=(N_BOOT, F.shape[0]))
    br = F[idx].mean(axis=1)
    t_b, l_b = _tol_from_rates(lv, br), _level50(lv, br)
    def rng_(x):
        x = x[~np.isnan(x)]
        return (np.nan, np.nan) if x.size == 0 else (np.percentile(x, 5), np.percentile(x, 95))
    return dict(tol=_tol_from_rates(lv, rate)[0], tol_rng=rng_(t_b),
                l50=_level50(lv, rate)[0], l50_rng=rng_(l_b))


def _fmt_range(lo, hi):
    if np.isnan(lo):
        return "none"
    return f"{lo:+.0f}" if lo == hi else f"{lo:+.0f}..{hi:+.0f}"


def _g(x):
    """Gain cell; above 40 dB the noise is effectively off the signal ridges."""
    return ">40" if x > 40 else f"{x:.1f}"


def tolerance(sub, col="noise_shift"):
    """Lowest level with gross-failure rate <= MAX_FAIL there and above."""
    q = (sub[col] > FAIL_PCT).groupby(sub.level_db).mean().sort_index(ascending=False)
    ok = None
    for lvl, val in q.items():
        if val <= MAX_FAIL:
            ok = lvl
        else:
            break
    return ok


def main():
    df = pd.read_csv(RES / "p01_noise_robustness.csv")
    g = pd.read_csv(RES / "p01_processing_gain.csv")
    ap_path = RES / "p01_aperture.csv"
    ap = pd.read_csv(ap_path) if ap_path.exists() else None
    n_real = df.realization.nunique()
    L = [f"# Velocity-recovery robustness study: summary ({n_real} realizations per archetype)", "",
         f"Gross failure = noise shift |v_hat - v0|/v > {FAIL_PCT:.0f}%. Tolerance = lowest level "
         f"at which <= {int(MAX_FAIL*100)}% of realizations fail grossly, at that level and above. "
         "SNR = 10log10(P_signal/P_noise), per-sample mean-square over the analysed aperture. "
         "Fading is swept in optical CNR (receiver noise on the Eq. 12 fields). "
         f"Eq. 15 stack band {df.f_min.iloc[0]:g} to "
         f"{'Nyquist' if 'f_max_stack' not in df or np.isnan(df.f_max_stack.iloc[0]) else format(df.f_max_stack.iloc[0], 'g') + ' Hz'}"
         f", zero-padding {int(df.pad_k.iloc[0]) if 'pad_k' in df else 1} x "
         f"{int(df.pad_f.iloc[0]) if 'pad_f' in df else 1} (depth x time). "
         "Noise is white to Nyquist (255 Hz); the source occupies 0-30 Hz, so the in-band SNR is "
         "10log10(255/30) = 9.3 dB higher than the quoted full-band SNR.", ""]

    # 1. noise-free error
    nf = df.drop_duplicates(["archetype", "realization"])[["archetype", "c_t", "err_noisefree"]]
    L += ["## 1. Noise-free error |v0 - v|/v (%)", "",
          "| archetype | c_t (ft/s) | median | p90 | max |", "|---|---|---|---|---|"]
    for a in ARCH:
        s = nf[nf.archetype == a]
        L.append(f"| {a} | {s.c_t.iloc[0]:.0f} | {s.err_noisefree.median():.2f} | "
                 f"{s.err_noisefree.quantile(0.9):.2f} | {s.err_noisefree.max():.2f} |")

    # 2. tolerance per case
    L += ["", "## 2. Noise tolerance (dB; SNR, or CNR for fading)", "",
          "| case | " + " | ".join(ARCH) + " |", "|---|" + "---|" * len(ARCH)]
    tol = {}
    for c in CASES:
        cells = []
        for a in ARCH:
            t = tolerance(df[(df.case == c) & (df.archetype == a)])
            tol[(c, a)] = t
            cells.append("none" if t is None else f"{t:+.0f}")
        L.append(f"| {c} | " + " | ".join(cells) + " |")

    # 2b. bootstrap ranges and the 50%-failure level
    L += ["", "## 2b. Tolerance ranges and 50%-failure level (dB)", "",
          f"tol = section 2 value [bootstrap 5-95% range, {N_BOOT} resamples of the realizations]; "
          "L50 = level at which half of the realizations fail grossly (interpolated) [bootstrap range]. "
          "A wide tol range means one or two realizations decide the 10% threshold; L50 is the stable "
          "comparison.", "",
          "| case | " + " | ".join(f"{a} tol [range] / L50 [range]" for a in ARCH) + " |",
          "|---|" + "---|" * len(ARCH)]
    for c in CASES:
        cells = []
        for a in ARCH:
            b = boot_stats(df[(df.case == c) & (df.archetype == a)])
            t = "none" if np.isnan(b["tol"]) else f"{b['tol']:+.0f}"
            l5 = "n/a" if np.isnan(b["l50"]) else f"{b['l50']:+.1f}"
            cells.append(f"{t} [{_fmt_range(*b['tol_rng'])}] / {l5} [{_fmt_range(*b['l50_rng'])}]")
        L.append(f"| {c} | " + " | ".join(cells) + " |")

    # 3. total error at a few levels (white)
    L += ["", "## 3. Total error |v_hat - v|/v (%) for white noise: median [p90]", "",
          "| SNR | " + " | ".join(ARCH) + " |", "|---|" + "---|" * len(ARCH)]
    for lvl in [10, 0, -10, -14, -18, -22, -26]:
        cells = []
        for a in ARCH:
            s = df[(df.case == "white") & (df.archetype == a) & (df.level_db == lvl)].err_total
            cells.append(f"{s.median():.1f} [{s.quantile(0.9):.1f}]")
        L.append(f"| {lvl:+d} | " + " | ".join(cells) + " |")

    # 4. processing gain
    g["G"] = 10 * np.log10(g.s_sig / g.s_noise)
    g["Gpk"] = 10 * np.log10(g.s_sig / g.s_noise_max)
    L += ["", "## 4. Slant-stack processing gain (dB, median over realizations)", "",
          "G = stack energy at the clean-image peak v0, signal over noise, at 0 dB input SNR. "
          ">40 = the noise has essentially no energy on the signal ridges. "
          "G_pk = signal at v0 over the LARGEST noise stack value over all "
          "candidate velocities (what decides a false pick).", "",
          "| case | " + " | ".join(f"{a} G / G_pk" for a in ARCH) + " |",
          "|---|" + "---|" * len(ARCH)]
    for c in [c for c in CASES if c in set(g.case)]:
        cells = []
        for a in ARCH:
            s = g[(g.case == c) & (g.archetype == a)]
            gm, gp = s.G.median(), s.Gpk.median()
            cells.append(f"{_g(gm)} / {_g(gp)}")
        L.append(f"| {c} | " + " | ".join(cells) + " |")

    # 5. fading detail
    fd = df[df.case == "fading"]
    L += ["", "## 5. Fading (Eq. 12 receiver noise): effective phase SNR and faded fraction", "",
          "| CNR | eff. phase SNR (median, dB) | faded samples (%) | gross-failure rate bubbly / slug / high_void (%) |",
          "|---|---|---|---|"]
    for lvl in sorted(fd.level_db.unique(), reverse=True):
        s = fd[fd.level_db == lvl]
        fr = " / ".join(f"{100*(s[s.archetype == a].noise_shift > FAIL_PCT).mean():.0f}" for a in ARCH)
        L.append(f"| {lvl:.0f} | {s.eff_snr_db.median():.1f} | {100*s.faded_frac.median():.2f} | {fr} |")

    # 6. aperture
    if ap is not None:
        L += ["", "## 6. Aperture dependence of the white-noise tolerance (dB)", "",
              "| aperture | samples | 10log10(N) | " + " | ".join(f"{a} tol [range] / L50" for a in ARCH) + " |",
              "|---|---|---|" + "---|" * len(ARCH)]
        for name in ap.aperture.unique():
            s0 = ap[ap.aperture == name]
            n = int(s0.n_samples.iloc[0])
            cells = []
            for a in ARCH:
                b = boot_stats(s0[s0.archetype == a])
                t = "none" if np.isnan(b["tol"]) else f"{b['tol']:+.0f}"
                cells.append(f"{t} [{_fmt_range(*b['tol_rng'])}] / L50 {b['l50']:+.1f}")
            L.append(f"| {name} | {n} | {10*np.log10(n):.1f} | " + " | ".join(cells) + " |")

    text = "\n".join(L) + "\n"
    (RES / "p01_noise_robustness_summary.md").write_text(text)
    print(text)
    _figure(df, g)


def _figure(df, g):
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    colors = {"white": "k", "corr100": "tab:blue", "corr500": "tab:cyan",
              "pump": "tab:red", "pump_pause": "tab:orange", "pump_muted": "tab:green"}
    def curve(ax, s, col, label):
        grp = (s.noise_shift > FAIL_PCT).groupby(s.level_db)
        k, nn = grp.sum().sort_index(), grp.size().sort_index()
        lo, hi = wilson(k.values, nn.values)
        ax.fill_between(k.index, 100 * lo, 100 * hi, color=col, alpha=0.12, lw=0)
        ax.plot(k.index, 100 * k.values / nn.values, "-o", ms=3, color=col, label=label)
    for j, a in enumerate(ARCH):
        ax = axes[0, j]
        for c, col in colors.items():
            curve(ax, df[(df.case == c) & (df.archetype == a)], col, c)
        ax.set_xlabel("SNR (dB)"); ax.set_title(a)
        ax2 = axes[1, j]
        curve(ax2, df[(df.case == "fading") & (df.archetype == a)], "tab:purple", "fading")
        ax2.set_xlabel("optical CNR (dB)")
        for x in (ax, ax2):
            x.axhline(100 * MAX_FAIL, color="0.5", lw=0.8, ls="--")
            x.axhline(50, color="0.5", lw=0.8, ls=":")
            x.invert_xaxis(); x.grid(alpha=0.3); x.set_ylim(-2, 102)
    for x in axes[:, 0]:
        x.set_ylabel(f"gross failures (%, shift > {FAIL_PCT:.0f}%)\nshaded: Wilson 95%")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "noise_robustness.png", dpi=130)
    print("wrote", OUT / "noise_robustness.png")


if __name__ == "__main__":
    main()
