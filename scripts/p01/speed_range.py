"""Speed-range x gauge-length study (backs the paper's interrogator-settings recommendation).

Extends the three archetypes (2,400 / 1,200 / 600 ft/s) to the full tube-wave speed range of
the paper's simulated producer (Fig. 8): single-phase liquid c_t = 3,830 ft/s (below the
bubblepoint) down to 232 ft/s at the wellhead. Each speed is run at three gauge lengths
(10 / 5 / 2 m = 32.8 / 16.4 / 6.6 ft) to show how the gauge length trades against the slowest speeds.

Same estimator, stack settings and realization scheme as noise_robustness.py (Eq. 15 stack
over 3/T..31 Hz with 8 x 16 zero-padding; new source + fibre + noise per realization). Depth grid refined to 1,500 samples (3.3 ft) so the
slowest ridge (k = 30/232 = 0.13 cyc/ft) stays under the spatial Nyquist limit (0.15 cyc/ft).
Pulse length fixed at 8 ft for every gauge.

Reported per (speed, gauge): noise-free error |v0 - v|/v (median, p90, max) and the white-noise
tolerance (lowest SNR with <= 10% gross failures, |v_hat - v0| > 5%, at that level and above).

Output: results/p01_speed_range.csv (+ provenance sidecar).
Run from the repo root: python scripts/p01/speed_range.py [--n 50]
Record-length check of the wellhead case (text after Eq. 15: 1 s against 2 s of data):
    python scripts/p01/speed_range.py --record-length
    -> results/p01_speed_record_length.md
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from das.analysis import provenance
from das.physics import noise, optics

RESULTS = Path(__file__).resolve().parents[2] / "results"

SPEEDS = [("liquid", 3830.0), ("bubbly", 2400.0), ("slug", 1200.0),
          ("high_void", 600.0), ("wellhead", 232.0)]
GAUGES_FT = [32.8, 16.4, 6.6]
V_ADVECT = 8.0
MD_TOTAL = 5000.0
N_DEPTH = 1500
N_TIMES = 512
T_MAX = 1.0
F_MAX = 30.0
N_FREQS = 40
PULSE_FT = 8.0
N_V = 960
F_MIN = 2.5                    # Eq. 15 threshold = 2.5/T, first kept bin 3/T
F_MAX_STACK = 31.0             # upper stack edge (Hz) = source band edge
PAD_K, PAD_F = 8, 16           # zero-padding factors (depth, time)
N_SCATTERERS = 8000
SNR_GRID = [10, 5, 0, -4, -8, -10, -12, -14, -16, -18, -20, -22, -24, -26, -28, -30, -32, -36]


def _one(args):
    arch, c_t, gauge, r = args
    md_full = np.linspace(0.0, MD_TOTAL, N_DEPTH)
    m = 0.5 * gauge + 0.5 * PULSE_FT
    keep = (md_full - m >= 0.0) & (md_full + m <= MD_TOTAL)
    md = md_full[keep]
    src = optics.flow_noise_source(md_full, f_max=F_MAX, n_freqs=N_FREQS,
                                   slope_db_per_decade=-4.0, seed=r)
    img = optics.simulate_das_image(
        md_full, np.full(N_DEPTH, c_t + V_ADVECT), np.full(N_DEPTH, V_ADVECT - c_t),
        source=src, n_depth=N_DEPTH, n_times=N_TIMES, t_max=T_MAX, seed=r,
        scatterer_seed=50_000 + r, L_G_ft=gauge, pulse_length_ft=PULSE_FT,
        n_scatterers=N_SCATTERERS)
    dz, dt = md[1] - md[0], img.time[1] - img.time[0]
    clean = img.phase[keep]
    v_true = c_t + V_ADVECT
    vg = np.linspace(0.05 * 2.5 * c_t, 2.5 * c_t, N_V)

    def vd(x):
        return float(vg[np.argmax(optics.slant_stack(
            x, dz, dt, vg, f_min=F_MIN, f_max=F_MAX_STACK, pad_k=PAD_K, pad_f=PAD_F))])

    v0 = vd(clean)
    n_unit = noise.white_noise(clean.shape, seed=10_000 + r)
    rows = []
    for snr in SNR_GRID:
        noisy = clean + noise.scale_to_snr(clean, n_unit, snr)
        rows.append(dict(archetype=arch, c_t=c_t, gauge_ft=gauge, realization=r,
                         v_true=v_true, v0=v0, level_db=snr, v_hat=vd(noisy)))
    return rows


def _record_length(args):
    """Noise-free speed error of the wellhead case for one (gauge, realization, record length).
    Same seeds, channels, pulse, source, time step, padding and search grid as ``_one``; only the
    record length changes. Returns the error with the stack start held at F_MIN (2.5 Hz) and with
    the start scaled as F_MIN / T (Eq. 15 as written)."""
    gauge, r, T = args
    c_t = dict(SPEEDS)["wellhead"]
    md_full = np.linspace(0.0, MD_TOTAL, N_DEPTH)
    m = 0.5 * gauge + 0.5 * PULSE_FT
    keep = (md_full - m >= 0.0) & (md_full + m <= MD_TOTAL)
    md = md_full[keep]
    src = optics.flow_noise_source(md_full, f_max=F_MAX, n_freqs=N_FREQS,
                                   slope_db_per_decade=-4.0, seed=r)
    img = optics.simulate_das_image(
        md_full, np.full(N_DEPTH, c_t + V_ADVECT), np.full(N_DEPTH, V_ADVECT - c_t),
        source=src, n_depth=N_DEPTH, n_times=int(round(N_TIMES * T / T_MAX)), t_max=T, seed=r,
        scatterer_seed=50_000 + r, L_G_ft=gauge, pulse_length_ft=PULSE_FT,
        n_scatterers=N_SCATTERERS)
    dz, dt = md[1] - md[0], img.time[1] - img.time[0]
    v_true = c_t + V_ADVECT
    vg = np.linspace(0.05 * 2.5 * c_t, 2.5 * c_t, N_V)
    out = dict(gauge_ft=gauge, realization=r, T=T)
    for name, f_min in (("fixed", F_MIN), ("scaled", F_MIN * T_MAX / T)):
        v0 = float(vg[np.argmax(optics.slant_stack(
            img.phase[keep], dz, dt, vg, f_min=f_min, f_max=F_MAX_STACK, pad_k=PAD_K, pad_f=PAD_F))])
        out[f"err_{name}"] = 100 * abs(v0 - v_true) / v_true
    return out


def record_length_check(n, workers, lengths=(1.0, 2.0, 4.0)):
    """Wellhead case (232 ft/s), three gauges, record lengths of 1, 2 and 4 s, noise-free.
    Output: results/p01_speed_record_length.md (+ provenance sidecar)."""
    jobs = [(g, r, T) for T in lengths for g in GAUGES_FT for r in range(n)]
    with Pool(workers) as pool:
        df = pd.DataFrame(pool.map(_record_length, jobs, chunksize=2))
    L = ["# Speed error against record length, wellhead case (232 ft/s), noise-free", "",
         f"{n} realizations per cell. Same seeds, channels (1,500 over 5,000 ft), pulse (8 ft), source "
         "band (0 to 30 Hz), time step, zero-padding (8 x 16) and search grid as the speed study of "
         "Fig. 11. Only the record length changes. Cells are the median / 90th-percentile speed "
         "error in percent.", ""]
    for name, title in (("fixed", f"Stack start held at {F_MIN} Hz"),
                        ("scaled", f"Stack start scaled as {F_MIN}/T (Eq. 15 as written)")):
        L += [f"## {title}", "", "| Gauge | " + " | ".join(f"{T:g} s" for T in lengths) + " |",
              "|---|" + "---|" * len(lengths)]
        for g in GAUGES_FT:
            cells = []
            for T in lengths:
                e = df[(df.gauge_ft == g) & (df["T"] == T)][f"err_{name}"]
                cells.append(f"{e.median():.2f} / {e.quantile(0.9):.2f}")
            L.append(f"| {g / 3.2808:.0f} m | " + " | ".join(cells) + " |")
        L.append("")
    path = RESULTS / "p01_speed_record_length.md"
    path.write_text("\n".join(L))
    rec = provenance.capture(source=__file__, seed=None, extra={
        "n_realizations": n, "record_lengths_s": list(lengths), "gauges_ft": GAUGES_FT,
        "c_t": dict(SPEEDS)["wellhead"], "f_min_hz": F_MIN, "f_max_stack_hz": F_MAX_STACK,
        "pad_k": PAD_K, "pad_f": PAD_F})
    provenance.write_sidecar(rec, path)
    print("wrote", path)
    print("\n".join(L))


def _tolerance(g):
    """Lowest SNR with <= 10% gross failures at that level and every level above it."""
    fail = g.groupby("level_db").apply(lambda s: (s.noise_shift > 5).mean(),
                                       include_groups=False).sort_index(ascending=False)
    tol = np.nan
    for lvl, fr in fail.items():
        if fr > 0.10:
            break
        tol = lvl
    return tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--record-length", action="store_true",
                    help="run only the record-length check of the wellhead case (1, 2 and 4 s)")
    a = ap.parse_args()
    if a.record_length:
        return record_length_check(a.n, a.workers)
    jobs = [(arch, c_t, g, r) for arch, c_t in SPEEDS for g in GAUGES_FT for r in range(a.n)]
    with Pool(a.workers) as pool:
        out = pool.map(_one, jobs, chunksize=2)
    df = pd.DataFrame([x for o in out for x in o])
    df["err_noisefree"] = 100 * (df.v0 - df.v_true).abs() / df.v_true
    df["noise_shift"] = 100 * (df.v_hat - df.v0).abs() / df.v_true

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "p01_speed_range.csv"
    df.to_csv(path, index=False)
    rec = provenance.capture(source=__file__, seed=None, extra={
        "n_realizations": a.n, "speeds": SPEEDS, "gauges_ft": GAUGES_FT, "pulse_ft": PULSE_FT,
        "n_depth": N_DEPTH, "f_min_hz": F_MIN,
        "f_max_stack_hz": F_MAX_STACK, "pad_k": PAD_K, "pad_f": PAD_F, "snr_grid": SNR_GRID})
    provenance.write_sidecar(rec, path)
    print("wrote", path)

    print(f"\n{'speed':>10} {'c_t':>6} {'L_G':>5} {'c/L_G':>6} | {'med':>5} {'p90':>5} {'max':>5} | tol_dB")
    for (arch, c_t, gauge), g in df.groupby(["archetype", "c_t", "gauge_ft"], sort=False):
        e = g.drop_duplicates("realization").err_noisefree
        print(f"{arch:>10} {c_t:6.0f} {gauge:5.1f} {c_t / gauge:6.1f} | {e.median():5.1f} "
              f"{e.quantile(0.9):5.1f} {e.max():5.1f} | {_tolerance(g)}")


if __name__ == "__main__":
    sys.exit(main())
