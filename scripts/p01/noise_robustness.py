"""Noise robustness of the slant-stack speed estimate (processing gain,
correlated pump/pause noise, fading dropouts, SNR statistics).

A statistical test, rather than a single white-noise realization:

* every realization draws a NEW signal (source phases) and a NEW fibre
  (Rayleigh scatterers), plus new noise;
* noise cases: white (baseline), spatially correlated (100 ft, 500 ft),
  surface pump interferer (shallow, steel-borne, fully correlated), pump plus a
  common-mode pumping pause, and receiver noise at the backscatter-field level
  (Eq. 12 fading dropouts, swept in optical CNR);
* SNR = 10 log10(P_signal / P_noise), per-sample mean-square powers over the
  analysed aperture (see ``das.physics.noise``);
* processing gain of the slant stack measured directly per noise case;
* aperture study: the white-noise tolerance for smaller depth/time apertures
  (all realizations, one noise field per realization scaled across levels, as in the main study).

Recommended stack settings:
* band F_MIN..F_MAX_STACK = 2.5/T .. 31 Hz: drops the first two non-DC bins (first
  kept bin 3/T) and stops at the upper edge of the source band (lines to ~30.3 Hz),
  so white noise above the source band (to Nyquist, 255 Hz) is not summed;
* zero-padding PAD_K x PAD_F = 8 x 16 (depth x time) before the f-k transform, so
  the ridge is read on a fine (k, f) grid rather than quantized to the native
  1/(nz dz) and 1/T bins. Padding adds no information.
``--f-min 0 --f-max 0 --pad-k 1 --pad-f 1`` gives the plain full-band, unpadded stack
(for comparison).

Pump-pause rows: the signal is gated by the pause, so the SNR is normalized to the
GATED clean signal and v0 is the estimate on the gated clean image (the noise
shift then measures the noise alone, not the gating).

Two quantities are reported separately:
  noise-free error  |v0 - v| / v    (v0 = estimate on the clean image)
  noise shift       |v_hat - v0| / v    (what the added noise does)
and the total error |v_hat - v| / v.

Channels whose gauge-end pulse windows extend past the fibre ends are dropped
(edge artifact: an empty Rayleigh window has no defined phase).

Outputs: results/p01_noise_robustness.csv, results/p01_processing_gain.csv,
results/p01_aperture.csv (each + provenance sidecar).
Run from the repo root: python scripts/p01/noise_robustness.py [--quick]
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

ARCHETYPES = [("bubbly", 2400.0), ("slug", 1200.0), ("high_void", 600.0)]
V_ADVECT = 8.0
MD_TOTAL = 5000.0
N_DEPTH = 600
N_TIMES = 512
T_MAX = 1.0
F_MAX = 30.0
N_FREQS = 40
GAUGE_FT = optics.DEFAULT_GAUGE_LENGTH_FT
PULSE_FT = 8.0
N_V = 960                      # velocity grid: ~0.25% of c_t per step
F_MIN = 2.5                    # Eq. 15 stack threshold (Hz) = 2.5/T: drops the first two non-DC
                               # bins, first kept bin = 3/T. 0 = no threshold (all f > 0)
F_MAX_STACK = 31.0             # upper stack edge (Hz) = source band edge (F_MAX + 1/T); 0 = Nyquist
PAD_K, PAD_F = 8, 16           # zero-padding factors (depth, time) before the f-k transform

SNR_GRID = [10, 5, 0, -4, -8, -10, -12, -14, -16, -18, -20, -22, -24, -26, -28, -30, -32, -36]
CNR_GRID = [40, 36, 33, 30, 28, 26, 24, 22, 20, 18, 15, 12, 10]
CASES = ["white", "corr100", "corr500", "pump", "pump_pause", "pump_muted"]
MUTE_FT = 1500.0               # pump_muted: analyse only MD >= this (3 decay lengths)
APERTURES = [("full", 1.0, 1.0), ("half_depth", 0.5, 1.0), ("quarter_depth", 0.25, 1.0),
             ("half_time", 1.0, 0.5), ("half_both", 0.5, 0.5)]


def _grid():
    md = np.linspace(0.0, MD_TOTAL, N_DEPTH)
    m = 0.5 * GAUGE_FT + 0.5 * PULSE_FT
    keep = (md - m >= 0.0) & (md + m <= MD_TOTAL)
    return md, keep


def _v_grid(c_t):
    c_max = 2.5 * c_t
    return np.linspace(0.05 * c_max, c_max, N_V)


def _stack(image, dz, dt, vg, f_min, stack):
    return optics.slant_stack(image, dz, dt, vg, f_min=f_min, **stack)


def _vdown(image, dz, dt, vg, f_min, stack):
    return float(vg[np.argmax(_stack(image, dz, dt, vg, f_min, stack))])


def _noise_field(case, md, times, shape, dz, seed):
    nz, nt = shape
    if case == "white":
        return noise.white_noise(shape, seed)
    if case == "corr100":
        return noise.spatially_correlated_noise(nz, nt, dz, 100.0, seed)
    if case == "corr500":
        return noise.spatially_correlated_noise(nz, nt, dz, 500.0, seed)
    if case in ("pump", "pump_pause", "pump_muted"):
        return noise.surface_pump_noise(md, times, seed=seed)
    raise ValueError(case)


def _one(args):
    """All cases for one (archetype, realization)."""
    arch, c_t, r, quick, f_min, stack = args
    md_full, keep = _grid()
    md = md_full[keep]
    src = optics.flow_noise_source(md_full, f_max=F_MAX, n_freqs=N_FREQS,
                                   slope_db_per_decade=-4.0, seed=r)
    img = optics.simulate_das_image(
        md_full, np.full(N_DEPTH, c_t + V_ADVECT), np.full(N_DEPTH, V_ADVECT - c_t),
        source=src, n_depth=N_DEPTH, n_times=N_TIMES, t_max=T_MAX, seed=r,
        scatterer_seed=50_000 + r, L_G_ft=GAUGE_FT, pulse_length_ft=PULSE_FT,
        keep_fields=True)
    times = img.time
    dz, dt = md[1] - md[0], times[1] - times[0]
    clean = img.phase[keep]
    v_true = c_t + V_ADVECT
    vg = _v_grid(c_t)
    def vd(x):
        return _vdown(x, dz, dt, vg, f_min, stack)

    def vs(x, v):
        return _stack(x, dz, dt, v, f_min, stack)

    v0 = vd(clean)
    gate = noise.pause_gate(times)
    rows, gains, aps = [], [], []
    base = dict(archetype=arch, c_t=c_t, v_true=v_true, realization=r, v0=v0, f_min=f_min,
                f_max_stack=stack["f_max"] or np.nan, pad_k=stack["pad_k"], pad_f=stack["pad_f"])

    for ci, case in enumerate(CASES):
        n_unit = _noise_field(case, md, times, clean.shape, dz, seed=10_000 * (ci + 1) + r)
        sig = clean * gate[None, :] if case == "pump_pause" else clean
        nz_field = n_unit * gate[None, :] if case == "pump_pause" else n_unit
        # pump_pause: reference = the gated clean signal (SNR normalization and v0).
        v0s = vd(sig) if case == "pump_pause" else v0
        # processing gain at SNR_in = 0 dB (cross terms average out over realizations).
        # Signal and noise are both read at the clean-image peak v0, not at v_true: the
        # noise-free bias can put v0 a few % off v_true, where a sharp ridge is much weaker.
        n0 = noise.scale_to_snr(sig, nz_field, 0.0)
        s_sig = vs(sig, [v0s])[0]
        s_noise = vs(n0, [v0s])[0]
        s_noise_all = vs(n0, vg)
        gains.append(dict(base, case=case, s_sig=s_sig, s_noise=s_noise,
                          s_noise_max=float(s_noise_all.max())))
        # pump_muted: same interferer, SNR set on the full aperture, but the
        # estimate uses only MD >= MUTE_FT and is compared with the clean
        # estimate on that same muted aperture.
        rsel = md >= MUTE_FT if case == "pump_muted" else slice(None)
        v0c = vd(clean[rsel]) if case == "pump_muted" else v0s
        for snr in SNR_GRID:
            noisy = sig + noise.scale_to_snr(sig, nz_field, snr)
            rows.append(dict(base, case=case, level_db=snr, level_kind="snr",
                             eff_snr_db=float(snr), faded_frac=np.nan, v0=v0c,
                             v_hat=vd(noisy[rsel])))

    p_clean = np.mean(clean ** 2)
    for cnr in CNR_GRID:
        ph, ff = noise.fading_phase(img, cnr, seed=90_000 + r, rows=keep)
        ph = ph[keep]
        eff = 10 * np.log10(p_clean / np.mean((ph - clean) ** 2))
        rows.append(dict(base, case="fading", level_db=cnr, level_kind="cnr",
                         eff_snr_db=float(eff), faded_frac=ff,
                         v_hat=vd(ph)))

    if not quick:
        nz, nt = clean.shape
        for name, fz, ft in APERTURES:
            hz, ht = int(round(nz * fz)), int(round(nt * ft))
            z0 = (nz - hz) // 2
            sub = clean[z0:z0 + hz, :ht]
            fm = f_min / ft                      # threshold scales as 1/T with the record length
            v0a = _vdown(sub, dz, dt, vg, fm, stack)
            # Same white field as the "white" case, cut to the aperture (nested design), so the
            # "full" row reproduces the main white-noise tolerance exactly.
            n_full = noise.white_noise(clean.shape, seed=10_000 * (CASES.index("white") + 1) + r)
            n_unit = n_full[z0:z0 + hz, :ht]                          # one field, scaled per level
            n0 = noise.scale_to_snr(sub, n_unit, 0.0)
            s_sig = _stack(sub, dz, dt, [v0a], fm, stack)[0]
            s_n = _stack(n0, dz, dt, [v0a], fm, stack)[0]
            s_nmax = _stack(n0, dz, dt, vg, fm, stack).max()
            gains.append(dict(base, case=f"aperture_{name}", n_samples=hz * ht,
                              s_sig=s_sig, s_noise=s_n, s_noise_max=float(s_nmax)))
            for snr in SNR_GRID:
                noisy = sub + noise.scale_to_snr(sub, n_unit, snr)
                aps.append(dict(base, aperture=name, n_samples=hz * ht, v0=v0a,
                                level_db=snr, v_hat=_vdown(noisy, dz, dt, vg, fm, stack)))
    return rows, gains, aps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="4 realizations, no aperture study")
    ap.add_argument("--n", type=int, default=50, help="realizations per archetype")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--f-min", type=float, default=F_MIN,
                    help="lowest stack frequency, Hz (0 = stack every non-DC bin)")
    ap.add_argument("--f-max", type=float, default=F_MAX_STACK,
                    help="highest stack frequency, Hz (0 = stack to Nyquist)")
    ap.add_argument("--pad-k", type=int, default=PAD_K, help="zero-padding factor in depth")
    ap.add_argument("--pad-f", type=int, default=PAD_F, help="zero-padding factor in time")
    ap.add_argument("--tag", default="", help="suffix for the output file names")
    a = ap.parse_args()
    n = 4 if a.quick else a.n
    stack = dict(f_max=a.f_max or None, pad_k=a.pad_k, pad_f=a.pad_f)
    jobs = [(arch, c_t, r, a.quick, a.f_min, stack) for arch, c_t in ARCHETYPES for r in range(n)]
    with Pool(a.workers) as pool:
        out = pool.map(_one, jobs, chunksize=1)
    rows = [x for o in out for x in o[0]]
    gains = [x for o in out for x in o[1]]
    aps = [x for o in out for x in o[2]]

    df = pd.DataFrame(rows)
    for d in (df,):
        d["err_total"] = 100 * (d.v_hat - d.v_true).abs() / d.v_true
        d["err_noisefree"] = 100 * (d.v0 - d.v_true).abs() / d.v_true
        d["noise_shift"] = 100 * (d.v_hat - d.v0).abs() / d.v_true
    gdf = pd.DataFrame(gains)
    adf = pd.DataFrame(aps)
    if len(adf):
        adf["noise_shift"] = 100 * (adf.v_hat - adf.v0).abs() / adf.v_true
        adf["err_total"] = 100 * (adf.v_hat - adf.v_true).abs() / adf.v_true

    RESULTS.mkdir(exist_ok=True)
    tag = ("_quick" if a.quick else "") + a.tag
    rec = provenance.capture(source=__file__, seed=None, extra={
        "n_realizations": n, "snr_grid": SNR_GRID, "cnr_grid": CNR_GRID,
        "gauge_ft": GAUGE_FT, "pulse_ft": PULSE_FT, "n_c": N_V, "f_min_hz": a.f_min,
        "f_max_stack_hz": a.f_max, "pad_k": a.pad_k, "pad_f": a.pad_f,
        "snr_definition": "10log10(mean-square clean phase / mean-square added noise), per sample over the analysed aperture"})
    for frame, name in [(df, "p01_noise_robustness"), (gdf, "p01_processing_gain"),
                        (adf, "p01_aperture")]:
        if len(frame):
            path = RESULTS / f"{name}{tag}.csv"
            frame.to_csv(path, index=False)
            provenance.write_sidecar(rec, path)
            print("wrote", path)


if __name__ == "__main__":
    sys.exit(main())
