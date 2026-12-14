"""Stack lower edge: 3/T threshold (recommended) vs every non-DC bin, same padded, band-limited stack.

Reads results/p01_noise_robustness.csv (f_min = 2.5/T) and results/p01_noise_robustness_fmin0.csv
(``noise_robustness.py --f-min 0 --tag _fmin0``) and writes results/p01_fmin_comparison.md: noise-free
error, white and fading tolerance, and the fading gross-failure rate at CNR 30 dB.
Run from the repo root: python scripts/p01/compare_fmin.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_noise_robustness import ARCH, FAIL_PCT, boot_stats  # noqa: E402

from das.analysis import provenance  # noqa: E402

RES = Path(__file__).resolve().parents[2] / "results"


def main():
    runs = {"3/T threshold (f_min 2.5 Hz)": pd.read_csv(RES / "p01_noise_robustness.csv"),
            "all non-DC bins (f_min 0)": pd.read_csv(RES / "p01_noise_robustness_fmin0.csv")}
    L = ["# Stack lower edge: 3/T threshold vs all non-DC bins (padded 8 x 16, band to 31 Hz)", "",
         "| stack | quantity | " + " | ".join(ARCH) + " |", "|---|---|" + "---|" * len(ARCH)]
    for name, df in runs.items():
        nf = df.drop_duplicates(["archetype", "realization"])
        L.append(f"| {name} | noise-free median / p90 / max (%) | " + " | ".join(
            f"{s.median():.2f} / {s.quantile(0.9):.2f} / {s.max():.1f}"
            for s in (nf[nf.archetype == a].err_noisefree for a in ARCH)) + " |")
        for case, unit in (("white", "dB SNR"), ("fading", "dB CNR")):
            cells = []
            for a in ARCH:
                b = boot_stats(df[(df.case == case) & (df.archetype == a)])
                cells.append(f"{b['tol']:+.0f} (L50 {b['l50']:+.1f})")
            L.append(f"| {name} | {case} tolerance, {unit} | " + " | ".join(cells) + " |")
        fd = df[(df.case == "fading") & (df.level_db == 30)]
        L.append(f"| {name} | fading gross failures at CNR 30 dB (%) | " + " | ".join(
            f"{100 * (fd[fd.archetype == a].noise_shift > FAIL_PCT).mean():.0f}" for a in ARCH) + " |")
    path = RES / "p01_fmin_comparison.md"
    path.write_text("\n".join(L) + "\n")
    provenance.write_sidecar(provenance.capture(source=__file__, seed=None), path)
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
