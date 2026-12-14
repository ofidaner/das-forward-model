"""Grid refinement, demonstrated separately from iterative convergence.

The pressure integration is first order, so numerical (grid) convergence is checked with a
grid-refinement study, separately from the convergence of the outer iteration.

(1) Producer P-T march (wellbore.solve; explicit first-order pressure march, exact-exponential
    temperature march, Picard outer loop). Cases: Sagar 1991 (= the Fig. 8 producer) and FE 3.1.
    Segments 20 / 40 (paper) / 80 / 160 / 320 / 640. Picard tolerance tightened to 1e-8 so the
    grid error is not masked by the iteration error; the paper tolerance (1e-3) is reported
    separately at the paper grid (iterative convergence).
Observed order p from three successive grids: p = log2(|f_h - f_h/2| / |f_h/2 - f_h/4|).
Output: results/p01_grid_refinement.md (+ provenance sidecar).
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np

from das.analysis import provenance
from das.io.wellcase import load_named_case
from das.physics import acoustics, wellbore as wb

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
SEGMENTS = [20, 40, 80, 160, 320, 640]
REF_MD_FT = 2000.0


def _producer_outputs(case):
    sol = wb.solve(case, max_outer=200, tol=1e-8)
    out = dict(p_bh=sol.p[-1], T_wh=sol.T_f[0], iters=sol.iterations)
    if case.fluids is not None and case.completion is not None:
        try:
            prof = acoustics.sound_speed_profile(sol, case.fluids, case.completion)
            two = sol.f_g > 1e-6
            out["breakout"] = sol.md[two].max() if two.any() else np.nan
            out["c_t_ref"] = float(np.interp(REF_MD_FT, prof.md, prof.c_t))
            out["c_t_wh"] = float(prof.c_t[0])
        except Exception:                                   # FE 3.1 may lack thermal/acoustic inputs
            pass
    return out


def _order(v):
    v = np.asarray(v, dtype=float)
    d1, d2 = abs(v[-3] - v[-2]), abs(v[-2] - v[-1])
    return np.log2(d1 / d2) if d2 > 0 and d1 > 0 else np.nan


def producer_section(L):
    for name in ("sagar1991", "fe31"):
        base = load_named_case(name)
        rows = [(n, _producer_outputs(dataclasses.replace(base, n_segments=n))) for n in SEGMENTS]
        keys = [k for k in rows[0][1] if k != "iters"]
        fine = rows[-1][1]
        L += [f"### {name} (paper grid = {base.n_segments} segments, "
              f"{base.md_total / base.n_segments:.0f} ft)", "",
              "| segments | dMD (ft) | " + " | ".join(keys) + " | Picard iters |",
              "|---|---|" + "---|" * (len(keys) + 1)]
        for n, o in rows:
            L.append(f"| {n} | {base.md_total / n:.1f} | "
                     + " | ".join(f"{o[k]:.2f}" for k in keys) + f" | {o['iters']} |")
        L.append("| rel. change paper grid -> finest | | "
                 + " | ".join(f"{100 * (dict(rows)[base.n_segments][k] - fine[k]) / fine[k]:+.3f}%"
                              for k in keys) + " | |")
        L.append("| observed order (last 3 grids) | | "
                 + " | ".join(f"{_order([o[k] for _, o in rows]):.2f}" for k in keys) + " | |")
        # iterative convergence at the paper grid: paper tol vs tight tol
        s_paper = wb.solve(base)
        s_tight = wb.solve(base, max_outer=200, tol=1e-8)
        L += ["", f"Iterative convergence at the paper grid: tol 1e-3 ({s_paper.iterations} iters) vs "
              f"1e-8 ({s_tight.iterations} iters): max |dp| = "
              f"{np.max(np.abs(s_paper.p - s_tight.p)):.2e} psi, max |dT| = "
              f"{np.max(np.abs(s_paper.T_f - s_tight.T_f)):.2e} degF.", ""]




def main():
    L = ["# Grid refinement", ""]
    producer_section(L)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "p01_grid_refinement.md"
    path.write_text("\n".join(L) + "\n")
    provenance.write_sidecar(provenance.capture(source=__file__, seed=None, extra={
        "segments": SEGMENTS}), path)
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
