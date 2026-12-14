"""Tube-wave wall compliance: where does the real tube-wave speed sit between the
free-pipe Korteweg value (paper Eq. 9) and the rigid-wall limit (c_m)?

Quasi-static layered-wall model (das.physics.tube_wall). SI internally. Moduli ranges below are a
SENSITIVITY ENVELOPE (soft to stiff cement and rock); the paper quotes only bracket/sign
statements that hold for any bonded elastic surround.

Configurations
  A. Single column in cemented casing (field-type lateral): 5.5-in. 20-lbm/ft casing, 8.5-in. hole,
     water inside.
  B. Production up tubing inside cemented casing (Sagar 1991 and FE 3.1 geometries; Sagar also with a
     standard 2-7/8-in. tubing wall): two coupled columns; annulus liquid or gas; the tubing fluid is
     the model's mixture at three depths of the Sagar solution (gassy, transition, liquid). The tubing
     wall uses the exact Lame terms, axially free (plane stress) and constrained (plane strain).
  C. Visibility of the tubing mode to a cable cemented behind the casing.
  D. Partly gas-cut annulus: annulus gas fraction swept between the water and gas
     endpoints (Wood mixing). Near the point where the annulus column speed crosses the tubing column
     speed the two modes hybridize, so the pure-fluid endpoints are NOT a bound for a liquid or gas-cut
     annulus. The synthetic production cases therefore assume a gas-filled (pumped-off) annulus, for
     which Eq. 9 holds closely.

Output: results/p01_wall_compliance.md (+ provenance sidecar).
Run from the repo root: python scripts/p01/wall_compliance_study.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

from das.analysis import provenance
from das.io.wellcase import load_named_case
from das.physics import acoustics as ac, wellbore as wb
from das.physics.tube_wall import (Layer, coupled_tube_wave_speeds, free_tube_area_compliances,
                                   layered_area_compliance, tube_wave_speed)

RESULTS = Path(__file__).resolve().parents[2] / "results"
IN = 0.0254
FT = 0.3048
E_ST, NU_ST = 207e9, 0.30
K_W, RHO_W = 2.25e9, 1000.0
# sensitivity envelope (deliberately wide, soft to stiff): cement Young's modulus and Poisson, formation shear modulus
E_CEM = (1e9, 3e9, 7e9, 15e9)
NU_CEM = 0.2
MU_ROCK = (1e9, 3e9, 7e9, 15e9)
NU_ROCK = 0.25
LBM_FT3 = 16.018463          # kg/m3 per lbm/ft3


def eq9_free(a, h, E=E_ST):
    """Paper Eq. 9 compliance d/(E h) with d = inner diameter (thin wall, plane stress)."""
    return 2 * a / (E * h)


def tubing_walls(rt, rto):
    """Exact Lame tubing compliance triples, axially free and constrained."""
    return [free_tube_area_compliances(rt, rto, E_ST, NU_ST, pl) for pl in ("stress", "strain")]


def casing_layers(r_ci, r_co, r_wb, E_cem, mu_rock, bonded=True):
    if not bonded:
        return [Layer(r_co, E_ST, NU_ST)]
    return [Layer(r_co, E_ST, NU_ST), Layer(r_wb, E_cem, NU_CEM),
            Layer(np.inf, 2 * mu_rock * (1 + NU_ROCK), NU_ROCK)]


def config_A(L):
    r_ci, r_co, r_wb = 4.778 / 2 * IN, 5.5 / 2 * IN, 8.5 / 2 * IN
    c_m = np.sqrt(K_W / RHO_W)
    free9 = tube_wave_speed(c_m, RHO_W, eq9_free(r_ci, r_co - r_ci), 1.0)
    free_lame_ps = tube_wave_speed(c_m, RHO_W, layered_area_compliance(r_ci, [Layer(r_co, E_ST, NU_ST)], "stress"), 1.0)
    free_lame_pe = tube_wave_speed(c_m, RHO_W, layered_area_compliance(r_ci, [Layer(r_co, E_ST, NU_ST)], "strain"), 1.0)
    L += ["## A. Single column, water in cemented 5.5-in. casing (8.5-in. hole)", "",
          f"c_m = {c_m:.0f} m/s. Free pipe: Eq. 9 thin wall {free9:.0f} m/s; exact Lame plane stress "
          f"{free_lame_ps:.0f}; plane strain {free_lame_pe:.0f}. Rigid wall = c_m.", "",
          "Bonded casing + cement + rock (plane strain), c_t in m/s and position in the bracket "
          "(0 = Eq. 9 free pipe, 1 = rigid):", "",
          "| E_cement GPa \\ mu_rock GPa | " + " | ".join(f"{m / 1e9:g}" for m in MU_ROCK) + " |",
          "|---|" + "---|" * len(MU_ROCK)]
    vals = []
    for Ec in E_CEM:
        row = []
        for mu in MU_ROCK:
            C = layered_area_compliance(r_ci, casing_layers(r_ci, r_co, r_wb, Ec, mu))
            ct = tube_wave_speed(c_m, RHO_W, C, 1.0)
            pos = (ct - free9) / (c_m - free9)
            vals.append((ct - free9) / free9)
            row.append(f"{ct:.0f} ({pos:.2f}, {100 * (ct - free9) / free9:+.1f}%)")
        L.append(f"| {Ec / 1e9:g} | " + " | ".join(row) + " |")
    L += ["", f"Bonded range vs Eq. 9: {100 * min(vals):+.1f}% to {100 * max(vals):+.1f}%; "
          f"rigid limit {100 * (c_m - free9) / free9:+.1f}%. Debonded (microannulus) -> free pipe.", ""]
    return dict(free9=free9, c_m=c_m, lo=min(vals), hi=max(vals))


def sagar_states():
    case = load_named_case("sagar1991")
    sol = wb.solve(case)
    prof = ac.sound_speed_profile(sol, case.fluids, case.completion)
    md = np.asarray(sol.md)
    out = []
    for target in (2700.0, 3500.0, 4950.0):
        i = int(np.argmin(abs(md - target)))
        out.append((float(md[i]), float(prof.c_m[i]) * FT, float(sol.rho_m[i]) * LBM_FT3))
    return out


GEOMS = {   # name: (tubing ID, tubing OD, casing ID, casing OD, hole) in inches
    "Sagar (published tubing 2.875/3.00)": (2.875, 3.00, 6.46, 7.00, 9.00),
    "Sagar (standard 2-7/8 tubing 2.441/2.875)": (2.441, 2.875, 6.46, 7.00, 9.00),
    "FE 3.1 (2.99/3.5)": (2.99, 3.5, 6.0, 6.625, 8.0),
}
ANNULUS = {"liquid (water)": (K_W, RHO_W), "gas (~1,000 psi)": (1.3 * 6.9e6, 60.0)}


def config_B(L, states):
    L += ["## B. Production up tubing inside cemented casing (two coupled columns)", "",
          "Tubing fluid = Sagar model mixture at three depths. Tubing wall = exact Lame terms, axially free "
          "(plane stress) and constrained (plane strain); both enter the range. "
          "Casing wall = bonded casing + cement + rock over the full envelope, or debonded (free casing). "
          "Reported: the TUBING-DOMINATED mode speed (largest tubing energy share) relative to Eq. 9 free "
          "tubing, its range over the envelope, and the min tubing share of that mode.", ""]
    summary = []
    for gname, (dti, dto, dci, dco, dwb) in GEOMS.items():
        rt, rto, rci, rco, rwb = (x / 2 * IN for x in (dti, dto, dci, dco, dwb))
        Ct = eq9_free(rt, rto - rt)
        L += [f"### {gname}", "",
              "| MD ft | c_m m/s | Eq. 9 free tubing | rigid (c_m) vs Eq. 9 | annulus | tubing mode vs Eq. 9 (range) | other mode m/s | min tubing share |",
              "|---|---|---|---|---|---|---|---|"]
        for md, c_m, rho in states:
            K1 = rho * c_m**2
            free = tube_wave_speed(c_m, rho, Ct, 1.0)
            for aname, (K2, rho2) in ANNULUS.items():
                rel, other, share = [], [], []
                for Ctub, (Ec, mu, bonded) in itertools.product(tubing_walls(rt, rto), itertools.chain(
                        ((Ec, mu, True) for Ec in E_CEM for mu in MU_ROCK), [(0, 0, False)])):
                    Co = layered_area_compliance(rci, casing_layers(rci, rco, rwb, Ec, mu, bonded))
                    m = coupled_tube_wave_speeds(rt, Ctub, K1, rho, rci, Co, K2, rho2, r_t_out=rto)
                    i = int(np.argmax(m.tubing_share))
                    rel.append((m.speeds[i] - free) / free)
                    other.append(m.speeds[1 - i])
                    share.append(m.tubing_share[i])
                L.append(f"| {md:.0f} | {c_m:.0f} | {free:.0f} | {100 * (c_m - free) / free:+.1f}% | {aname} | "
                         f"{100 * min(rel):+.1f}% to {100 * max(rel):+.1f}% | {min(other):.0f}-{max(other):.0f} | "
                         f"{min(share):.2f} |")
                summary.append((gname, md, aname, min(rel), max(rel), (c_m - free) / free))
        L.append("")
    return summary


def config_C(L, states):
    """Visibility to a cable cemented behind the casing: the casing (and the cable) responds to the
    ANNULUS pressure, so report p_annulus / p_tubing of the tubing-dominated mode."""
    L += ["## C. What a cable cemented behind the casing sees (tubing completion)", "",
          "Casing responds to the annulus pressure only (the tubing does not touch it). Ratio "
          "p_annulus / p_tubing of the TUBING-dominated mode, Sagar casing, standard 2-7/8-in. tubing, "
          "bonded casing with E_cement 7 GPa and mu_rock 7 GPa (other envelope points change the ratio "
          "little; see the range column).", "",
          "| MD ft | annulus | tubing-mode speed m/s | p_annulus/p_tubing | range over envelope |",
          "|---|---|---|---|---|"]
    rt, rto, rci, rco, rwb = (x / 2 * IN for x in (2.441, 2.875, 6.46, 7.00, 9.00))
    Ct = tubing_walls(rt, rto)[0]
    for md, c_m, rho in states:
        for aname, (K2, rho2) in ANNULUS.items():
            ratios = []
            for Ec in E_CEM:
                for mu in MU_ROCK:
                    Co = layered_area_compliance(rci, casing_layers(rci, rco, rwb, Ec, mu))
                    m = coupled_tube_wave_speeds(rt, Ct, rho * c_m**2, rho, rci, Co, K2, rho2, r_t_out=rto)
                    i = int(np.argmax(m.tubing_share))
                    ratios.append((abs(m.shapes[1, i] / m.shapes[0, i]), m.speeds[i], Ec, mu))
            ref = [r for r in ratios if r[2] == 7e9 and r[3] == 7e9][0]
            lo, hi = min(r[0] for r in ratios), max(r[0] for r in ratios)
            L.append(f"| {md:.0f} | {aname} | {ref[1]:.0f} | {ref[0]:.2g} | {lo:.2g} - {hi:.2g} |")
    L.append("")


def config_D(L, states):
    """Gas-cut annulus sweep (water -> gas, Wood mixing): mode hybridization."""
    md, c_m, rho = states[-1]                      # deepest (liquid-zone) state
    rt, rto, rci, rco, rwb = (x / 2 * IN for x in GEOMS["Sagar (published tubing 2.875/3.00)"])
    Ctub = tubing_walls(rt, rto)[0]
    Co = layered_area_compliance(rci, casing_layers(rci, rco, rwb, 7e9, 7e9))
    eq9 = tube_wave_speed(c_m, rho, eq9_free(rt, rto - rt), 1.0)
    K_G, RHO_G = ANNULUS["gas (~1,000 psi)"]
    L += ["## D. Partly gas-cut annulus (mode hybridization)", "",
          f"Sagar published geometry, MD {md:.0f} ft (tubing mixture c_m {c_m:.0f} m/s, Eq. 9 {eq9:.0f} m/s), "
          "bonded casing E_cement 7 GPa, mu_rock 7 GPa, tubing Lame plane stress. Annulus = water with gas "
          "volume fraction phi (Wood bulk modulus, volume-weighted density). Both modes reported; the "
          "'tubing mode' is the one with the larger tubing energy share (as in B).", "",
          "| annulus gas fraction | annulus c (m/s) | mode 1 m/s (tubing share) | mode 2 m/s (tubing share) | tubing mode vs Eq. 9 |",
          "|---|---|---|---|---|"]
    phis = np.unique(np.concatenate([[0.0], np.logspace(-5, 0, 26), [1.1e-3, 1.2e-3, 1.25e-3, 1.3e-3, 1.4e-3]]))
    devs = []
    for phi in phis:
        K2 = 1.0 / (phi / K_G + (1 - phi) / K_W)
        rho2 = phi * RHO_G + (1 - phi) * RHO_W
        m = coupled_tube_wave_speeds(rt, Ctub, rho * c_m**2, rho, rci, Co, K2, rho2, r_t_out=rto)
        i = int(np.argmax(m.tubing_share))
        dev = (m.speeds[i] - eq9) / eq9
        devs.append((phi, dev))
        L.append(f"| {phi:.2e} | {np.sqrt(K2 / rho2):.0f} | {m.speeds[0]:.0f} ({m.tubing_share[0]:.2f}) | "
                 f"{m.speeds[1]:.0f} ({m.tubing_share[1]:.2f}) | {100 * dev:+.1f}% |")
    lo, hi = min(d for _, d in devs), max(d for _, d in devs)
    end = [d for p_, d in devs if p_ in (0.0, 1.0)]
    L += ["", f"Over the sweep the tubing-mode deviation spans {100 * lo:+.1f}% to {100 * hi:+.1f}%, against "
          f"{100 * min(end):+.1f}% to {100 * max(end):+.1f}% at the two pure-fluid endpoints. The pure-fluid "
          "endpoints are therefore not a bound for a liquid or gas-cut annulus. A gas-filled annulus "
          "(phi = 1) decouples the columns and leaves the tubing mode at Eq. 9 within the thick-wall "
          "correction.", ""]
    return dict(lo=lo, hi=hi)


def main():
    L = ["# Tube-wave wall compliance: layered quasi-static study", "",
         f"Sensitivity envelope (deliberately wide, soft to stiff): E_cement {', '.join(f'{e / 1e9:g}' for e in E_CEM)} GPa "
         f"(nu {NU_CEM}); formation shear modulus {', '.join(f'{m / 1e9:g}' for m in MU_ROCK)} GPa "
         f"(nu {NU_ROCK}); steel E {E_ST / 1e9:g} GPa, nu {NU_ST}.", ""]
    a = config_A(L)
    states = sagar_states()
    s = config_B(L, states)
    config_C(L, states)
    d = config_D(L, states)
    L += ["## Summary", "",
          f"- A (single column, bonded casing): {100 * a['lo']:+.1f}% to {100 * a['hi']:+.1f}% vs Eq. 9; "
          f"rigid limit {100 * (a['c_m'] - a['free9']) / a['free9']:+.1f}%.",
          f"- B (tubing in casing): tubing-mode deviation from Eq. 9 spans "
          f"{100 * min(x[3] for x in s):+.1f}% to {100 * max(x[4] for x in s):+.1f}% over all geometries, "
          f"depths, annulus fluids and the envelope (rigid-limit gap up to "
          f"{100 * max(x[5] for x in s):+.1f}%).",
          f"- B, gas annulus only (the synthetic-case assumption): "
          f"{100 * min(x[3] for x in s if x[2].startswith('gas')):+.1f}% to "
          f"{100 * max(x[4] for x in s if x[2].startswith('gas')):+.1f}%.",
          f"- D (gas-cut annulus, deepest state): {100 * d['lo']:+.1f}% to {100 * d['hi']:+.1f}%; "
          "pure-fluid endpoints are not a bound."]
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "p01_wall_compliance.md"
    path.write_text("\n".join(L) + "\n")
    provenance.write_sidecar(provenance.capture(source=__file__, seed=None, extra={
        "E_cem": E_CEM, "mu_rock": MU_ROCK, "nu_cem": NU_CEM, "nu_rock": NU_ROCK}), path)
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
