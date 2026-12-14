"""Fluid-input uncertainty: bias of the model's gas sound speed and density.

The forward model uses c_g = sqrt(k Z R T g_c / M) with constant k = 1.28 and Z from DAK
(acoustics.sound_speed_ideal_gas + pvt.z_factor_dak), i.e. it neglects the real-gas heat-capacity
ratio and the (dZ/drho) term. This script measures the resulting error against
a reference multiparameter equation of state (CoolProp HEOS, GERG-type; ~0.1-0.2% in sound speed) for
synthetic natural-gas mixtures, at the actual free-gas (p, T) nodes of the two validation cases.

Limits (stated): synthetic C1-C5 mixtures (no C7+, N2, CO2); a FIXED composition can fall two-phase at
high pressure for rich gas (gravity ~1), whereas gas evolved from oil sits at its dew point, so
two-phase points are skipped and rich-gas bias near breakout is an extrapolation.

Gas stiffness. In the Wood mixture rule the gas enters through its bulk modulus K_g = rho_g c_g^2
(compressibility) and, separately, through its density in the mixture density rho_m. In the model,
K_g = rho_g c_g^2 = k p exactly (Z cancels between rho_g = pM/(ZRT) and c_g^2 = kZRT/M), so the c_g and
rho_g biases are NOT independent. The uncertainty study therefore samples one band on K_g, expressed
speed-equivalent as sqrt(K_model / K_ref) - 1 (the c_g error at fixed rho_g), plus the rho_g band, which
then enters only through rho_m. This script reports that K_g bias with its sign.

Output: results/p01_gas_sound_speed_check.md (+ provenance). Requires CoolProp (check script only).
Run from the repo root: python scripts/p01/gas_sound_speed_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import CoolProp.CoolProp as CP
import numpy as np

from das.analysis import provenance
from das.io.wellcase import load_named_case
from das.physics import acoustics as ac, pvt, wellbore as wb

RESULTS = Path(__file__).resolve().parents[2] / "results"
FT = 0.3048
MIXES = {
    "lean (SG~0.65)": {"Methane": 0.90, "Ethane": 0.06, "Propane": 0.03, "n-Butane": 0.01},
    "medium (SG~0.80)": {"Methane": 0.72, "Ethane": 0.14, "Propane": 0.09, "n-Butane": 0.04,
                         "n-Pentane": 0.01},
    "rich (SG~1.0)": {"Methane": 0.52, "Ethane": 0.18, "Propane": 0.17, "n-Butane": 0.09,
                      "n-Pentane": 0.04},
}
P_BINS = [(0, 500), (500, 1000), (1000, 1500), (1500, 2000), (2000, 2500)]


def eos_state(mix):
    st = CP.AbstractState("HEOS", "&".join(mix))
    st.set_mole_fractions(list(mix.values()))
    return st


def model_cg_ftps(p_psia, T_degF, sg):
    Z = pvt.z_factor_dak(p_psia, T_degF, sg)
    return float(np.atleast_1d(ac.sound_speed_ideal_gas(T_degF, sg, Z=Z))[0]), float(np.atleast_1d(Z)[0])


def main():
    rows = []
    for case in ("sagar1991", "fe31"):
        c = load_named_case(case)
        sol = wb.solve(c)
        m = np.asarray(sol.f_g) > 0
        for p, T in zip(np.asarray(sol.p)[m], np.asarray(sol.T_f)[m]):
            for name, mix in MIXES.items():
                st = eos_state(mix)
                sg = st.molar_mass() / 0.028964
                st.update(CP.PT_INPUTS, p * 6894.757, (T - 32) / 1.8 + 273.15)
                if st.phase() in (CP.iphase_twophase, CP.iphase_liquid):
                    rows.append((case, p, T, name, None, None, None))
                    continue
                c_ref = st.speed_sound() / FT
                c_mod, Z_mod = model_cg_ftps(p, T, sg)
                cb, rb = c_mod / c_ref - 1, st.compressibility_factor() / Z_mod - 1
                kb = np.sqrt((1 + rb) * (1 + cb) ** 2) - 1      # sqrt(K_model / K_ref) - 1
                rows.append((case, p, T, name, cb, rb, kb))
    L = ["# Model gas sound speed and density vs a reference equation of state", "",
         "Model: c_g = sqrt(1.28 Z R T g_c / M), Z = DAK (Sutton pseudocriticals). Reference: CoolProp HEOS.",
         "Evaluated at every free-gas node of the Sagar (SG 1.04 in the case) and FE 3.1 (SG 0.80) solutions,",
         "for three synthetic mixtures. Bias = model / reference - 1 (c_g); rho_g bias = Z_ref / Z_DAK - 1;",
         "K_g bias (speed-equivalent) = sqrt(K_model / K_ref) - 1 with K = rho c^2, i.e. sqrt((1 + rho bias)(1 + c bias)^2) - 1.", "",
         "| case | p bin psia | mixture | n | c_g bias min / max % | rho_g bias min / max % | K_g bias (speed-eq.) min / max % | two-phase skipped |",
         "|---|---|---|---|---|---|---|---|"]
    env = {}
    for case in ("sagar1991", "fe31"):
        for lo, hi in P_BINS:
            for name in MIXES:
                sel = [r for r in rows if r[0] == case and r[3] == name and lo <= r[1] < hi]
                if not sel:
                    continue
                ok = [r for r in sel if r[4] is not None]
                skip = len(sel) - len(ok)
                if ok:
                    cb = [100 * r[4] for r in ok]
                    db = [100 * r[5] for r in ok]
                    kb = [100 * r[6] for r in ok]
                    L.append(f"| {case} | {lo}-{hi} | {name} | {len(ok)} | {min(cb):+.1f} / {max(cb):+.1f} | "
                             f"{min(db):+.1f} / {max(db):+.1f} | {min(kb):+.1f} / {max(kb):+.1f} | {skip} |")
                    if not name.startswith("rich"):
                        e = env.setdefault((lo, hi), [0.0, 0.0, 0.0, np.inf, -np.inf])
                        e[0] = max(e[0], max(abs(x) for x in cb))
                        e[1] = max(e[1], max(abs(x) for x in db))
                        e[2] = max(e[2], max(abs(x) for x in kb))
                        e[3], e[4] = min(e[3], min(kb)), max(e[4], max(kb))
                else:
                    L.append(f"| {case} | {lo}-{hi} | {name} | 0 | - | - | - | {skip} |")
    L += ["", "## Envelope of |bias| (lean + medium mixtures, both cases), by pressure bin", "",
          "| p bin psia | max abs c_g bias % | max abs rho_g bias % | max abs K_g bias (speed-eq.) % | K_g bias range % |",
          "|---|---|---|---|---|"]
    for (lo, hi), (a, b, k, kmin, kmax) in sorted(env.items()):
        L.append(f"| {lo}-{hi} | {a:.1f} | {b:.1f} | {k:.1f} | {kmin:+.1f} to {kmax:+.1f} |")
    L += ["", "The uncertainty study (data/studies/uncertainty_mc.yaml) uses the K_g column (one band per",
          "pressure bin, rounded up) and the rho_g column (entering only through the mixture density).",
          "The c_g column is shown for reference only; sampling c_g and rho_g independently double-counts",
          "the gas stiffness error. Where the K_g bias range is one-signed the band is a bias envelope of",
          "known sign, entered as a symmetric band (conservative)."]
    L += ["", "Rich (SG~1.0) mixture rows are reported but excluded from the envelope: the fixed synthetic",
          "composition misrepresents dew-point gas at high pressure (see docstring)."]
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "p01_gas_sound_speed_check.md"
    path.write_text("\n".join(L) + "\n")
    provenance.write_sidecar(provenance.capture(source=__file__, seed=None, extra={
        "reference": f"CoolProp {CP.get_global_param_string('version')} HEOS", "mixtures": MIXES}), path)
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
