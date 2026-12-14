"""Forward-model measurement-accuracy uncertainty propagation (paper section 'Accuracy and noise limits of the acoustic prediction', Supplement S-9).

Pushes two SEPARATE uncertainty groups through the acoustic
chain (Wood ``c_m`` -> Korteweg ``c_t``) to the void-fraction resolution

    Delta f_g  =  Delta c_t  /  |d c_t / d f_g|

as a function of void fraction f_g, at a frozen backdrop operating point.

  (i)  physics-input   -- gas stiffness K_g = rho_g c_g^2, gas density (through the
       mixture density only), c_L, rho_L (Monte-Carlo sampled). The gas enters as
       ONE stiffness band because the model's c_g and rho_g errors are correlated
       (K_g = k p exactly in the model); sampling c_g and rho_g independently
       double-counts the stiffness error;
       the wall model (free-pipe Eq. 9 vs the real casing/cement/rock/annulus
       surround) enters as a DERIVED bracket per operating point, computed by the
       quasi-static layered/coupled model (``das.physics.tube_wall``) over a
       cement and rock modulus envelope, liquid or gas annulus, bonded or
       debonded casing.
  (ii) DAS-measurement -- depth calibration (a ~1:1 systematic on c_t) and the
       slant-stack estimator term. With an ``estimator`` block in the config the
       estimator term is SPEED-DEPENDENT: the RMS relative error of the Eq. 15
       estimate at the stated gauge length and white-noise SNR, read from the
       speed-range study (scripts/p01/speed_range.py, 3,830-232 ft/s) and
       interpolated in log c_t (clamped at the ends). It includes the gauge taper,
       spatial sampling and grid effects, so the separate resolution floor is
       then zero. Without it, the flat bands (optical_snr_frac,
       resolution_floor_frac) apply.

The absolute optical/strain calibration (gauge factor, coating coupling, fibre
attenuation) is DELIBERATELY ABSENT: the f-k V slope is invariant to an overall
amplitude scale, so c_t needs no absolute DAS calibration -- a strength of the method,
not an omission. Parameter uncertainty (this module) is also kept distinct from
structural/model uncertainty (Wood invalid in slug, lumped coupling), which is
NOT a sampled variance.

Physics note: the Jacobian |d c_t/d f_g| is largest at
low void (the steep Wood onset -- why a little gas is so detectable) and vanishes
at the Wood minimum (the flat bowl-bottom, c_t locally insensitive to f_g), so
resolution is best at low void and worst at the Wood minimum.

Compute only -- no plotting, no figure I/O. ``resolution_curve`` returns a tidy
DataFrame; the driver script persists it as CSV and the viz module renders it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from das.io.wellcase import load_named_case
from das.physics import acoustics as ac, pvt, wellbore as wb
from das.physics.constants import G_C, PSF_PER_PSI
from das.physics.tube_wall import wall_model_bracket

_GPA = 1e9 / 6894.757 * PSF_PER_PSI      # lbf/ft^2 per GPa

CONFIG_DEFAULT = Path(__file__).resolve().parents[3] / "data" / "studies" / "uncertainty_mc.yaml"


@dataclass(frozen=True)
class StudyConfig:
    """Parsed uncertainty-study input (see data/studies/uncertainty_mc.yaml)."""

    base_case: str
    fg_min: float
    fg_max: float
    fg_n: int
    c_g_frac: float
    c_L_frac: float
    rho_g_frac: float
    rho_L_frac: float
    wall_E_cement_gpa: tuple
    wall_nu_cement: float
    wall_mu_rock_gpa: tuple
    wall_nu_rock: float
    depth_cal_frac: float
    optical_snr_frac: float
    resolution_floor_frac: float
    n_samples: int
    seed: int
    path: str = ""
    description: str = ""
    # Optional pressure-dependent bands [(p_lo_psia, frac), ...] (step function, ascending p_lo):
    # derived from scripts/p01/gas_sound_speed_check.py; override the scalar fractions.
    # c_g_frac / c_g_band = gas STIFFNESS band, speed-equivalent: the fractional change of c_g at
    # fixed rho_g, i.e. sqrt(K_g) (yaml key K_g_band_psia). rho_g_frac / rho_g_band = gas density
    # band at fixed K_g (enters through the mixture density only).
    c_g_band: tuple = ()
    rho_g_band: tuple = ()
    # Speed-dependent estimator term (optional): table path (repo-relative), gauge (ft), SNR (dB).
    estimator: tuple = ()
    # Annulus fluids for the wall bracket: subset of ("water", "gas"). The synthetic production
    # cases assume a gas-filled (pumped-off) annulus; a liquid or partly gas-cut
    # annulus hybridizes the modes and is a stated coupling caveat, not part of the band.
    wall_annulus: tuple = ("water", "gas")

    @classmethod
    def from_yaml(cls, path=CONFIG_DEFAULT) -> "StudyConfig":
        d = yaml.safe_load(Path(path).read_text())
        vf, ph, cm, dm, mc = (
            d["void_fraction"], d["physics_inputs"], d["wall"],
            d["das_measurement"], d["monte_carlo"],
        )
        return cls(
            base_case=d["base_case"],
            fg_min=vf["min"], fg_max=vf["max"], fg_n=vf["n"],
            c_g_frac=ph.get("c_g_frac", np.nan), c_L_frac=ph["c_L_frac"],
            rho_g_frac=ph.get("rho_g_frac", np.nan), rho_L_frac=ph["rho_L_frac"],
            c_g_band=tuple(tuple(x) for x in ph.get("K_g_band_psia", ())),
            rho_g_band=tuple(tuple(x) for x in ph.get("rho_g_band_psia", ())),
            wall_E_cement_gpa=tuple(cm["E_cement_gpa"]), wall_nu_cement=cm["nu_cement"],
            wall_mu_rock_gpa=tuple(cm["mu_rock_gpa"]), wall_nu_rock=cm["nu_rock"],
            wall_annulus=tuple(cm.get("annulus", ("water", "gas"))),
            estimator=((dm["estimator"]["table"], float(dm["estimator"]["gauge_ft"]),
                        float(dm["estimator"]["snr_db"])) if "estimator" in dm else ()),
            depth_cal_frac=dm["depth_cal_frac"], optical_snr_frac=dm.get("optical_snr_frac", 0.0),
            resolution_floor_frac=dm.get("resolution_floor_frac", 0.0),
            n_samples=mc["n_samples"], seed=mc["seed"],
            path=str(path), description=d.get("description", ""),
        )


_REPO = Path(__file__).resolve().parents[3]
_EST_CACHE = {}


def estimator_table(config: "StudyConfig"):
    """(speeds ft/s ascending, RMS relative error) of the Eq. 15 estimate from the speed-range study."""
    path, gauge, snr = config.estimator
    key = (path, gauge, snr)
    if key not in _EST_CACHE:
        df = pd.read_csv(_REPO / path)
        sub = df[np.isclose(df.gauge_ft, gauge) & np.isclose(df.level_db, snr)]
        if sub.empty:
            raise ValueError(f"no rows for gauge {gauge} ft at {snr} dB in {path}")
        rel = (sub.v_hat - sub.v_true) / sub.v_true
        g = rel.groupby(sub.c_t).apply(lambda x: float(np.sqrt(np.mean(x ** 2))))
        _EST_CACHE[key] = (g.index.to_numpy(dtype=float), g.to_numpy(dtype=float))
    return _EST_CACHE[key]


def das_estimator_frac(config: "StudyConfig", c_t):
    """Estimator fractional error at tube-wave speed c_t (speed-dependent if configured, else flat)."""
    c_t = np.abs(np.asarray(c_t, dtype=float))
    if not config.estimator:
        return np.full(c_t.shape, config.optical_snr_frac) if c_t.ndim else config.optical_snr_frac
    sp, er = estimator_table(config)
    out = np.interp(np.log(np.clip(c_t, sp[0], sp[-1])), np.log(sp), er)
    return out if c_t.ndim else float(out)


def das_frac(config: "StudyConfig", c_t):
    """RSS of the DAS-measurement terms at c_t."""
    return np.sqrt(config.depth_cal_frac ** 2 + das_estimator_frac(config, c_t) ** 2
                   + config.resolution_floor_frac ** 2)


def band_frac(p_psia, band, scalar):
    """Fractional uncertainty at pressure p from a step band [(p_lo, frac), ...], else the scalar."""
    if not band:
        return np.full(np.shape(p_psia), scalar) if np.ndim(p_psia) else scalar
    p = np.asarray(p_psia, dtype=float)
    los = np.array([b[0] for b in band], dtype=float)
    fr = np.array([b[1] for b in band], dtype=float)
    out = fr[np.clip(np.searchsorted(los, p, side="right") - 1, 0, len(fr) - 1)]
    return out if np.ndim(p_psia) else float(out)


@dataclass(frozen=True)
class OperatingPoint:
    """Frozen mid-node phase properties + tubular geometry; the f_g-sweep backdrop."""

    rho_g: float
    rho_L: float
    c_g: float
    c_L: float
    d: float
    h: float
    E: float
    f_g_base: float
    geom: dict = None          # d_ti, d_to, d_ci, d_co, d_wb [ft]
    p_psia: float = np.nan     # node pressure (selects the pressure-dependent c_g / rho_g bands)
    annulus: tuple = ()        # ((K, rho) water, (K, rho) gas) at the node, K in lbf/ft^2


def operating_point(case_key: str, node="mid") -> OperatingPoint:
    """Solve a named case and freeze its mid-node phase properties.

    Phase sound speeds/densities are pressure-temperature dependent, NOT holdup
    dependent, so freezing them and sweeping f_g is the physically correct way to
    isolate the c_t(f_g) response. Propagation: c_g real-gas, c_L live-oil+brine Wood blend.
    """
    case = load_named_case(case_key)
    sol = wb.solve(case)
    fl, comp = case.fluids, case.completion
    i = len(sol.md) // 2 if node == "mid" else int(node)

    Z = pvt.z_factor_dak(sol.p, sol.T_f, fl.gamma_g)
    c_g = float(np.atleast_1d(ac.sound_speed_ideal_gas(sol.T_f, fl.gamma_g, Z=Z))[i])
    c_oil = ac.sound_speed_oil_live(sol.p, sol.T_f, fl.api, fl.gamma_g, rs=sol.R_s)
    c_water = ac.sound_speed_water(sol.p, sol.T_f)
    c_L = float(ac.wood_sound_speed(sol.f_oil, sol.rho_o, fl.gamma_w * 62.4, c_oil, c_water)[i])
    d, h = ac.tubing_wall(comp)
    return OperatingPoint(
        rho_g=float(sol.rho_g[i]), rho_L=float(sol.rho_L[i]),
        c_g=c_g, c_L=c_L, d=float(d), h=float(h), E=float(ac.YOUNGS_MODULUS_STEEL),
        f_g_base=float(sol.f_g[i]), geom=_geom(comp), p_psia=float(sol.p[i]),
        annulus=_annulus_fluids(sol, fl, i, c_g),
    )


def _geom(comp):
    return dict(d_ti=comp.d_ti, d_to=comp.d_to, d_ci=comp.d_ci, d_co=comp.d_co, d_wb=comp.d_wb)


def _annulus_fluids(sol, fl, i, c_g_i):
    """(K, rho) of a water-filled and a gas-filled annulus at node i (local p, T)."""
    rho_w = fl.gamma_w * 62.4
    c_w = float(np.atleast_1d(ac.sound_speed_water(sol.p, sol.T_f))[i])
    rho_g = float(sol.rho_g[i])
    return ((rho_w * c_w**2 / G_C, rho_w), (rho_g * c_g_i**2 / G_C, rho_g))


def wall_bracket(config: "StudyConfig", c_m, rho_m, geom, annulus):
    """(lo, hi) fractional deviation of the tubing tube-wave speed from Eq. 9 (tube_wall).

    ``annulus`` = ((K, rho) water, (K, rho) gas); only the fluids named in
    ``config.wall_annulus`` enter."""
    names = ("water", "gas")
    annulus = tuple(a for nm, a in zip(names, annulus) if nm in config.wall_annulus)
    if not annulus:
        raise ValueError("wall_annulus must name water and/or gas")
    return wall_model_bracket(
        float(c_m), float(rho_m), **geom,
        E_steel=float(ac.YOUNGS_MODULUS_STEEL), nu_steel=0.3,
        E_cement=[e * _GPA for e in config.wall_E_cement_gpa], nu_cement=config.wall_nu_cement,
        mu_rock=[m * _GPA for m in config.wall_mu_rock_gpa], nu_rock=config.wall_nu_rock,
        annulus=annulus)


def c_t_of_fg(fg, op: OperatingPoint, *, c_g=None, c_L=None,
              rho_g=None, rho_L=None, bias=0.0):
    """Tube-wave speed c_t [ft/s] as a function of void fraction at ``op``.

    Wood c_m(f_g) then Korteweg c_t; ``bias`` is a multiplicative systematic on
    c_t (used to test slope invariance). Any of c_g/c_L/rho can be
    overridden (broadcast) for Monte-Carlo sampling.
    """
    fg = np.asarray(fg, dtype=float)
    cg = op.c_g if c_g is None else c_g
    cL = op.c_L if c_L is None else c_L
    rg = op.rho_g if rho_g is None else rho_g
    rL = op.rho_L if rho_L is None else rho_L
    c_m = ac.wood_sound_speed(fg, rg, rL, cg, cL)
    rho_m = fg * rg + (1.0 - fg) * rL
    c_t = ac.korteweg_sound_speed(c_m, rho_m, op.d, op.h, op.E)
    return c_t * (1.0 + bias)


def resolution_curve(config: StudyConfig) -> pd.DataFrame:
    """Void-fraction resolution Delta f_g vs f_g, by uncertainty group.

    Returns a tidy DataFrame, one row per f_g, with c_t, the Jacobian, the
    propagated Delta c_t per group, and Delta f_g = Delta c_t / |Jacobian| per
    group. The physics group is Monte-Carlo sampled (common random numbers across
    f_g for a smooth curve); the DAS-measurement and cement-spread terms are
    deterministic fractional bands.
    """
    op = operating_point(config.base_case)
    fg = np.linspace(config.fg_min, config.fg_max, config.fg_n)

    c_t0 = c_t_of_fg(fg, op)

    # Jacobian d c_t / d f_g by central finite difference.
    eps = 1e-4
    J = (c_t_of_fg(fg + eps, op) - c_t_of_fg(fg - eps, op)) / (2.0 * eps)
    absJ = np.abs(J)

    # Group (i) physics-input: Monte-Carlo. Draw multiplicative factors once
    # (common random numbers) and reuse at every f_g.
    rng = np.random.default_rng(config.seed)
    n = config.n_samples

    def fac(frac):
        return np.clip(rng.normal(1.0, frac, n), 1e-6, None)

    cg_f = band_frac(op.p_psia, config.c_g_band, config.c_g_frac)
    rg_f = band_frac(op.p_psia, config.rho_g_band, config.rho_g_frac)
    f_K = fac(cg_f)                      # factor on sqrt(K_g)
    f_r = fac(rg_f)                      # factor on rho_g at fixed K_g
    s_cg, s_rg = gas_inputs(op.c_g, op.rho_g, f_K, f_r)
    s_cL = op.c_L * fac(config.c_L_frac)
    s_rL = op.rho_L * fac(config.rho_L_frac)

    dct_phys = np.empty_like(fg)
    for k, f in enumerate(fg):
        ct = c_t_of_fg(f, op, c_g=s_cg, c_L=s_cL, rho_g=s_rg, rho_L=s_rL)
        dct_phys[k] = float(np.std(ct))

    # Group (ii) DAS-measurement: deterministic RSS of fractional bands * c_t.
    dct_das = np.abs(c_t0) * das_frac(config, c_t0)

    # Wall model (derived bracket per f_g), as a fractional band on c_t: max(|lo|, |hi|).
    wall = _wall_frac_of_fg(config, op, fg)
    dct_wall = np.abs(c_t0) * wall

    with np.errstate(divide="ignore", invalid="ignore"):
        dfg_phys = dct_phys / absJ
        dfg_das = dct_das / absJ
        dfg_wall = dct_wall / absJ
    dfg_total = np.sqrt(dfg_phys ** 2 + dfg_das ** 2 + dfg_wall ** 2)

    return pd.DataFrame({
        "f_g": fg,
        "c_t": c_t0,
        "dct_dfg": J,
        "dct_physics": dct_phys,
        "dct_das": dct_das,
        "dct_wall": dct_wall,
        "dfg_physics": dfg_phys,
        "dfg_das": dfg_das,
        "dfg_wall": dfg_wall,
        "dfg_total": dfg_total,
    })


def gas_inputs(c_g, rho_g, f_K=1.0, f_r=1.0):
    """(c_g, rho_g) after scaling sqrt(K_g) by ``f_K`` and rho_g by ``f_r`` at fixed K_g.

    K_g = rho_g c_g^2, so c_g' = c_g f_K / sqrt(f_r), rho_g' = rho_g f_r gives K_g' = K_g f_K^2
    and leaves K_g unchanged when only the density moves."""
    f_K, f_r = np.asarray(f_K, dtype=float), np.asarray(f_r, dtype=float)
    return c_g * f_K / np.sqrt(f_r), rho_g * f_r


def _wall_frac_of_fg(config, op, fg):
    out = np.empty_like(np.asarray(fg, dtype=float))
    for k, f in enumerate(np.atleast_1d(fg)):
        c_m = ac.wood_sound_speed(f, op.rho_g, op.rho_L, op.c_g, op.c_L)
        rho_m = f * op.rho_g + (1.0 - f) * op.rho_L
        lo, hi = wall_bracket(config, c_m, rho_m, op.geom, op.annulus)
        out[k] = max(abs(lo), abs(hi))
    return out


def sensitivity_decomposition(config: StudyConfig) -> pd.DataFrame:
    """Per-input |Delta c_t| (%) vs void fraction -- the tornado / variance data.

    One-at-a-time (OAT): each input is perturbed by its own fractional band and
    the resulting |Delta c_t / c_t| recorded at every f_g. The physics inputs
    (gas stiffness K_g [column "c_g": c_g at fixed rho_g], c_L, rho_g at fixed K_g,
    rho_L) carry f_g-dependent leverage (Wood amplification);
    the DAS-measurement terms are fractional bands on c_t (flat rows); the wall-model
    term is the derived bracket half-width max(|lo|, |hi|) at each f_g.
    """
    op = operating_point(config.base_case)
    fg = np.linspace(config.fg_min, config.fg_max, config.fg_n)
    c_t0 = c_t_of_fg(fg, op)

    def oat(**kw):
        return 100.0 * np.abs(c_t_of_fg(fg, op, **kw) - c_t0) / c_t0

    cg_r, rg_r = gas_inputs(op.c_g, op.rho_g, 1.0,
                            1 + band_frac(op.p_psia, config.rho_g_band, config.rho_g_frac))
    return pd.DataFrame({
        "f_g": fg,
        "c_g": oat(c_g=op.c_g * (1 + band_frac(op.p_psia, config.c_g_band, config.c_g_frac))),
        "c_L": oat(c_L=op.c_L * (1 + config.c_L_frac)),
        "rho_g": oat(c_g=cg_r, rho_g=rg_r),
        "rho_L": oat(rho_L=op.rho_L * (1 + config.rho_L_frac)),
        "wall_model": 100.0 * _wall_frac_of_fg(config, op, fg),
        "depth_cal": np.full_like(fg, 100.0 * config.depth_cal_frac),
        "optical_snr": 100.0 * np.broadcast_to(das_estimator_frac(config, c_t0), fg.shape),
        "resolution_floor": np.full_like(fg, 100.0 * config.resolution_floor_frac),
    })


def depth_profile(config: StudyConfig) -> pd.DataFrame:
    """Acoustic propagation vs depth with a propagated c_t uncertainty band.

    Solves the base case, builds the acoustic profile (Wood c_m, Korteweg c_t,
    advected V arms v+/-), and attaches a per-node uncertainty band. Per-node OAT
    (explicit propagation, vectorised over all
    nodes): physics fractional = RSS of c_g/c_L/rho_g/rho_L perturbations,
    DAS-measurement fractional = RSS of depth-cal/SNR/resolution-floor; the wall
    model enters as the derived per-node bracket (lo, hi) from ``tube_wall``; the
    band uses its half-width max(|lo|, |hi|) and the bracket is also returned.
    """
    case = load_named_case(config.base_case)
    sol = wb.solve(case)
    fl, comp = case.fluids, case.completion
    prof = ac.sound_speed_profile(sol, fl, comp)

    Z = pvt.z_factor_dak(sol.p, sol.T_f, fl.gamma_g)
    c_g = np.atleast_1d(ac.sound_speed_ideal_gas(sol.T_f, fl.gamma_g, Z=Z))
    c_oil = ac.sound_speed_oil_live(sol.p, sol.T_f, fl.api, fl.gamma_g, rs=sol.R_s)
    c_water = ac.sound_speed_water(sol.p, sol.T_f)
    c_L = ac.wood_sound_speed(sol.f_oil, sol.rho_o, fl.gamma_w * 62.4, c_oil, c_water)
    d, h = ac.tubing_wall(comp)

    def ct(cg, cL, rg, rL):
        c_m = ac.wood_sound_speed(sol.f_g, rg, rL, cg, cL)
        rho_m = sol.f_g * rg + (1.0 - sol.f_g) * rL
        return ac.korteweg_sound_speed(c_m, rho_m, d, h, ac.YOUNGS_MODULUS_STEEL)

    c_t0 = ct(c_g, c_L, sol.rho_g, sol.rho_L)

    p_nodes = np.asarray(sol.p, dtype=float)
    cg_f = band_frac(p_nodes, config.c_g_band, config.c_g_frac)
    rg_f = band_frac(p_nodes, config.rho_g_band, config.rho_g_frac)

    def frac(cg, cL, rg, rL):
        return np.abs(ct(cg, cL, rg, rL) - c_t0) / c_t0

    cg_r, rg_r = gas_inputs(c_g, sol.rho_g, 1.0, 1 + rg_f)    # density move at fixed K_g
    physics = np.sqrt(
        frac(c_g * (1 + cg_f), c_L, sol.rho_g, sol.rho_L) ** 2
        + frac(c_g, c_L * (1 + config.c_L_frac), sol.rho_g, sol.rho_L) ** 2
        + frac(cg_r, c_L, rg_r, sol.rho_L) ** 2
        + frac(c_g, c_L, sol.rho_g, sol.rho_L * (1 + config.rho_L_frac)) ** 2
    )
    das = das_frac(config, c_t0)
    geom = _geom(comp)
    rho_m0 = sol.f_g * sol.rho_g + (1.0 - sol.f_g) * sol.rho_L
    wall_lo = np.empty(len(sol.md))
    wall_hi = np.empty(len(sol.md))
    for i in range(len(sol.md)):
        wall_lo[i], wall_hi[i] = wall_bracket(config, prof.c_m[i], rho_m0[i], geom,
                                              _annulus_fluids(sol, fl, i, float(c_g[i])))
    wall = np.maximum(np.abs(wall_lo), np.abs(wall_hi))
    band = np.sqrt(physics ** 2 + das ** 2 + wall ** 2)

    v_a, c_t, v_p, v_m = prof.j, prof.c_t, prof.c_plus, prof.c_minus
    return pd.DataFrame({
        "md": prof.md,
        "f_g": sol.f_g,
        "c_m": prof.c_m,
        "c_t": c_t,
        "band_frac": band,
        "physics_frac": physics,
        "das_frac": np.broadcast_to(das, np.shape(physics)),
        "wall_frac": wall,
        "c_g_frac": cg_f,
        "rho_g_frac": rg_f,
        "wall_lo": wall_lo,
        "wall_hi": wall_hi,
        "c_plus": v_p,
        "c_minus": v_m,
        "vplus_lo": v_a + c_t * (1 - band),
        "vplus_hi": v_a + c_t * (1 + band),
        "vminus_lo": v_a - c_t * (1 + band),
        "vminus_hi": v_a - c_t * (1 - band),
    })
