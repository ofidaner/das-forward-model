"""Multi-segment wellbore solver -- the flow and thermal integration of the
Hasan-Kabir forward model.

Wraps the four shipped leaf modules into the coupled top-down P / bottom-up T
march of Hasan & Kabir (2018) Ch 5 + Ch 6:

  * ``pvt``       -- PVT at each node (Standing / DAK / Beggs-Robinson)
  * ``regime``    -- flow pattern + gas holdup (drift-flux, inclination-aware)
  * ``gradient``  -- two-phase pressure gradient (momentum balance)
  * ``thermal``   -- U_to / L_R / relaxation fluid-temperature (Ch 6 + App 6-A)

Algorithm, per outer Picard iteration:

  1. **Pressure march, top-down** from the wellhead BC ``p_wh``:
     ``p_j = p_{j-1} + (dp/dz)_{j-1} dMD``, the gradient evaluated at each node
     from the current temperature profile.
  2. **Temperature march, bottom-up** from the bottomhole BC ``T_fbh`` (a
     producing well's fluid enters at formation temperature and relaxes toward
     the geothermal profile as it ascends). Per segment a..b (a shallower):
     (paper Eqs. 4-6, with L_R in the reciprocal [1/ft] convention)
     ``T_f,a = T_ei,a + (T_f,b - T_ei,b) e^{-L_R dMD} + S (1 - e^{-L_R dMD})``
     with the asymptotic lag ``S = bracket / L_R`` and
     ``bracket = g_G sin(alpha) + phi - sin(alpha)/(c_p J)``  (Eq 6.29 family;
     phi from the Sagar correlation, ``thermal.phi_sagar``). The two marches
     alternate until both profiles converge.

The pressure and temperature boundaries sit at opposite ends of the well (WHP at
top, BHT at bottom) -- the Picard loop reconciles them. An isothermal case
(``thermal=None``) runs the pressure march alone.

Sign / direction conventions follow the 2nd edition (Ch 6 Summary): inclination
``alpha`` from horizontal, geothermal gradient projected as ``g_G sin(alpha)``.
Validated against Field Example 3.1 (isothermal pressure traverse) and the Ch 6
Field Example / Sagar et al. 1991 (coupled P-T, Table 6.1) -- see
tests/test_wellbore.py.

Units: US field units throughout (ft, psia, degF, lbm, STB/D, MScf/D).

Implements **production** wells (two-phase black-oil, the coupled top-down-P /
bottom-up-T march above) and single-phase liquid **injection** wells (acid-injection analog, ``well_type="injection"`` -> ``_solve_injection``). Injection
mirrors the production thermal march with three flips (Hasan-Kabir App 7-D): the
fluid-temperature BC sits at the **wellhead** (cold fluid warming downward) so T
marches **top-down**, the relaxation lag is **subtracted** (the fluid trails
*below* the warming formation), and the source ``psi`` carries **no** ``phi_sagar``
(that correlation is two-phase-production-calibrated; single-phase injection uses
phi = 0). The injection march reproduces the App 7-D steady form (Eq 7-D-7),
validated in tests/test_wellbore.py against ``thermal_transient``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from das.physics import gradient, pvt, regime, thermal
from das.physics.constants import (
    ATM_PSI,
    BBL_TO_FT3,
    G_C,
    PSF_PER_PSI,
    RHO_AIR_STD,
    RHO_WATER_STD,
)

SECONDS_PER_DAY = 86400.0
MU_GAS_DEFAULT = 0.018  # cp; gas viscosity barely affects friction/holdup here


# ---------------------------------------------------------------------------
# Input description
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Completion:
    """Tubular geometry and wall conductivities (lengths in ft)."""

    d_ti: float   # tubing ID
    d_to: float   # tubing OD
    d_ci: float   # casing ID
    d_co: float   # casing OD
    d_wb: float   # wellbore / cement OD
    roughness: float = 0.0006   # absolute pipe roughness, ft
    k_tubing: float = 25.0      # Btu/(hr ft degF), steel
    k_casing: float = 25.0
    k_cement: float = 4.021

    @classmethod
    def from_inches(cls, d_ti, d_to, d_ci, d_co, d_wb, **kw):
        return cls(d_ti / 12.0, d_to / 12.0, d_ci / 12.0, d_co / 12.0, d_wb / 12.0, **kw)

    @property
    def r_to(self) -> float:
        return self.d_to / 2.0

    @property
    def r_wb(self) -> float:
        return self.d_wb / 2.0


@dataclass(frozen=True)
class Fluids:
    """Black-oil fluid description."""

    api: float
    gamma_g: float
    gamma_w: float = 1.0
    p_bubble: float | None = None   # psia; computed from GOR if None
    mu_water: float = 0.5           # cp


@dataclass(frozen=True)
class Rates:
    """Surface production rates."""

    q_oil: float     # STB/D
    q_water: float   # STB/D
    q_gas: float     # MScf/D

    @property
    def gor(self) -> float:
        """Producing gas-oil ratio, scf/STB."""
        return self.q_gas * 1000.0 / self.q_oil

    @property
    def glr(self) -> float:
        """Producing gas-liquid ratio, scf/STB."""
        return self.q_gas * 1000.0 / (self.q_oil + self.q_water)


@dataclass(frozen=True)
class ThermalProps:
    """Thermal boundary conditions and formation/wellbore properties."""

    T_es: float        # undisturbed formation T at surface (T_ewh), degF
    T_bottomhole: float     # production: T_eibh = T_fbh; injection: formation T_eibh only
    production_time: float   # hr (injection/shut-in time for injectors)
    k_e: float               # formation conductivity, Btu/(hr ft degF)
    diffusivity: float       # formation thermal diffusivity, ft^2/hr
    cp: float                # fluid heat capacity, Btu/(lbm degF)
    U_to: float | None = None       # overall HTC, Btu/(hr ft^2 degF); anchored if given
    annulus: dict | None = None     # annulus props for computing U_to (k_a, rho_a, ...)
    T_injection: float | None = None  # injection wells only: wellhead injected-fluid
    #   temperature T_fwh (the fluid BC, degF). For injection T_bottomhole is the
    #   formation temperature at TD (geothermal anchor), NOT a fluid temperature.


@dataclass(frozen=True)
class WellboreCase:
    """Complete specification of a wellbore-solver run."""

    name: str
    md_total: float          # total measured depth, ft
    n_segments: int          # number of segments (nodes = n_segments + 1)
    inclination: float       # from horizontal, radians (pi/2 = vertical)
    p_wh: float              # wellhead pressure BC, psia
    completion: Completion
    fluids: Fluids
    rates: Rates
    thermal: ThermalProps | None = None    # None => isothermal
    isothermal_T: float | None = None       # degF, required when thermal is None
    well_type: str = "production"


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

@dataclass
class WellboreSolution:
    """Per-node solved profiles (node 0 = wellhead, node -1 = bottomhole)."""

    md: np.ndarray
    tvd: np.ndarray
    alpha: np.ndarray
    p: np.ndarray
    T_f: np.ndarray
    T_ei: np.ndarray
    pattern: np.ndarray
    f_g: np.ndarray
    rho_m: np.ndarray
    rho_g: np.ndarray
    rho_L: np.ndarray
    v_sg: np.ndarray
    v_sL: np.ndarray
    grad_total: np.ndarray
    # Liquid composition for the acoustic model's liquid sound speed (live-oil +
    # water Wood blend): R_s = in-situ dissolved GOR (scf/STB), rho_o = in-situ
    # oil density (lbm/ft^3), f_oil = in-situ oil volume fraction of the liquid
    # phase (q_o/(q_o+q_w)). Single-phase injection: R_s=0, f_oil=0 (pure water).
    R_s: np.ndarray = None
    rho_o: np.ndarray = None
    f_oil: np.ndarray = None
    U_to: float = np.nan
    L_R: float = np.nan
    iterations: int = 0
    # Flow direction along MD: "production" flows toward the wellhead (decreasing
    # MD), "injection" toward the toe (increasing MD). The acoustic model uses it
    # to sign the advection velocity (paper Eq. 10).
    well_type: str = "production"

    def pattern_labels(self) -> list[str]:
        return [regime.PATTERN_LABELS[int(c)] for c in self.pattern]

    def regime_transitions(self) -> list[tuple[float, str, str]]:
        """(MD, from_label, to_label) at each flow-pattern change, top to bottom."""
        out = []
        labels = self.pattern_labels()
        for j in range(1, len(labels)):
            if labels[j] != labels[j - 1]:
                out.append((float(self.md[j]), labels[j - 1], labels[j]))
        return out


# ---------------------------------------------------------------------------
# Node hydraulics: PVT -> velocities -> regime -> holdup -> gradient
# ---------------------------------------------------------------------------

def _node_hydraulics(p, T, case: WellboreCase):
    """Local two-phase state at one node, given pressure p [psia] and
    temperature T [degF]. Returns a dict of scalar properties.
    """
    f = case.fluids
    r = case.rates
    c = case.completion
    api, gg = f.api, f.gamma_g

    gor = r.gor
    p_b = f.p_bubble if f.p_bubble is not None else float(
        pvt.bubblepoint_standing(gor, T, gg, api)
    )

    R_s = float(pvt.rs_standing(p, T, gg, api, p_b=p_b))
    R_s = min(R_s, gor)
    B_o = float(pvt.bo_standing(R_s, T, gg, api))
    Z = float(pvt.z_factor_dak(p, T, gg))
    B_g = float(pvt.gas_fvf(p, T, gg, Z))

    rho_o = float(pvt.density_oil(R_s, B_o, api, gg))
    rho_g = float(pvt.density_gas(p, T, gg, Z))
    rho_w = f.gamma_w * RHO_WATER_STD

    # In-situ volumetric rates, ft^3/s.
    q_o = r.q_oil * B_o * BBL_TO_FT3 / SECONDS_PER_DAY
    q_w = r.q_water * 1.0 * BBL_TO_FT3 / SECONDS_PER_DAY
    q_g = r.q_oil * max(gor - R_s, 0.0) * B_g / SECONDS_PER_DAY

    area = np.pi / 4.0 * c.d_ti**2
    v_sL = (q_o + q_w) / area
    v_sg = q_g / area
    v_m = v_sL + v_sg

    q_L = q_o + q_w
    rho_L = (q_o * rho_o + q_w * rho_w) / q_L
    mu_o = float(pvt.viscosity_oil_live(R_s, T, api))
    mu_L = (q_o * mu_o + q_w * f.mu_water) / q_L
    mu_m = (mu_L * v_sL + MU_GAS_DEFAULT * v_sg) / v_m if v_m > 0 else mu_L

    sigma = regime.surface_tension_to_lbm_s2(float(pvt.surface_tension_oil_gas(p, T, api)))

    alpha = case.inclination
    f_g = float(regime.gas_holdup(v_sL, v_sg, c.d_ti, rho_L, rho_g, mu_L, sigma, alpha))
    pattern = int(regime.flow_pattern(v_sL, v_sg, c.d_ti, rho_L, rho_g, mu_L, sigma, alpha))
    rho_m = float(gradient.mixture_density(rho_g, rho_L, f_g))

    grad = gradient.pressure_gradient(
        rho_m=rho_m, v_m=v_m, v_sg=v_sg, d=c.d_ti, p=p,
        alpha=alpha, mu_m=mu_m, roughness=c.roughness,
    )

    return {
        "R_s": R_s, "B_o": B_o, "B_g": B_g, "Z": Z,
        "rho_o": rho_o, "rho_g": rho_g, "rho_L": rho_L, "rho_m": rho_m,
        "v_sL": v_sL, "v_sg": v_sg, "v_m": v_m,
        "mu_L": mu_L, "mu_m": mu_m, "sigma": sigma,
        "f_g": f_g, "pattern": pattern,
        "phi_oil": q_o / q_L,   # in-situ oil volume fraction of the liquid phase
        "grad_total": float(grad["total"]),
    }


def _mass_rate_lbm_hr(case: WellboreCase) -> float:
    """Total mass flow rate w [lbm/hr] from surface rates."""
    f, r = case.fluids, case.rates
    gamma_o = pvt.specific_gravity_oil(f.api)
    oil = r.q_oil * gamma_o * RHO_WATER_STD * BBL_TO_FT3
    water = r.q_water * f.gamma_w * RHO_WATER_STD * BBL_TO_FT3
    gas = r.q_gas * 1000.0 * f.gamma_g * RHO_AIR_STD
    return (oil + water + gas) / 24.0


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

def solve(case: WellboreCase, max_outer: int = 25, tol: float = 1e-3) -> WellboreSolution:
    """Solve the coupled wellbore P-T profile.

    Dispatches on ``case.well_type``: ``"production"`` runs the two-phase coupled
    Picard march (below); ``"injection"`` runs the single-phase liquid injection
    solver (``_solve_injection``).
    """
    if case.well_type == "injection":
        return _solve_injection(case)
    if case.well_type != "production":
        raise NotImplementedError(
            f"well_type must be 'production' or 'injection', got {case.well_type!r}."
        )

    n = case.n_segments
    md = np.linspace(0.0, case.md_total, n + 1)
    alpha = np.full(n + 1, case.inclination, dtype=float)
    dMD = np.diff(md)
    tvd = np.concatenate([[0.0], np.cumsum(np.sin(alpha[1:]) * dMD)])

    isothermal = case.thermal is None
    if isothermal:
        if case.isothermal_T is None:
            raise ValueError("isothermal_T must be set when thermal is None")
        T_ei = np.full(n + 1, case.isothermal_T)
        T_f = np.full(n + 1, case.isothermal_T)
    else:
        th = case.thermal
        g_G = (th.T_bottomhole - th.T_es) / tvd[-1]
        T_ei = th.T_es + g_G * tvd
        T_f = T_ei.copy()       # initial guess
        T_f[-1] = th.T_bottomhole

    # Thermal coefficients (constant along the well: U_to anchored or computed once).
    U_to = L_R = np.nan
    if not isothermal:
        th = case.thermal
        w = _mass_rate_lbm_hr(case)
        t_D = float(thermal.dimensionless_time(th.diffusivity, th.production_time, case.completion.r_wb))
        T_D = float(thermal.formation_temp_dimensionless(t_D))
        U_to = th.U_to if th.U_to is not None else _compute_U_to(case, w, T_D)
        L_R = float(thermal.relaxation_distance(w, th.cp, case.completion.r_to, U_to, th.k_e, T_D))
        g_G = (th.T_bottomhole - th.T_es) / tvd[-1]
        phi = thermal.phi_sagar(
            p_wh=case.p_wh - ATM_PSI, w=w / 3600.0, glr=case.rates.glr,
            api=case.fluids.api, gamma_g=case.fluids.gamma_g, g_G=g_G,
        )
        bracket = thermal.psi(g_G, case.inclination, th.cp, phi)
        lag = bracket / L_R   # asymptotic fluid-formation lag, degF

    p = np.empty(n + 1)
    node = [None] * (n + 1)
    iterations = 0
    for it in range(max_outer):
        iterations = it + 1
        # --- pressure march, top-down ---
        p_new = np.empty(n + 1)
        p_new[0] = case.p_wh
        node[0] = _node_hydraulics(p_new[0], T_f[0], case)
        for j in range(1, n + 1):
            p_new[j] = p_new[j - 1] + node[j - 1]["grad_total"] * dMD[j - 1]
            node[j] = _node_hydraulics(p_new[j], T_f[j], case)

        # --- temperature march, bottom-up ---
        if isothermal:
            T_new = T_f
        else:
            T_new = T_ei.copy()
            T_new[-1] = case.thermal.T_bottomhole
            for j in range(n - 1, -1, -1):
                E = np.exp(-L_R * dMD[j])
                T_new[j] = T_ei[j] + (T_new[j + 1] - T_ei[j + 1]) * E + lag * (1.0 - E)

        dp = np.max(np.abs(p_new - p)) if it > 0 else np.inf
        dT = np.max(np.abs(T_new - T_f))
        p, T_f = p_new, T_new
        if it > 0 and dp < tol and dT < tol:
            break

    return WellboreSolution(
        md=md, tvd=tvd, alpha=alpha, p=p, T_f=T_f, T_ei=T_ei,
        pattern=np.array([nd["pattern"] for nd in node]),
        f_g=np.array([nd["f_g"] for nd in node]),
        rho_m=np.array([nd["rho_m"] for nd in node]),
        rho_g=np.array([nd["rho_g"] for nd in node]),
        rho_L=np.array([nd["rho_L"] for nd in node]),
        v_sg=np.array([nd["v_sg"] for nd in node]),
        v_sL=np.array([nd["v_sL"] for nd in node]),
        grad_total=np.array([nd["grad_total"] for nd in node]),
        R_s=np.array([nd["R_s"] for nd in node]),
        rho_o=np.array([nd["rho_o"] for nd in node]),
        f_oil=np.array([nd["phi_oil"] for nd in node]),
        U_to=U_to, L_R=L_R, iterations=iterations,
    )


def _solve_injection(case: WellboreCase) -> WellboreSolution:
    """Solve a single-phase liquid INJECTION well (acid-injection analog).

    Mirrors the production thermal march with three flips (Hasan-Kabir App 7-D): wellhead temperature BC -> march **top-down**; relaxation lag
    **subtracted** (cold fluid trails below the warming formation); source ``psi``
    with **phi = 0** (``phi_sagar`` is two-phase-production-calibrated). The march

        T_f,b = T_ei,b + (T_f,a - T_ei,a) e^{-L_R dMD} - (psi/L_R)(1 - e^{-L_R dMD})

    (a shallower, b deeper) is the recurrence form of the App 7-D steady solution
    Eq 7-D-7; it is exact for the vertical worked example and stays
    inclination-correct on deviated/horizontal trajectories (T_ei from TVD, the
    relaxation along MD, the geothermal/adiabatic terms projected by sin(alpha)).

    The flow is single-phase liquid: f_g = 0, pattern = liquid, density =
    gamma_w * rho_water, pressure gradient = hydrostatic **minus** single-phase
    wall friction (friction opposes the downward injection). Pressure and
    temperature decouple for a constant-density liquid, so a single pass
    suffices. ``thermal=None`` runs an isothermal injection (P + single-phase
    state only).
    """
    f, c = case.fluids, case.completion
    n = case.n_segments
    md = np.linspace(0.0, case.md_total, n + 1)
    alpha = np.full(n + 1, case.inclination, dtype=float)
    dMD = np.diff(md)
    tvd = np.concatenate([[0.0], np.cumsum(np.sin(alpha[1:]) * dMD)])

    # --- single-phase liquid hydraulics (constant along the well) ---
    rho_L = f.gamma_w * RHO_WATER_STD                       # injected-liquid density
    area = np.pi / 4.0 * c.d_ti**2
    q_inj = case.rates.q_water * BBL_TO_FT3 / SECONDS_PER_DAY   # ft^3/s
    if q_inj <= 0.0:
        raise ValueError("injection well requires rates.q_water > 0 (the injected liquid rate)")
    v_sL = q_inj / area
    Re = float(gradient.mixture_reynolds(rho_L, v_sL, c.d_ti, f.mu_water))
    f_d = float(gradient.friction_factor_zigrang(Re, c.roughness / c.d_ti))
    hydrostatic = np.sin(case.inclination) * rho_L / PSF_PER_PSI
    friction = f_d * rho_L * v_sL**2 / (2.0 * c.d_ti * G_C * PSF_PER_PSI)
    grad = hydrostatic - friction                          # injection: friction opposes descent
    p = case.p_wh + grad * md                              # linear (incompressible liquid)

    # --- temperature: wellhead-BC relaxation marched top-down ---
    U_to = L_R = np.nan
    th = case.thermal
    if th is None:
        if case.isothermal_T is None:
            raise ValueError("isothermal injection requires isothermal_T")
        T_ei = np.full(n + 1, case.isothermal_T)
        T_f = T_ei.copy()
    else:
        if th.T_injection is None:
            raise ValueError(
                "injection well requires thermal.T_injection (the wellhead "
                "injected-fluid temperature)"
            )
        w = rho_L * q_inj * 3600.0                         # lbm/hr
        t_D = float(thermal.dimensionless_time(th.diffusivity, th.production_time, c.r_wb))
        T_D = float(thermal.formation_temp_dimensionless(t_D))
        U_to = th.U_to if th.U_to is not None else _compute_U_to(case, w, T_D)
        L_R = float(thermal.relaxation_distance(w, th.cp, c.r_to, U_to, th.k_e, T_D))
        # Geothermal gradient from the two formation-temperature anchors; a
        # near-horizontal lateral has ~no TVD change (flat formation) -> g_G = 0.
        g_G = (th.T_bottomhole - th.T_es) / tvd[-1] if tvd[-1] > 1e-6 else 0.0
        T_ei = th.T_es + g_G * tvd
        psi = float(thermal.psi(g_G, case.inclination, th.cp, phi=0.0))   # NO phi_sagar
        lag = psi / L_R
        T_f = T_ei.copy()
        T_f[0] = th.T_injection
        for j in range(1, n + 1):
            E = np.exp(-L_R * dMD[j - 1])
            T_f[j] = T_ei[j] + (T_f[j - 1] - T_ei[j - 1]) * E - lag * (1.0 - E)

    # Non-zero gas-density placeholder so the acoustic model's f_g-weighted gas term is a
    # well-defined 0 * (...) rather than 0/0 (single-phase injection has no gas).
    T_ref = th.T_injection if th is not None else case.isothermal_T
    rho_g_nominal = float(
        pvt.density_gas(case.p_wh, T_ref, f.gamma_g, float(pvt.z_factor_dak(case.p_wh, T_ref, f.gamma_g)))
    )
    ones = np.ones(n + 1)
    return WellboreSolution(
        md=md, tvd=tvd, alpha=alpha, p=p, T_f=T_f, T_ei=T_ei,
        pattern=np.full(n + 1, regime.PATTERN_LIQUID),
        f_g=np.zeros(n + 1),
        rho_m=rho_L * ones, rho_g=rho_g_nominal * ones, rho_L=rho_L * ones,
        v_sg=np.zeros(n + 1), v_sL=v_sL * ones, grad_total=grad * ones,
        # Single-phase liquid: no dissolved gas, no oil -> the acoustic model's liquid
        # sound speed reduces to pure water (acid analog).
        R_s=np.zeros(n + 1), rho_o=rho_L * ones, f_oil=np.zeros(n + 1),
        well_type="injection",
        U_to=U_to, L_R=L_R, iterations=1,
    )


def _compute_U_to(case: WellboreCase, w: float, T_D: float) -> float:
    """Overall heat-transfer coefficient from the App 6-A chain, when annulus
    fluid properties are supplied. Anchor ``ThermalProps.U_to`` directly instead
    if the annulus density/expansivity are unknown (as in data/cases/sagar1991.yaml).
    """
    th = case.thermal
    a = th.annulus
    if a is None:
        raise ValueError(
            "ThermalProps.U_to is None and no annulus properties given -- "
            "cannot compute U_to. Supply U_to (anchored) or annulus={k_a, rho_a, "
            "cp_a, mu_a, beta_a}."
        )
    c = case.completion
    geom = {
        "r_ti": c.d_ti / 2.0, "r_to": c.d_to / 2.0, "r_ci": c.d_ci / 2.0,
        "r_co": c.d_co / 2.0, "r_wb": c.d_wb / 2.0,
    }
    # Tubing forced convection (Dittus-Boelter); production -> n = 0.3 (cooled).
    v_t = case.rates.q_oil * BBL_TO_FT3 / SECONDS_PER_DAY / (np.pi / 4.0 * c.d_ti**2)
    h_t = float(thermal.forced_convection_coefficient(
        c.d_ti, max(v_t, 0.1), a.get("rho_a", 50.0), a.get("mu_t", 1.0),
        th.cp, a.get("k_f", 0.1), heating=False,
    ))
    res = thermal.solve_annulus_delta_T(
        delta_T_total=a.get("delta_T_total", 20.0), geom=geom, annulus=a,
        h_t=h_t, k_t=c.k_tubing, k_c=c.k_casing, k_cem=c.k_cement,
    )
    return float(res["U_to"])
