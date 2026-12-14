"""Wellbore-solver case loader: one human-editable YAML fully specifies a
:class:`das.physics.wellbore.WellboreCase` run.

YAML -> frozen dataclass. Case
files live in ``data/cases/``. A *case* holds everything the coupled solver
consumes -- completion geometry, fluid PVT params, surface rates, and the P/T
boundary conditions -- so a solver run is fully specified by a single file.

Human-friendly unit conveniences applied on load (everything else is already in
the solver's US field units -- degF, Btu, STB/D, MScf/D):

  * completion diameters in **inches**           -> ft   (``Completion.from_inches``)
  * inclination in **degrees from horizontal**   -> rad  (90 deg = vertical)
  * wellhead pressure in **psig**                -> psia (+ 1 atm)

Schema (see ``data/cases/fe31.yaml`` and ``sagar1991.yaml`` for worked files)::

    case:        {name, description?, well_type?}
    geometry:    {md_total_ft, n_segments, inclination_deg}
    boundary:    {p_wh_psig, isothermal_T_degF | thermal:{...}}
    completion:  {d_ti_in, d_to_in, d_ci_in, d_co_in, d_wb_in,
                  roughness_ft?, k_tubing?, k_casing?, k_cement?}
    fluids:      {api, gamma_g, gamma_w?, p_bubble_psia?, mu_water_cp?}
    rates:       {q_oil_stbd, q_water_stbd, q_gas_mscfd}

``boundary`` must carry exactly one of ``isothermal_T_degF`` (isothermal run) or
a ``thermal`` sub-block (coupled P-T run); supplying both or neither is an error.

For an **injection** well set ``case.well_type: injection`` and add
``T_injection_degF`` (wellhead injected-fluid temperature) to the ``thermal``
block; ``rates.q_water_stbd`` is the injected-liquid rate (q_oil/q_gas = 0).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from das.config import CASES_DIR
from das.physics.wellbore import (
    ATM_PSI,
    Completion,
    Fluids,
    Rates,
    ThermalProps,
    WellboreCase,
)


def _require(d: dict, key: str, ctx: str):
    try:
        return d[key]
    except (KeyError, TypeError):
        raise ValueError(f"case file missing required key {ctx}.{key!r}") from None


def _thermal(block: dict) -> ThermalProps:
    return ThermalProps(
        T_es=float(_require(block, "T_surface_degF", "boundary.thermal")),
        T_bottomhole=float(_require(block, "T_bottomhole_degF", "boundary.thermal")),
        production_time=float(_require(block, "production_time_hr", "boundary.thermal")),
        k_e=float(_require(block, "k_e", "boundary.thermal")),
        diffusivity=float(_require(block, "diffusivity_ft2_hr", "boundary.thermal")),
        cp=float(_require(block, "cp", "boundary.thermal")),
        U_to=None if block.get("U_to") is None else float(block["U_to"]),
        annulus=block.get("annulus"),
        T_injection=None if block.get("T_injection_degF") is None
        else float(block["T_injection_degF"]),
    )


def load_case(path: str | Path) -> WellboreCase:
    """Load a wellbore-solver case YAML and return a :class:`WellboreCase`."""
    path = Path(path)
    with path.open() as f:
        doc = yaml.safe_load(f)

    case = doc.get("case", {})
    geom = _require(doc, "geometry", "")
    boundary = _require(doc, "boundary", "")
    comp = _require(doc, "completion", "")
    fluids = _require(doc, "fluids", "")
    rates = _require(doc, "rates", "")

    has_thermal = boundary.get("thermal") is not None
    has_iso = boundary.get("isothermal_T_degF") is not None
    if has_thermal == has_iso:
        raise ValueError(
            "boundary must carry exactly one of 'thermal' or 'isothermal_T_degF' "
            f"(got thermal={has_thermal}, isothermal={has_iso}) in {path}"
        )

    comp_kw = {
        k: comp[y]
        for k, y in (
            ("roughness", "roughness_ft"),
            ("k_tubing", "k_tubing"),
            ("k_casing", "k_casing"),
            ("k_cement", "k_cement"),
        )
        if comp.get(y) is not None
    }
    completion = Completion.from_inches(
        float(_require(comp, "d_ti_in", "completion")),
        float(_require(comp, "d_to_in", "completion")),
        float(_require(comp, "d_ci_in", "completion")),
        float(_require(comp, "d_co_in", "completion")),
        float(_require(comp, "d_wb_in", "completion")),
        **comp_kw,
    )

    fluid_kw = {}
    if fluids.get("p_bubble_psia") is not None:
        fluid_kw["p_bubble"] = float(fluids["p_bubble_psia"])
    if fluids.get("mu_water_cp") is not None:
        fluid_kw["mu_water"] = float(fluids["mu_water_cp"])
    fluid = Fluids(
        api=float(_require(fluids, "api", "fluids")),
        gamma_g=float(_require(fluids, "gamma_g", "fluids")),
        gamma_w=float(fluids.get("gamma_w", 1.0)),
        **fluid_kw,
    )

    rate = Rates(
        q_oil=float(_require(rates, "q_oil_stbd", "rates")),
        q_water=float(_require(rates, "q_water_stbd", "rates")),
        q_gas=float(_require(rates, "q_gas_mscfd", "rates")),
    )

    return WellboreCase(
        name=case.get("name", path.stem),
        md_total=float(_require(geom, "md_total_ft", "geometry")),
        n_segments=int(_require(geom, "n_segments", "geometry")),
        inclination=np.radians(float(_require(geom, "inclination_deg", "geometry"))),
        p_wh=float(_require(boundary, "p_wh_psig", "boundary")) + ATM_PSI,
        completion=completion,
        fluids=fluid,
        rates=rate,
        thermal=_thermal(boundary["thermal"]) if has_thermal else None,
        isothermal_T=None if has_thermal else float(boundary["isothermal_T_degF"]),
        well_type=case.get("well_type", "production"),
    )


def load_named_case(name: str) -> WellboreCase:
    """Convenience: load ``data/cases/<name>.yaml`` from the repo."""
    return load_case(CASES_DIR / f"{name}.yaml")
