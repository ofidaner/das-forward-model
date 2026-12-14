"""Acoustics of the two-phase wellbore mixture for the DAS forward model.

The flow and thermal model (``pvt`` + ``regime`` + ``thermal`` + ``wellbore``)
produces the in-situ flow state at every depth -- holdup ``f_g``, phase
densities, superficial velocities, pressure, temperature. This module turns that
flow state into the **acoustic** quantities the optical/readout model
(``optics``) propagates: the speed of
sound of the mixture and the velocities at which acoustic waves are advected up
and down the moving fluid column.

The chain:

    1. Wood's equation       c_m  -- low-frequency sound speed of the
                                    homogeneous oil/gas mixture
    2. Korteweg / tube wave  c_t  -- c_m corrected for the compliance of the
                                    steel pipe wall
    3. Advected wave speeds  v±   -- c_t carried by the flowing column,
                                    v± = j ± c_t

Two physics decisions are documented where they are made:

* **Kinematic advection (bulk volumetric flux j = v_sg + v_sL).** The acoustic /
  turbulence perturbation pattern is convected past the fiber at the bulk
  volumetric flux ``j = v_sg + v_sL`` -- the no-slip mixture velocity -- which is
  what the distributed-sensing and multiphase-metering f-k canon (Unalmis;
  CiDRA/Gysling) uses as the convection speed in ``v± = j ± c_t``. Slip is *not*
  ignored and *not* double-counted: it enters the model through the in-situ slip
  holdup ``f_g`` carried by Wood's ``c_m`` and the mixture density ``rho_m``.
  Advection is kinematic, so the mass-weighted center-of-mass velocity ``v_cm``
  is not the convection velocity; the no-slip ``j`` is.
  ``center_of_mass_velocity`` is retained as a documented momentum-frame
  alternative (``sound_speed_profile(..., advection="barycentric")``); the two
  agree only when ``rho_g = rho_L``. See ``volumetric_flux``.

* **Validity envelope (state it, don't hide it).** Wood's equation is the
  low-frequency, no-acoustic-slip homogeneous limit -- best for finely dispersed
  bubbly flow, weakest for slug/annular where a Taylor bubble approaches the
  acoustic wavelength at kHz (dispersion this model ignores). The advected-wave
  picture also assumes ``M = v_cm / c_t << 1``; in gas-rich corners where Wood's
  ``c_m`` collapses, ``c_minus`` can change sign (both waves travel downstream).
  ``sound_speed_profile`` returns the Mach number so the caller can flag that
  regime rather than silently trusting v±.

Units: US field units, consistent with the rest of ``das.physics``.

    velocity / sound speed   ft/s
    density rho              lbm/ft^3
    diameter, wall thickness ft
    Young's modulus E        lbf/ft^2
    temperature T            degF
    pressure p               psia

Wood's equation (``wood_sound_speed``) is unit-*agnostic* -- it carries no
``g_c``, so any coherent (rho, c) set works and it can be checked directly
against the SI air-water textbook value. The Korteweg correction mixes a
``rho c^2`` (lbm-based) term against ``E`` (lbf-based) and so needs ``g_c``;
pass ``g_c=1.0`` to evaluate it in a coherent SI/CGS system.

Functions accept scalars or numpy arrays via numpy broadcasting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from das.physics import pvt
from das.physics.constants import DEGF_TO_DEGR, G_C, PSF_PER_PSI, RHO_WATER_STD

if TYPE_CHECKING:  # avoid importing the solver at runtime (no cycle, lighter import)
    from das.physics.wellbore import Completion, Fluids, WellboreSolution

# Young's modulus of carbon steel, ~30e6 psi expressed in lbf/ft^2 for the
# Korteweg correction (pipe-wall stiffness of the tubing/casing the fiber reads).
YOUNGS_MODULUS_STEEL = 30.0e6 * PSF_PER_PSI  # lbf/ft^2

# Representative DEAD-oil acoustic velocity, ft/s (~1280 m/s). No longer the
# ``sound_speed_profile`` default -- that now computes a live-oil/water Wood blend
# (Batzle-Wang) per node. Kept as the dead-oil reference value (the error-budget
# baseline; the bias this blend removes) and as an explicit ``c_L=`` override.
DEFAULT_OIL_SOUND_SPEED = 4200.0  # ft/s

# Isentropic exponent (ratio of specific heats) for a typical hydrocarbon gas.
GAS_SPECIFIC_HEAT_RATIO = 1.28

# Universal gas constant in ft*lbf/(lbmol*degR): the psia*ft^3 form from pvt
# times 144 in^2/ft^2. Used by the ideal-gas sound speed (an energy, not a PV,
# form), so it must be the ft*lbf version, not pvt.R_GAS_FIELD directly.
R_GAS_FT_LBF = pvt.R_GAS_FIELD * PSF_PER_PSI  # ~1545.3


def wood_sound_speed(f_g, rho_g, rho_L, c_g, c_L):
    """Low-frequency mixture sound speed c_m [ft/s], Wood's equation (paper Eq. 8).

        1 / (rho_m c_m^2) = f_g / (rho_g c_g^2) + (1 - f_g) / (rho_L c_L^2)
        rho_m            = f_g rho_g + (1 - f_g) rho_L

    i.e. the mixture isothermal/isentropic compressibility is the volume-fraction
    (holdup) weighted sum of the phase compressibilities, and the density is the
    holdup-weighted sum. ``f_g`` is the **in-situ slip holdup** from
    ``regime.gas_holdup`` (the same fraction ``gradient.mixture_density`` uses),
    NOT the no-slip fraction v_sg/v_m -- this keeps c_m consistent with the
    hydrostatic head.

    Wood's c_m has the famous non-monotone behavior: at intermediate void
    fraction it drops *below* both phase sound speeds (air-water bottoms out near
    23 m/s around f_g ~ 0.5). Validity: low frequency, no acoustic slip,
    homogeneous mixture -- strongest for finely dispersed bubbly flow.

    Carries no ``g_c`` (rho appears as a ratio rho_m/rho_i), so any coherent
    (rho, c) unit set returns c_m in those same length/time units.

    Parameters
    ----------
    f_g : array_like
        In-situ gas volume fraction (slip holdup), 0..1.
    rho_g, rho_L : array_like
        Gas and liquid in-situ densities, lbm/ft^3.
    c_g, c_L : array_like
        Sound speed within the gas and liquid phases, ft/s
        (see ``sound_speed_ideal_gas`` / ``sound_speed_liquid``).
    """
    f_g = np.asarray(f_g, dtype=float)
    rho_g = np.asarray(rho_g, dtype=float)
    rho_L = np.asarray(rho_L, dtype=float)
    c_g = np.asarray(c_g, dtype=float)
    c_L = np.asarray(c_L, dtype=float)

    rho_m = f_g * rho_g + (1.0 - f_g) * rho_L
    compressibility = f_g / (rho_g * c_g**2) + (1.0 - f_g) / (rho_L * c_L**2)
    return 1.0 / np.sqrt(rho_m * compressibility)


def korteweg_sound_speed(c_m, rho_m, diameter, wall_thickness, youngs_modulus, g_c=G_C):
    """Tube-wave (Korteweg) sound speed c_t [ft/s]: the mixture sound speed
    slowed by the radial compliance of the pipe wall (paper Eq. 9; the paper
    writes the symbolic no-g_c form -- g_c enters here for field units only).

        c_t = c_m / sqrt( 1 + rho_m c_m^2 d / (g_c E h) )

    The dimensionless group ``rho_m c_m^2 d / (g_c E h)`` is the ratio of fluid
    bulk stiffness to wall hoop stiffness (thin-wall Korteweg-Joukowsky). When
    the pipe is rigid (E -> inf or h -> inf) c_t -> c_m; a compliant wall lets the
    pipe "breathe", lowering the effective stiffness and the wave speed.

    ``g_c`` makes the stiffness ratio dimensionless in the English-engineering
    system (rho c^2 is lbm-based, E is lbf-based). Pass ``g_c=1.0`` for a
    coherent SI/CGS evaluation (rho in kg/m^3, c & d & h in m, E in Pa).

    Parameters
    ----------
    c_m : array_like
        Wood mixture sound speed, ft/s.
    rho_m : array_like
        In-situ mixture density, lbm/ft^3 (``gradient.mixture_density``).
    diameter : array_like
        Pipe inner diameter d, ft (the flow conduit -- tubing for production).
    wall_thickness : array_like
        Pipe wall thickness h, ft (``tubing_wall``).
    youngs_modulus : array_like
        Young's modulus E of the pipe wall, lbf/ft^2
        (``YOUNGS_MODULUS_STEEL`` for steel).
    g_c : float
        Gravitational conversion constant, lbm-ft/(lbf-s^2). Default field-unit
        value; pass 1.0 for coherent SI.
    """
    c_m = np.asarray(c_m, dtype=float)
    rho_m = np.asarray(rho_m, dtype=float)
    d = np.asarray(diameter, dtype=float)
    h = np.asarray(wall_thickness, dtype=float)
    E = np.asarray(youngs_modulus, dtype=float)

    compliance = rho_m * c_m**2 * d / (g_c * E * h)
    return c_m / np.sqrt(1.0 + compliance)


def volumetric_flux(v_sg, v_sL):
    """Bulk volumetric flux j [ft/s] -- the no-slip mixture velocity, and the
    **default** velocity used to advect the acoustic wave (paper Eq. 10,
    c_± = j ± c_t).

        j = v_sg + v_sL

    The sum of the superficial velocities is the total volumetric throughput per
    unit pipe area, i.e. the kinematic speed at which the mixture (and the
    turbulence / acoustic perturbation pattern it carries) is convected along the
    pipe. This is the convection velocity the distributed-acoustic and multiphase-
    metering f-k literature (Unalmis; CiDRA/Gysling) advects with. Advection is
    *kinematic*: the phase slip is already carried by the in-situ holdup ``f_g``
    inside Wood's ``c_m`` and ``rho_m``, so it must not be folded into the
    convection velocity a second time. ``center_of_mass_velocity`` (mass-weighted)
    is the documented momentum-frame alternative; the two agree only when the
    phase densities are equal.

    Parameters
    ----------
    v_sg, v_sL : array_like
        Superficial gas and liquid velocities, ft/s.
    """
    v_sg = np.asarray(v_sg, dtype=float)
    v_sL = np.asarray(v_sL, dtype=float)
    return v_sg + v_sL


def center_of_mass_velocity(rho_g, rho_L, v_sg, v_sL, f_g):
    """Mass-weighted (center-of-mass / barycentric) mixture velocity v_cm [ft/s].

        v_cm  = (rho_g v_sg + rho_L v_sL) / rho_m
        rho_m = rho_g f_g + rho_L (1 - f_g)

    The numerator (rho_g v_sg + rho_L v_sL) is the total mass flux per unit area
    -- the in-situ momentum per unit volume, since rho_g f_g v_g = rho_g v_sg and
    likewise for liquid, so the superficial velocities already carry the slip.
    Dividing by the in-situ holdup-weighted density gives the barycentric
    velocity, the velocity in the mixture *momentum* equation.

    **This is the documented alternative, not the default advection velocity.**
    The default is the kinematic ``volumetric_flux`` j = v_sg + v_sL: advecting
    an acoustic perturbation is a kinematic convection, and the slip is already
    accounted for in the holdup-weighted ``c_m``/``rho_m`` (see module docstring).
    Use this via ``sound_speed_profile(...,
    advection="barycentric")`` for a momentum-frame sensitivity check.

    Contrast the no-slip volumetric sum j = v_sg + v_sL: v_cm = j only when
    rho_g = rho_L; otherwise v_cm < j because the light gas carries little
    momentum.

    Parameters
    ----------
    rho_g, rho_L : array_like
        Gas and liquid in-situ densities, lbm/ft^3.
    v_sg, v_sL : array_like
        Superficial gas and liquid velocities, ft/s.
    f_g : array_like
        In-situ gas volume fraction (slip holdup) from ``regime.gas_holdup``.
    """
    rho_g = np.asarray(rho_g, dtype=float)
    rho_L = np.asarray(rho_L, dtype=float)
    v_sg = np.asarray(v_sg, dtype=float)
    v_sL = np.asarray(v_sL, dtype=float)
    f_g = np.asarray(f_g, dtype=float)

    mass_flux = rho_g * v_sg + rho_L * v_sL
    rho_m = rho_g * f_g + rho_L * (1.0 - f_g)
    return mass_flux / rho_m


def advected_wave_speeds(j, c_t):
    """Up/downstream advected acoustic wave speeds v± [ft/s] in the lab frame.

    Paper notation (Eq. 10): c_+ = c_plus, c_- = c_minus, j = j. The
    code keeps the historical v_± field names because saved data artifacts
    (results/uncertainty_mc CSVs) and the test suite reference them; the
    mapping to the paper symbols is one-to-one.

        c_plus  = j + c_t     (down-going wave, toward increasing MD)
        c_minus = j - c_t     (up-going wave, toward decreasing MD)

    ``j`` is signed along measured depth: positive when the flow runs
    toward increasing MD (injection), negative when it runs toward the wellhead
    (production). The wave travelling with the flow is therefore the down-going
    one for injection and the up-going one for production.

    In the (f, k) / waterfall image these are the two slopes of the V-shaped
    acoustic signature the inverse problem fits. ``j`` is the kinematic
    ``volumetric_flux`` j = v_sg + v_sL by default (``center_of_mass_velocity``
    is the documented momentum-frame alternative), with the sign described above.

    Note the signs at Mach >= 1 (``|j| > c_t``, possible in gas-rich
    corners where Wood's c_m collapses): the wave running against the flow is
    swept along with it, so c_minus turns positive (injection) or c_plus turns
    negative (production). That sign flip is physical and is returned as-is,
    not clamped.

    Returns
    -------
    dict with keys ``c_plus``, ``c_minus``, ``j``, ``c_t``.
    """
    j = np.asarray(j, dtype=float)
    c_t = np.asarray(c_t, dtype=float)
    return {
        "c_plus": j + c_t,
        "c_minus": j - c_t,
        "j": j,
        "c_t": c_t,
    }


def sound_speed_ideal_gas(T_degF, gamma_g, k=GAS_SPECIFIC_HEAT_RATIO, Z=1.0):
    """Sound speed within the gas phase c_g [ft/s], ideal/real-gas form.

        c_g = sqrt( k Z R T g_c / M_g ),   M_g = gamma_g * M_air

    ``R`` is the ft*lbf form (``R_GAS_FT_LBF``); ``g_c`` converts the lbf-based
    energy term to lbm-based ft^2/s^2. Real-gas compressibility enters through
    ``Z`` (pass ``pvt.z_factor_dak(p, T_R, gamma_g)`` for fidelity); the
    additional ``(d ln Z / d ln p)`` acoustic term is neglected.

    Parameters
    ----------
    T_degF : array_like
        Temperature, degF.
    gamma_g : array_like
        Gas specific gravity (air = 1).
    k : float
        Isentropic exponent c_p/c_v (~1.28 for natural gas).
    Z : array_like
        Gas compressibility factor (default 1.0 = ideal).
    """
    T_R = np.asarray(T_degF, dtype=float) + DEGF_TO_DEGR
    gamma_g = np.asarray(gamma_g, dtype=float)
    Z = np.asarray(Z, dtype=float)
    M_g = gamma_g * pvt.M_AIR
    return np.sqrt(k * Z * R_GAS_FT_LBF * T_R * G_C / M_g)


def sound_speed_liquid(bulk_modulus, rho_L):
    """Sound speed within the liquid phase c_L [ft/s] from its bulk modulus.

        c_L = sqrt( K g_c / rho_L )

    Parameters
    ----------
    bulk_modulus : array_like
        Isentropic bulk modulus K of the liquid, lbf/ft^2.
    rho_L : array_like
        Liquid density, lbm/ft^3.

    ``sound_speed_profile`` computes the liquid sound speed from the Batzle-Wang
    leaves by default; use this bulk-modulus form when a measured/correlated K is
    available.
    """
    K = np.asarray(bulk_modulus, dtype=float)
    rho_L = np.asarray(rho_L, dtype=float)
    return np.sqrt(K * G_C / rho_L)


# --- Batzle-Wang (1992) fluid-acoustic correlations -----------------------
# "Seismic properties of pore fluids", Geophysics 57(11):1396-1408. The standard
# reference for live-oil and brine sound speed; works in SI/metric, so these
# leaves take field-unit inputs and convert internally (mirroring how thermal.py
# converts cp->lbm/ft-s). They REPLACE the dead-oil constant DEFAULT_OIL_SOUND_SPEED
# as the default liquid sound speed, removing two tens-of-percent biases
# (dissolved gas lowers oil c_L; a water-cut liquid is dominated by water c_L).
PSI_TO_MPA = 0.00689476          # 1 psia -> MPa
M_PER_S_TO_FT_PER_S = 3.280839895  # 1 m/s -> ft/s
SCF_STB_TO_L_PER_L = 0.178108    # 1 scf/STB dissolved gas -> L gas / L oil (BW R_G)


def _degf_to_degc(T_degF):
    return (np.asarray(T_degF, dtype=float) - 32.0) / 1.8


def sound_speed_oil_live(p, T_degF, api, gamma_g, rs=0.0):
    """Live-oil sound speed c_L [ft/s], Batzle-Wang (1992) eqs. 19-21.

    Dissolved gas makes oil more compressible, so c_L falls as the solution GOR
    ``rs`` rises -- the dead-oil constant ``DEFAULT_OIL_SOUND_SPEED`` (4200 ft/s)
    over-predicts a saturated oil by ~10-20%. Set ``rs=0`` for the dead-oil limit.

    Batzle-Wang work in metric (degC, MPa, g/cm^3, m/s); the inputs here are field
    units and are converted internally. The velocity uses a *pseudodensity* rho'
    that folds the dissolved gas and shrinkage into an effective oil density:

        rho_0 = 141.5 / (API + 131.5)                    [g/cm^3, ref oil density]
        R_G   = rs * 0.178108                            [L/L, BW gas-oil ratio]
        B_0   = 0.972 + 0.00038 (2.4 R_G sqrt(gamma_g/rho_0) + T + 17.8)^1.175
        rho'  = rho_0 / (B_0 (1 + 0.001 R_G))
        V     = 2096 sqrt(rho'/(2.6-rho')) - 3.7 T + 4.64 P
                + 0.0115 (4.12 sqrt(1.08/rho' - 1) - 1) T P          [m/s]

    Parameters
    ----------
    p : array_like
        Pressure, psia.
    T_degF : array_like
        Temperature, degF.
    api : float
        Oil API gravity, degrees.
    gamma_g : float
        Gas specific gravity (air = 1).
    rs : array_like
        Solution gas-oil ratio, scf/STB (in-situ dissolved gas; ``pvt.rs_standing``
        clamped at the producing GOR). Default 0 = dead oil.
    """
    P = np.asarray(p, dtype=float) * PSI_TO_MPA
    T = _degf_to_degc(T_degF)
    rho_0 = 141.5 / (api + 131.5)
    R_G = np.asarray(rs, dtype=float) * SCF_STB_TO_L_PER_L

    B_0 = 0.972 + 0.00038 * (
        2.4 * R_G * np.sqrt(gamma_g / rho_0) + T + 17.8
    ) ** 1.175
    rho_p = rho_0 / (B_0 * (1.0 + 0.001 * R_G))

    V = (
        2096.0 * np.sqrt(rho_p / (2.6 - rho_p))
        - 3.7 * T
        + 4.64 * P
        + 0.0115 * (4.12 * np.sqrt(1.08 / rho_p - 1.0) - 1.0) * T * P
    )
    return V * M_PER_S_TO_FT_PER_S


# Batzle-Wang pure-water velocity coefficient matrix w_ij (eq. 27, Table 1):
# V_w = sum_{i=0..4} sum_{j=0..3} w_ij T^i P^j  (T degC, P MPa, V m/s).
_BW_WATER_W = np.array([
    [ 1402.85,     1.524,      3.437e-3,  -1.197e-5],
    [    4.871,   -0.0111,     1.739e-4,  -1.628e-6],
    [   -0.04783,  2.747e-4,  -2.135e-6,   1.237e-8],
    [    1.487e-4, -6.503e-7, -1.455e-8,   1.327e-10],
    [   -2.197e-7,  7.987e-10, 5.230e-11, -4.614e-13],
])


def sound_speed_water(p, T_degF, salinity_ppm=0.0):
    """Brine (water) sound speed c_L [ft/s], Batzle-Wang (1992) eqs. 27-29.

    Pure water from the 5x4 polynomial in (T, P); a salinity correction (NaCl
    weight fraction S) adds the brine terms. Default ``salinity_ppm=0`` gives
    pure water (~1482 m/s = 4862 ft/s at 20 degC, 0.1 MPa). For the water-cut
    production cases the liquid sound speed is dominated by this term, not the oil.

    Parameters
    ----------
    p : array_like
        Pressure, psia.
    T_degF : array_like
        Temperature, degF.
    salinity_ppm : float
        Salinity as NaCl, parts per million by weight (S = salinity_ppm * 1e-6).
    """
    P = np.asarray(p, dtype=float) * PSI_TO_MPA
    T = _degf_to_degc(T_degF)

    V_w = np.zeros(np.broadcast(P, T).shape, dtype=float)
    for i in range(5):
        for j in range(4):
            V_w = V_w + _BW_WATER_W[i, j] * T**i * P**j

    S = salinity_ppm * 1.0e-6
    if S != 0.0:
        V_w = (
            V_w
            + S * (1170.0 - 9.6 * T + 0.055 * T**2 - 8.5e-5 * T**3
                   + 2.6 * P - 0.0029 * T * P - 0.0476 * P**2)
            + S**1.5 * (780.0 - 10.0 * P + 0.16 * P**2)
            - 1820.0 * S**2
        )
    return V_w * M_PER_S_TO_FT_PER_S


def tubing_wall(completion: "Completion"):
    """(inner diameter d, wall thickness h) of the flow conduit [ft, ft].

    The Korteweg correction needs the pipe the fluid flows through -- the
    production tubing -- so d = d_ti and h = (d_to - d_ti)/2 from the
    ``Completion`` geometry.
    """
    d = completion.d_ti
    h = 0.5 * (completion.d_to - completion.d_ti)
    return d, h


@dataclass
class AcousticProfile:
    """Depth-resolved acoustic state -- the input the optical/readout model
    (``optics``) propagates. All arrays share the per-node grid of the source
    ``WellboreSolution`` (index 0 = wellhead).

    Attributes (all ft/s unless noted)
    ----------
    md : measured depth, ft
    c_g : sound speed within the gas phase
    c_m : Wood mixture sound speed
    c_t : Korteweg tube-wave sound speed (c_t <= c_m)
    j : advection (convection) velocity carrying the wave -- bulk
        volumetric flux j = v_sg + v_sL by default (kinematic); the center-of-mass
        velocity if ``sound_speed_profile(..., advection="barycentric")``
    c_plus, c_minus : up/downstream advected wave speeds j ± c_t
    mach : |j| / c_t -- the v± picture assumes this is << 1; where it
        approaches/exceeds 1 (gas-rich Wood-collapse corners) c_minus changes
        sign and the homogeneous model is out of its validity envelope.
    """

    md: np.ndarray
    c_g: np.ndarray
    c_m: np.ndarray
    c_t: np.ndarray
    j: np.ndarray
    c_plus: np.ndarray
    c_minus: np.ndarray
    mach: np.ndarray
    # liquid-phase sound speed used in the Wood blend (per node) -- exposed so
    # a future c_t -> f_g inversion can reuse the exact forward fluid state.
    c_L: np.ndarray = None


def sound_speed_profile(
    solution: "WellboreSolution",
    fluids: "Fluids",
    completion: "Completion",
    c_L=None,
    youngs_modulus=YOUNGS_MODULUS_STEEL,
    gas_specific_heat_ratio=GAS_SPECIFIC_HEAT_RATIO,
    Z=None,
    salinity_ppm=0.0,
    advection="flux",
):
    """Run the acoustic model over a solved wellbore: turn the per-node flow state into the
    depth-varying acoustic profile (c_m, c_t, v±) the optics layer needs.

    The gas-phase sound speed is computed per node from the local fluid
    temperature ``solution.T_f`` (ideal/real-gas form); everything else is read
    straight off the ``WellboreSolution`` (holdup, phase densities, superficial
    velocities, mixture density). This is the clean flow-model -> acoustic-model hand-off.

    Parameters
    ----------
    solution : WellboreSolution
        Output of ``wellbore.solve`` (provides md, T_f, f_g, rho_g, rho_L,
        rho_m, v_sg, v_sL per node).
    fluids : Fluids
        Provides ``gamma_g``, ``api``, ``gamma_w`` for the phase sound speeds.
    completion : Completion
        Provides the flow-conduit geometry for the Korteweg correction.
    c_L : array_like, optional
        Liquid-phase sound speed, ft/s. Default ``None`` computes it per node as
        the Wood blend of live-oil (Batzle-Wang, using ``solution.R_s``) and water
        (Batzle-Wang) weighted by the in-situ oil fraction ``solution.f_oil`` --
        this removes the dead-oil bias and is water-dominated where the well makes
        water. Pass a scalar/array (e.g. ``DEFAULT_OIL_SOUND_SPEED``) to override.
    youngs_modulus : float
        Pipe-wall Young's modulus, lbf/ft^2 (default steel).
    gas_specific_heat_ratio : float
        Isentropic exponent for ``sound_speed_ideal_gas``.
    Z : array_like, optional
        Gas compressibility factor. Default ``None`` computes a real-gas Z per
        node from ``pvt.z_factor_dak`` (removes the ideal-gas c_g bias Wood
        amplifies). Pass ``1.0`` for the ideal-gas comparison.
    salinity_ppm : float
        Brine salinity (NaCl, ppm by weight) for the water sound speed.
    advection : {"flux", "barycentric"}
        Velocity that advects the wave. ``"flux"`` (default) = the kinematic bulk
        volumetric flux j = v_sg + v_sL (DAS f-k canon); ``"barycentric"`` = the
        mass-weighted center-of-mass velocity (momentum-frame alternative).
        Either one is signed along MD from ``solution.well_type``: negative
        for production (flow toward the wellhead), positive for injection.

    Returns
    -------
    AcousticProfile
    """
    if Z is None:
        Z = pvt.z_factor_dak(solution.p, solution.T_f, fluids.gamma_g)
    c_g = sound_speed_ideal_gas(
        solution.T_f, fluids.gamma_g, k=gas_specific_heat_ratio, Z=Z
    )

    if c_L is None:
        # Liquid sound speed = Wood blend of the live-oil and water phase speeds,
        # weighted by the in-situ oil volume fraction of the liquid. The blend's
        # internal density f_oil*rho_o + (1-f_oil)*rho_w reproduces solution.rho_L.
        c_oil = sound_speed_oil_live(
            solution.p, solution.T_f, fluids.api, fluids.gamma_g, rs=solution.R_s
        )
        c_water = sound_speed_water(solution.p, solution.T_f, salinity_ppm=salinity_ppm)
        rho_water = fluids.gamma_w * RHO_WATER_STD
        c_L = wood_sound_speed(
            solution.f_oil, solution.rho_o, rho_water, c_oil, c_water
        )
    c_m = wood_sound_speed(solution.f_g, solution.rho_g, solution.rho_L, c_g, c_L)

    diameter, wall = tubing_wall(completion)
    c_t = korteweg_sound_speed(c_m, solution.rho_m, diameter, wall, youngs_modulus)

    if advection == "flux":
        j = volumetric_flux(solution.v_sg, solution.v_sL)
    elif advection == "barycentric":
        j = center_of_mass_velocity(
            solution.rho_g, solution.rho_L, solution.v_sg, solution.v_sL, solution.f_g
        )
    else:
        raise ValueError(
            f"advection must be 'flux' or 'barycentric', got {advection!r}"
        )
    # Sign the advection along MD (paper Eq. 10): production flows toward the
    # wellhead, so the down-going wave runs against the flow (c_t - |j|) and the
    # up-going wave with it (c_t + |j|). Injection is the reverse.
    well_type = getattr(solution, "well_type", "production")
    if well_type == "production":
        j = -np.asarray(j, dtype=float)
    elif well_type != "injection":
        raise ValueError(
            f"solution.well_type must be 'production' or 'injection', got {well_type!r}"
        )
    waves = advected_wave_speeds(j, c_t)
    mach = np.abs(j) / c_t

    return AcousticProfile(
        md=np.asarray(solution.md, dtype=float),
        c_g=np.broadcast_to(c_g, np.shape(solution.md)).astype(float),
        c_m=c_m,
        c_t=c_t,
        j=j,
        c_plus=waves["c_plus"],
        c_minus=waves["c_minus"],
        mach=mach,
        c_L=np.broadcast_to(np.asarray(c_L, dtype=float),
                            np.shape(solution.md)).astype(float),
    )
