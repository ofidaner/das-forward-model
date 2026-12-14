"""Quasi-static wall compliance for the low-frequency tube wave in layered wellbores.

The paper's Eq. 9 (``acoustics.korteweg_sound_speed``) treats the conduit as a free, thin steel pipe.
Downhole the pipe is surrounded by cement and rock (casing) or by an annulus (tubing). This module
computes the wall's AREA COMPLIANCE for those configurations in the long-wavelength, quasi-static
limit, so the free-pipe value can be bracketed from first principles.

Tube-wave speed of a single fluid column (low-frequency limit, homogeneous fluid):

    1 / (rho c_t^2) = 1 / (rho c_m^2) + C_A,        C_A = (1/A) dA/dp            (1)

With the free thin pipe, C_A = d / (E h) and Eq. (1) is the paper's Eq. 9 exactly. Open hole in an
elastic formation gives C_A = 1/mu (White 1983). A rigid wall gives C_A = 0 and c_t = c_m.

Layered wall (``layered_area_compliance``): concentric, axisymmetric, linear elastic, perfectly bonded
layers around a fluid of radius r0. In each layer u(r) = A r + B / r. The innermost face carries the
fluid pressure, interfaces carry continuity of u and sigma_rr, and the outermost layer is either
unbounded (B-term only, displacement decays) or has a traction-free outer face. Plane strain
(eps_z = 0, axially constrained, appropriate for cemented pipe) or plane stress (sigma_z = 0, axially
free pipe; reproduces the textbook thin-wall Korteweg form).

General property (tested): adding a bonded elastic layer outside, or stiffening any outer layer, can
only DECREASE C_A. The surround supports the pipe in parallel with its own hoop stiffness. Hence, for a
bonded, passive, elastic surround, the single-column tube-wave speed satisfies

    c_t(free pipe) <= c_t(layered) <= c_m.                                           (2)

Limits of this module (stated, not modelled): frequency dependence (Stoneley dispersion, inertia of
the surround), partial bonding / microannulus (tends to the free-pipe limit locally), anisotropy,
permeable formations (Biot), non-axisymmetric geometry (eccentric tubing).

Tubing inside casing (``coupled_tube_wave_speeds``): two fluid columns (tubing, annulus) coupled
through the tubing wall, the annulus bounded by the layered casing wall. Long-wavelength, inviscid,
linear. Two modes; see the function docstring.

Units: any coherent set. ``E``, ``mu``, pressures and bulk moduli in the same unit; compliances are
returned in 1/(that unit). Use ``tube_wave_speed(..., g_c=G_C)`` for US field units (rho in lbm/ft3,
compliance in 1/(lbf/ft2)), exactly as ``acoustics.korteweg_sound_speed`` does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from das.physics.constants import G_C


@dataclass(frozen=True)
class Layer:
    """One concentric elastic layer: outer radius (np.inf for the unbounded formation), E, nu."""
    r_outer: float
    E: float
    nu: float


def _coeffs(E, nu, plane):
    """(a, b) with sigma_rr = a*A - b*B/r^2 for u = A r + B/r."""
    if plane == "strain":
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        mu = E / (2 * (1 + nu))
        return 2 * (lam + mu), 2 * mu
    if plane == "stress":
        return E / (1 - nu), E / (1 + nu)
    raise ValueError("plane must be 'strain' or 'stress'")


def layered_area_compliance(r0, layers, plane="strain"):
    """Area compliance C_A = (1/A) dA/dp = 2 u(r0) / (r0 p) of a layered, bonded wall.

    Parameters
    ----------
    r0 : float
        Inner radius of the innermost layer (= fluid radius).
    layers : sequence of Layer
        Ordered inside -> out. Only the last layer may have ``r_outer = np.inf``; if the last layer is
        finite its outer face is traction-free.
    plane : {"strain", "stress"}
        Axial condition. "stress" with one thin layer reproduces Korteweg d/(E h); "strain" adds the
        (1 - nu^2) factor of an axially constrained pipe.
    """
    n = len(layers)
    unbounded = np.isinf(layers[-1].r_outer)
    if any(np.isinf(L.r_outer) for L in layers[:-1]):
        raise ValueError("only the outermost layer may be unbounded")
    # unknowns: A_i, B_i per layer (A_n dropped if unbounded)
    idx = {}
    k = 0
    for i in range(n):
        if not (unbounded and i == n - 1):
            idx[("A", i)] = k; k += 1
        idx[("B", i)] = k; k += 1
    M = np.zeros((k, k)); rhs = np.zeros(k)
    row = 0

    def put(i, r, kind, scale):
        a, b = _coeffs(layers[i].E, layers[i].nu, plane)
        if kind == "u":
            if ("A", i) in idx:
                M[row, idx[("A", i)]] += scale * r
            M[row, idx[("B", i)]] += scale / r
        else:  # sigma_rr
            if ("A", i) in idx:
                M[row, idx[("A", i)]] += scale * a
            M[row, idx[("B", i)]] += -scale * b / r**2

    p = 1.0
    put(0, r0, "s", 1.0); rhs[row] = -p; row += 1          # sigma_rr(r0) = -p
    for i in range(n - 1):
        r = layers[i].r_outer
        put(i, r, "u", 1.0); put(i + 1, r, "u", -1.0); row += 1
        put(i, r, "s", 1.0); put(i + 1, r, "s", -1.0); row += 1
    if not unbounded:
        put(n - 1, layers[-1].r_outer, "s", 1.0); row += 1   # traction-free outer face
    assert row == k
    x = np.linalg.solve(M, rhs)
    A0 = x[idx[("A", 0)]] if ("A", 0) in idx else 0.0
    u0 = A0 * r0 + x[idx[("B", 0)]] / r0
    return 2.0 * u0 / (r0 * p)


def free_tube_area_compliances(r_in, r_out, E, nu, plane="stress"):
    """Exact (Lame) area compliances of a free thick-walled tube loaded by p1 inside, p2 outside.

    Returns (c11, c12, c22) in area per unit pressure such that
        dA_inner = c11 p1 - c12 p2,      dA_outer = c12 p1 - c22 p2,
    with A_inner = pi r_in^2, A_outer = pi r_out^2 (Supplementary Materials, Eq. S-6: c11 = w_ii, c12 = w_io,
    c22 = w_oo, p1 = p_t, p2 = p_a). Reciprocity (Betti) makes the cross terms equal
    (checked numerically). Thin-wall limit: c11 = c12 = c22 = A_inner d / (E h) (plane stress).
    """
    a_, b_ = _coeffs(E, nu, plane)

    def u_faces(p1, p2):
        # sigma_rr(r) = a_ A - b_ B / r^2 ; sigma_rr(r_in) = -p1, sigma_rr(r_out) = -p2
        M = np.array([[a_, -b_ / r_in**2], [a_, -b_ / r_out**2]])
        A, B = np.linalg.solve(M, [-p1, -p2])
        return A * r_in + B / r_in, A * r_out + B / r_out

    ui1, uo1 = u_faces(1.0, 0.0)
    ui2, uo2 = u_faces(0.0, 1.0)
    c11 = 2 * np.pi * r_in * ui1
    c21 = 2 * np.pi * r_out * uo1
    c12 = -2 * np.pi * r_in * ui2
    c22 = -2 * np.pi * r_out * uo2
    if not np.isclose(c12, c21, rtol=1e-9):
        raise AssertionError("Lame cross compliances not reciprocal")
    return float(c11), float(0.5 * (c12 + c21)), float(c22)


def tube_wave_speed(c_m, rho_m, C_A, g_c=G_C):
    """Single-column tube-wave speed from Eq. (1): c_m / sqrt(1 + rho_m c_m^2 C_A / g_c)."""
    c_m = np.asarray(c_m, dtype=float)
    rho_m = np.asarray(rho_m, dtype=float)
    return c_m / np.sqrt(1.0 + rho_m * c_m**2 * np.asarray(C_A, dtype=float) / g_c)


@dataclass(frozen=True)
class CoupledModes:
    speeds: np.ndarray        # [fast, slow], same units as input sound speeds
    shapes: np.ndarray        # columns = pressure eigenvectors (p_tubing, p_annulus), normalised
    tubing_share: np.ndarray  # fraction of each mode's pressure energy carried by the tubing column


def coupled_tube_wave_speeds(r_t_in, C_tubing, K1, rho1, r_c_in, C_outer, K2, rho2,
                             r_t_out=None, g_c=1.0):
    """Two coupled long-wavelength tube waves: fluid 1 in the tubing, fluid 2 in the annulus.

    Per unit length, column i has area A_i, pressure p_i, velocity v_i. Tubing area responds to the
    pressure DIFFERENCE across the free tubing wall, dA1 = C_tubing A1 (p1 - p2); the annulus area is
    bounded inside by the tubing outer surface (which moves with the tubing) and outside by the
    layered casing wall, dA2 = -dA1_outer + C_outer A_c p2. Linear mass + momentum per column gives
    the generalized symmetric eigenproblem  S p = lambda D p,  lambda = 1/s^2,

        S = [[A1/K1 + C_t A1,        -C_t A1        ],
             [  -C_t A1,      A2/K2 + C_t A1 + C_o A_c]],    D = g_c diag(A1/rho1, A2/rho2).

    ``C_tubing`` may be a scalar thin-wall compliance C_t (then c11 = c12 = c22 = C_t A1, the
    inner-area change used for all three wall terms: correct only to leading order in h/r) or the
    exact Lame triple (c11, c12, c22) in area per pressure from ``free_tube_area_compliances``:

        S = [[A1/K1 + c11,          -c12          ],
             [   -c12,       A2/K2 + c22 + C_o A_c]].

    Symbol map to the Supplementary Materials, S-8 (Eqs. S-5 to S-8): fluid 1 = tubing (subscript t),
    fluid 2 = annulus (subscript a); A1 = A_t, A2 = A_a, A_c = casing bore area, K1 = rho_m c_m^2,
    K2 = K_a, rho1 = rho_m, rho2 = rho_a, p = (p_t, p_a); c11 = w_ii, c12 = w_io, c22 = w_oo;
    C_outer = C_A (the layered casing compliance of Eq. S-5); the eigenvalue lambda = 1/c_t^2 (Eq. S-8).

    Limits (tested): annulus at zero stiffness (K2 -> 0) gives the FAST mode -> free-pipe Korteweg in
    the tubing (the soft annulus mode is the slow one); rigid tubing wall (C_t -> 0) decouples the
    columns.

    Parameters: radii in length units; compliances in 1/pressure; K in pressure; rho in mass/volume;
    ``g_c`` as in ``tube_wave_speed`` (1.0 for coherent SI).
    """
    r_t_out = r_t_in if r_t_out is None else r_t_out
    A1 = np.pi * r_t_in**2
    A2 = np.pi * (r_c_in**2 - r_t_out**2)
    Ac = np.pi * r_c_in**2
    if np.ndim(C_tubing) == 0:
        c11 = c12 = c22 = C_tubing * A1
    else:
        c11, c12, c22 = C_tubing
    S = np.array([[A1 / K1 + c11, -c12],
                  [-c12, A2 / K2 + c22 + C_outer * Ac]])
    D = np.diag([A1 / rho1, A2 / rho2]) * g_c
    # symmetric-definite: D^-1/2 S D^-1/2
    Dm = np.diag(1.0 / np.sqrt(np.diag(D)))
    w, V = np.linalg.eigh(Dm @ S @ Dm)          # ascending lambda = 1/s^2 -> fast first
    P = Dm @ V
    speeds = 1.0 / np.sqrt(w)
    E = (P**2) * np.array([[A1 / K1], [A2 / K2]])
    share = E[0] / E.sum(axis=0)
    return CoupledModes(speeds=speeds, shapes=P / np.abs(P).max(axis=0), tubing_share=share)


def wall_model_bracket(c_m, rho_m, *, d_ti, d_to, d_ci, d_co, d_wb, E_steel, nu_steel,
                       E_cement, nu_cement, mu_rock, nu_rock, annulus, g_c=G_C,
                       tubing_planes=("stress", "strain")):
    """Fractional deviation (lo, hi) of the tubing-dominated tube-wave speed from paper Eq. 9.

    Production up tubing inside cemented casing. For one operating point (tubing mixture c_m, rho_m)
    the coupled two-column model is evaluated over every combination of cement Young's modulus
    (``E_cement``), formation shear modulus (``mu_rock``) and annulus fluid (``annulus`` = sequence of
    (K, rho) pairs), plus the debonded casing (free casing). The tubing wall uses the exact Lame
    terms (``free_tube_area_compliances``) for each axial condition in ``tubing_planes`` (axially
    free "stress" and constrained "strain": the tubing's axial support is not known, so both bound
    it); pass ``tubing_planes=()`` for the thin-wall C_t in all three terms. Eq. 9 is the free thin
    tubing, C = d/(E h). Returns (min, max) of (c_tubing_mode - c_Eq9) / c_Eq9.

    Geometry in length units consistent with the moduli (field: ft and lbf/ft^2, with ``g_c``).
    Quasi-static model: validated to ~1% for the tubing mode against Ziatdinov et al. (2005); see
    docs/derivations/tube_wave_wall_compliance.md.
    """
    rt, rto, rci, rco, rwb = (x / 2.0 for x in (d_ti, d_to, d_ci, d_co, d_wb))
    Ct = d_ti / (E_steel * (rto - rt))                      # Eq. 9 free thin tubing
    K1 = rho_m * c_m**2 / g_c
    eq9 = tube_wave_speed(c_m, rho_m, Ct, g_c)
    walls = [layered_area_compliance(rci, [Layer(rco, E_steel, nu_steel)])]   # debonded
    for Ec in E_cement:
        for mu in mu_rock:
            walls.append(layered_area_compliance(
                rci, [Layer(rco, E_steel, nu_steel), Layer(rwb, Ec, nu_cement),
                      Layer(np.inf, 2 * mu * (1 + nu_rock), nu_rock)]))
    tubing = [free_tube_area_compliances(rt, rto, E_steel, nu_steel, pl) for pl in tubing_planes] or [Ct]
    dev = []
    for Ctub in tubing:
        for Co in walls:
            for K2, rho2 in annulus:
                m = coupled_tube_wave_speeds(rt, Ctub, K1, rho_m, rci, Co, K2, rho2, r_t_out=rto,
                                             g_c=g_c)
                i = int(np.argmax(m.tubing_share))
                dev.append((m.speeds[i] - eq9) / eq9)
    return float(min(dev)), float(max(dev))
