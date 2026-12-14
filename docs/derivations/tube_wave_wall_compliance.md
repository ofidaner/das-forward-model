# Tube-wave wall compliance in layered wellbores (quasi-static derivation)

Code: `src/das/physics/tube_wall.py`; tests: `tests/test_tube_wall.py`; numbers:
`scripts/p01/wall_compliance_study.py` ->
`results/p01_wall_compliance.md`.

## 1. Purpose
The paper's Eq. 9 (Korteweg) treats the conduit as a free, thin steel pipe. In a well, the conduit is
surrounded by cement and rock (fluid in casing) or by an annulus, casing, cement and rock (fluid in
tubing). This note derives the wall term for both configurations in the quasi-static limit, checks it
against published results, and states which conclusions are general and which a full dynamic model may
refine.

## 2. Single fluid column (fluid in cemented casing)
Long wavelength (lambda >> radius), inviscid, linear. Per unit length, mass and momentum give

    1/(rho c_t^2) = 1/K_f + C_A,        C_A = (1/A) dA/dp  (area compliance of the wall)     (1)

with K_f = rho c_m^2. Field units carry g_c exactly as in Eq. 9.

### 2.1 Layered, bonded wall
Concentric linear-elastic layers i = 1..n around the fluid (radius r0); the outermost layer is the
unbounded formation (or a finite layer with a free outer face). Axisymmetric radial displacement in each
layer: u = A_i r + B_i / r. Radial stress:
- plane strain (eps_z = 0): sigma_rr = 2(lambda+mu) A - 2 mu B / r^2
- plane stress (sigma_z = 0): sigma_rr = E/(1-nu) A - E/(1+nu) B / r^2
Conditions: sigma_rr(r0) = -p; continuity of u and sigma_rr at each bonded interface; A_n = 0 in the
unbounded formation (decaying field). Then C_A = 2 u(r0) / (r0 p), from a small linear system.

### 2.2 Limits (all tested)
| Case | C_A | Speed |
|---|---|---|
| Free thin pipe, plane stress | d/(E h) (error O(h/d)) | paper Eq. 9 exactly |
| Free thick pipe, plane stress | (2/E)[(b^2+a^2)/(b^2-a^2) + nu] (Lame) | exact |
| Free thin pipe, plane strain | (1-nu^2) d/(E h) | constrained-pipe factor |
| Open hole in rock, shear modulus mu | 1/mu | White (1983) |
| Bonded thin casing in rock | ~ 1/(E h/(d(1-nu^2)) + mu) | stiffnesses add (White 1965) |
| Rigid wall | 0 | c_t = c_m |

### 2.3 General result
For a bonded, passive, linear-elastic surround, the surround supports the pipe in parallel with the
pipe's own hoop stiffness. Adding a layer, or stiffening any outer layer, can only lower C_A (tested
numerically; physically, the outer layers add a non-negative radial support stiffness at the casing
face). Therefore

    c_t(free pipe) <= c_t(bonded layered wall) <= c_m.                                        (2)

Adding compliances in series instead would make an open hole SOFTER when a casing is added, which is
unphysical. Debonding (microannulus) removes the support and returns the free-pipe limit. Eq. 9 is the
thin-wall form; the exact free thick-wall value is about 1% lower for 5.5-in. 20-lbm/ft casing (1,392
vs 1,403 m/s with water).

### 2.4 Numbers (5.5-in. 20-lbm/ft casing, 8.5-in. hole, water)
Over a sensitivity envelope of cement Young's modulus 1-15 GPa and formation shear modulus 1-15 GPa:
bonded casing gives +0.0 to +2.0% vs Eq. 9; rigid-wall limit +7.0%.

## 3. Tubing inside casing (two coupled columns)
Fluid 1 in the tubing (area A1), fluid 2 in the annulus (A2). The free tubing wall responds to the
pressure difference, dA1 = C_t A1 (p1 - p2); the annulus is bounded by the tubing (moving with it) and
the layered casing wall, dA2 = -C_t A1 (p1 - p2) + C_o A_c p2. Mass + momentum per column give the
symmetric generalized eigenproblem S p = (1/s^2) D p with

    S = [[A1/K1 + C_t A1, -C_t A1], [-C_t A1, A2/K2 + C_t A1 + C_o A_c]],   D = g_c diag(A1/rho1, A2/rho2).

This uses the thin-wall inner-area change for all three wall terms, which is correct only to leading
order in h/r. The exact free thick-walled tube (Lame) gives dA_inner = c11 p1 - c12 p2 and
dA_outer = c12 p1 - c22 p2 with reciprocal cross terms, so S = [[A1/K1 + c11, -c12], [-c12, A2/K2 + c22 +
C_o A_c]] stays symmetric (`tube_wall.free_tube_area_compliances`). The tubing's axial support is not
known, so the bracket spans plane stress (axially free) and plane strain (constrained).

Two modes. Limits (tested): annulus of vanishing stiffness -> the FAST (tubing-dominated) mode equals
free-tubing Eq. 9, the soft annulus mode being the slow one; rigid tubing wall -> two independent
columns.

Numbers (Sagar et al. 1991 and Hasan-Kabir FE 3.1 geometries, Sagar mixture at MD 2,678 / 3,481 /
4,953 ft):
Exact Lame tubing terms, plane stress and plane strain (`results/p01_wall_compliance.md`):
- Gas annulus: tubing mode within -0.7% to +0.8% of Eq. 9 (the thick-wall correction).
- Liquid annulus, gassy or transition zone: tubing mode within -0.8% to +0.1% of Eq. 9.
- Liquid annulus, liquid zone: the tubing and annulus speeds are close and the modes hybridize (tubing
  energy share 0.54-0.70). Tubing-mode deviation -3.0% to +2.0% (standard 2-7/8-in. tubing), -3.9% to
  +3.2% (FE 3.1), -5.5% to -2.8% (published Sagar tubing wall, h = 0.0625 in.). The second mode is also
  present.
- Partly gas-cut annulus (section D of the results file): sweeping the annulus
  gas fraction from 0 to 1 (Wood mixing) at the deepest Sagar state moves the tubing mode from -4.7%
  (water) through -7.5% to +8.3% across a jump near 0.13% annulus gas, where the annulus column speed
  crosses the tubing column speed and the two modes exchange character, then back to -0.5% (gas). The
  pure-fluid endpoints are therefore NOT a bound for a liquid or gas-cut annulus.
In this configuration the sign is not definite. The synthetic production cases of the paper assume a
gas-filled (pumped-off) annulus, for which Eq. 9 holds within about 1%;
a liquid or gas-cut annulus is a stated coupling caveat.

## 4. What a cable cemented behind the casing senses
The casing responds only to the annulus pressure (the tubing does not touch it). For the
tubing-dominated mode, the annulus carries 0.01-0.02% of the tubing pressure with a gas-filled annulus
and 0.5-1.7% with a water-filled annulus in the gassy and transition zones; where both columns hold
liquid the modes mix and 19-42% reaches the annulus (`results/p01_wall_compliance.md`, section C). In this
concentric quasi-static model a cable behind the casing of a tubing completion is therefore loaded by
the annulus pressure and senses the tubing wave only weakly; a cable clamped on the tubing, or a well
flowing through the casing, senses the flowing fluid. Tubing-casing contact in deviated wells, clamps,
packers and the axial strain path are outside the model.

## 5. Conclusions that hold for any bonded elastic surround
1. For a single bonded column, the tube-wave speed lies between the free-pipe value (Eq. 9, within ~1%)
   and c_m; bonded cement and rock make it faster, not slower.
2. For a single column, the largest possible wall-model error is the Korteweg correction itself,
   (c_m - c_t)/c_t. With tubing in a liquid-filled annulus, mode coupling can put the speed a few
   percent below Eq. 9, so there the bracket is two-sided.
3. Within the quasi-static model and the modulus envelope, the wall effect is a few percent for the
   pure-fluid cases: +0 to +2% for bonded casing, within about 1% with a gas annulus, about -4 to +3%
   (about -5.5% for a thin wall) with a liquid annulus in the liquid zone. A partly gas-cut annulus can
   reach about +/-8% near mode crossing (section 3), so the pure-fluid values bound only those cases.
4. Not covered (named, no sign claimed): frequency dependence (Stoneley dispersion, formation inertia),
   partial bonding and microannulus geometry, anisotropy, permeable formations (Biot), eccentric tubing,
   open perforations and fractures connected to the bore.

## 6. Literature cross-check
- Direction: bonded casing is faster than free pipe and slower than the fluid. White's cased-hole
  formula, as given by Daley et al. (2002, Eq. 3): 1/C^2 = rho [1/K + 1/(mu + E h/(2b))]. The layered
  solution matches it within 0.3-0.6% for 5.5-in. casing in rock (mu 5-30 GPa); the gap is the thin-wall
  approximation (test `test_white_1965_cased_hole_closed_form`). The same structure appears in Parmakian
  (1963) as given by Hachem and Schleiss (2011, Eq. 3.8): liner stiffness in parallel with the support,
  support layers (concrete, rock) in series (Jaeger load sharing, Eqs. 3.6-3.7).
- Magnitude: casing directly in rock, +1.6% (mu 5 GPa) to +4.5% (30 GPa) vs free pipe; a softer cement
  annulus reduces this, consistent with Section 2.4.
- Field: Korneev, Parra and Bakulin (2005) report 1,460 m/s in cemented intervals vs 1,365 m/s for the
  fastest wave in a non-cemented interval (fluid 1,550 m/s).
- Bond quality: Norris (1990, abstract) states that the speed increases in the presence of casing as long as the
  casing shear modulus exceeds that of the formation.
- Tubing in casing: Ziatdinov et al. (2005) give two modes (full elastic, 100 Hz). The quasi-static model
  with the exact Lame tubing triple (axially free and constrained) reproduces their oil/gas case within 0.8% (1,226-1,235 / 330 vs
  1,226 / 329 m/s) and their oil/oil fast mode within about 1% (1,457 vs 1,440 m/s, +1.2%); the
  annulus-dominated slow mode is 3 to 4% high (1,316-1,321 vs 1,275 m/s) (test
  `test_ziatdinov_2005_tubing_casing_modes`). The hybridization effects of Section 3 are therefore near
  the model's own accuracy for that regime. Bakulin et al. (2008): two tube waves exist while the annulus
  is fluid.
- Validity: the quasi-static approach assumes the tube-wave speed is well below the plate-wave speed
  (Sidorov et al. 2009) and layers thicker than about two borehole radii for a 1D treatment (Alexandrov
  2008).

References:
- Alexandrov, D.V. 2008. Tube-wave reflections in cased borehole. Course paper, St. Petersburg State
  University (JASS 2008, TU Munich).
- Bakulin, A., Sidorov, A., Kashtan, B., and Jaaskelainen, M. 2008. Real-time completion monitoring with
  acoustic waves. Geophysics 73(1): E15-E33. doi:10.1190/1.2818117.
- Daley, T.M., Gritto, R., Majer, E.L., and West, P. 2002. Tube-wave suppression in single-well seismic
  acquisition. Lawrence Berkeley National Laboratory report (OSTI 826084).
- Hachem, F.E. and Schleiss, A.J. 2011. A review of wave celerity in frictionless and axisymmetrical
  steel-lined pressure tunnels. J. Fluids Struct. 27: 311-328. doi:10.1016/j.jfluidstructs.2010.11.009.
- Korneev, V., Parra, J., and Bakulin, A. 2005. Tube-wave effects in cross-well seismic data at Stratton Field. Lawrence
  Berkeley National Laboratory, escholarship.org/uc/item/3fn0287z.
- Norris, A.N. 1990. The speed of a tube wave. J. Acoust. Soc. Am. 87(1): 414-417.
  doi:10.1121/1.399262.
- Sidorov, A., Bakulin, A., Kashtan, B., Ziatdinov, S., and Alexandrov, D. 2009. Low-frequency symmetric
  waves in fluid-filled boreholes and pipes with radial layering. Geophys. Prospect. 57: 863-882.
  doi:10.1111/j.1365-2478.2008.00757.x.
- White, J.E. 1965. Seismic Waves: Radiation, Transmission, and Attenuation. McGraw-Hill.
- White, J.E. 1983. Underground Sound: Application of Seismic Waves. Elsevier.
- Ziatdinov, S., Bakulin, A., Kashtan, B., Golovnina, S., and Korneev, V. 2005. Tube waves in producing wells
  with tubing and casing. SEG Technical Program Expanded Abstracts 2005.
