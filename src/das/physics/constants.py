"""Single source of truth for the physical constants and unit conversions shared
across the Hasan-Kabir forward-model physics modules.

Before this module each leaf (pvt, regime, gradient, thermal, wellbore) carried
its own copies -- sometimes under different names (``G_FT_S2`` vs
``GRAVITY_FT_S2``) or as inline magic numbers (``6.72e-4``, ``0.0764``). Defining
them once here removes the divergence risk: a correction lands in one place.

All values are US field units, matching the Hasan-Kabir 2nd-edition worked
examples. Module-specific constants
(e.g. ``pvt.R_GAS_FIELD``, ``thermal.STEFAN_BOLTZMANN``, ``gradient.RE_LAMINAR``)
stay in their home module -- only genuinely cross-module quantities live here.
"""

from __future__ import annotations

# Gravity. The acceleration g and the gravitational conversion constant g_c are
# numerically equal in this unit system but conceptually distinct: g is the
# buoyant/static acceleration in rise-velocity and head terms; g_c converts
# lbm-acceleration to lbf in the friction/kinetic terms. (g/g_c = 1 lbf/lbm.)
GRAVITY_FT_S2 = 32.2   # gravitational acceleration g, ft/s^2
G_C = 32.2             # gravitational conversion constant g_c, lbm-ft/(lbf-s^2)

# Mechanical equivalent of heat, ft-lbf/Btu.
J_MECH = 778.16

# Unit conversions.
CP_TO_LBM_FT_S = 6.72e-4        # 1 cp -> lbm/(ft s)
DEGF_TO_DEGR = 459.67           # additive degF -> degR
DYNE_CM_TO_LBM_S2 = 0.00220462  # 1 dyne/cm -> lbm/s^2
BBL_TO_FT3 = 5.615              # 1 STB (bbl) -> ft^3
PSF_PER_PSI = 144.0             # in^2 per ft^2 (psf <-> psi on an area basis)

# Standard / reference conditions.
ATM_PSI = 14.696        # one atmosphere, psia
RHO_WATER_STD = 62.4    # water density at standard conditions, lbm/ft^3
RHO_AIR_STD = 0.0764    # air density at standard conditions, lbm/ft^3
