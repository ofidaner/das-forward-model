# das-forward-model

Reproduction package for:

> O. Fidaner, "A Mechanistic Forward Model Mapping Wellbore Multiphase Flow to Distributed
> Temperature and Acoustic Sensing", submitted to SPE Journal.

The package implements the forward chain of the paper: mechanistic multiphase flow and heat
transfer in the wellbore and formation (Hasan and Kabir 2018), mixture sound speed with the
Korteweg tube-wave correction for the compliance of the pipe wall, and a phi-OTDR readout
(gauge-length filter, fading, noise) that produces a synthetic DAS phase image, plus the
slant-stack speed estimator.

## What is included
- `src/das/physics` : PVT, flow regime, pressure gradient, thermal (steady + transient injection),
  coupled wellbore solver, acoustics, optics/readout, noise models, wall compliance.
- `src/das/analysis`: one-at-a-time uncertainty propagation (a sampled variant is used for the
  void-fraction resolution curve), provenance records.
- `data/cases`      : input files of two of the three published worked examples
  used for verification (Hasan and Kabir FE 3.1; Sagar et al. 1991). The third,
  the transient water injector of Hasan and Kabir App. 7-D, is checked in
  `tests/test_thermal_transient.py`.
- `scripts/`, `figures/`: the synthetic studies of the paper and the scripts for the figures of the
  synthetic results (see below).
- `tests/`          : unit and validation tests.

The field case in the paper (an Eagle Ford acid-injection well) uses operator-owned data that
we cannot redistribute. The field figures (Figs. 2-7) and the field analyses are therefore not
part of this package. All model equations they use are in `src/das/physics`.

## Install
```
conda env create -f environment.yml && conda activate das-fm
pip install -e ".[dev]"      # editable install required: scripts read data/ and write results/ in this tree
pytest -q
```

## Run your own case
```python
import numpy as np
from das.io.wellcase import load_case
from das.physics import wellbore, acoustics, optics

case = load_case("data/cases/sagar1991.yaml")      # copy and edit a YAML to define your well
sol = wellbore.solve(case)                         # coupled pressure-temperature march
prof = acoustics.sound_speed_profile(sol, case.fluids, case.completion)   # c_m, c_t, j, c_+, c_-

n_depth = 600
grid = np.linspace(sol.md.min(), sol.md.max(), n_depth)
src = optics.flow_noise_source(grid, f_max=30.0, n_freqs=40, slope_db_per_decade=-4.0, seed=1)
img = optics.simulate_das_image(sol.md, prof.c_plus, prof.c_minus, source=src,
                                n_depth=n_depth, n_times=512, t_max=1.0, seed=1)
dz, dt = img.md[1] - img.md[0], img.time[1] - img.time[0]
T = img.time[-1] - img.time[0] + dt                # length of the DAS data window, s
win = img.md > img.md.max() - 1000.0               # deepest 1,000 ft: single-phase liquid
est = optics.estimate_ridge_speeds(img.phase[win], dz, dt, c_max=2.5 * float(prof.c_t.max()),
                                   f_min=2.5 / T, f_max=31.0, pad_k=8, pad_f=16)   # stack of Eq. 15
print(est["c_hat_down"], est["c_hat_up"])          # one ridge-speed estimate per arm for this depth window
# prints about 3837 -3837 (the model c_t in this window is 3,820 to 3,839 ft/s; j is about 1 ft/s)
```
- The stack settings above (first bin 3/T, upper edge at the source band edge, 8 x 16 zero-padding) are
  the ones tested in the paper. Pass `c_max` explicitly (about 2-3x the largest expected tube-wave speed)
  and check spatial aliasing: the depth sampling must resolve the shortest wavelength, c_min / f_max.
- The estimator returns one speed per arm for the rows it is given. For a depth profile, apply it to
  depth windows (slices of `img.phase` rows); the window length sets the resolution (paper Eq. 14, Fig. 10).

Wall compliance: `das.physics.tube_wall` computes the quasi-static wall term for layered (casing,
cement, rock) and tubing-in-casing configurations; `scripts/p01/wall_compliance_study.py` reproduces
the bracket discussed in the paper.

## Notation
Code names follow the paper's Nomenclature where practical. Main correspondences:

| Paper | Code | Meaning |
|---|---|---|
| f_g, rho_m, v_sg, v_sL | `f_g`, `rho_m`, `v_sg`, `v_sL` | gas fraction, mixture density, superficial velocities |
| c_g, c_L, c_m, c_t | `c_g`, `c_L`, `c_m`, `c_t` | gas, liquid, mixture and tube-wave speeds |
| j | `j` | bulk volumetric flux (advection) |
| c_+, c_- | `c_plus`, `c_minus` | advected tube-wave (f-k ridge) speeds |
| S(c), c_hat | `optics.slant_stack`, `optics.estimate_ridge_speeds` (`c_hat_down`, `c_hat_up`) | slant stack and its estimate (Eq. 15) |
| L_G | `L_G_ft` | gauge length |
| C_A | `C_A` (`das.physics.tube_wall`) | area compliance of the wall |
| T_f, T_ei, T_es, g_G | `T_f`, `T_ei`, `T_es`, `g_G` | fluid, formation, surface formation temperature; geothermal gradient |
| L_R, U_to, k_e, kappa, c_p | `L_R`, `U_to`, `k_e`, `diffusivity`, `cp` | thermal relaxation length and properties. Code `L_R` is in 1/ft, the reciprocal of the paper's length |
| psi, phi | `thermal.psi`, `phi` | thermal source terms (Eq. 6) |
| dphi | `DASImage.phase` | gauge differential optical phase (the depth-time image) |

## Reproduce
`bash reproduce_all.sh` runs everything below in order (the speed x gauge-length study first: the
uncertainty study reads its table). `--quick` (a few minutes) is a smoke test: it skips the noise
robustness study and runs the speed study with 4 realizations instead of 50, so the speed-dependent
numbers differ from the paper. The full studies take from about 10 CPU-minutes to about 2 CPU-hours
each and use all but one core.

| Paper item | Command | Output |
|---|---|---|
| Fig. 8 sound-speed profile + uncertainty band (Table S-8) | `python scripts/run_uncertainty_mc.py` then `python figures/render_p1_figures.py fig08_sound_speed_profile` | `results/uncertainty_mc/`, `figures/` |
| Figs. 9, 10 (simulated DAS image, window resolution); Figs. S-2, S-3 (verification) | `python figures/render_p1_figures.py fig09_das_image fig10_window_resolution figS2_validation_fe31 figS3_validation_sagar` | `figures/` |
| Noise, correlated interference and fading (Table S-10, Fig. S-5) | `python scripts/p01/noise_robustness.py`, `python scripts/p01/summarize_noise_robustness.py`, then `python figures/render_p1_figures.py figS5_noise_robustness` | `results/`, `figures/` |
| Stack lower edge (3/T vs all bins) | `python scripts/p01/noise_robustness.py --f-min 0 --tag _fmin0` then `python scripts/p01/compare_fmin.py` | `results/p01_fmin_comparison.md` |
| Speed x gauge-length study (Fig. 11) | `python scripts/p01/speed_range.py` then `python figures/render_p1_figures.py fig11_speed_gauge` | `results/`, `figures/` |
| Grid refinement (Supplement S-5, Table S-3) | `python scripts/p01/grid_refinement.py` | `results/p01_grid_refinement.md` |
| Wall-compliance bracket (Supplement S-8, Tables S-6, S-7) | `python scripts/p01/wall_compliance_study.py` | `results/p01_wall_compliance.md` |
| Gas-property uncertainty bands (optional; `pip install coolprop`) | `python scripts/p01/gas_sound_speed_check.py` | `results/p01_gas_sound_speed_check.md` |

Every result and figure carries a provenance sidecar (code commit, seed, parameters).

## License
MIT License (see `LICENSE`).

## Citation
See `CITATION.cff`. Archived release: https://doi.org/10.5281/zenodo.25176551 (Zenodo).
