#!/usr/bin/env bash
# Reproduce the synthetic results and figures of the paper. --quick skips the long noise studies.
set -euo pipefail
cd "$(dirname "$0")"
QUICK=${1:-}
pytest -q
# the uncertainty study reads the speed-range table (speed-dependent estimator term), so run it first
if [[ "$QUICK" != "--quick" ]]; then
  python scripts/p01/speed_range.py                # ~2 CPU-hours
else
  python scripts/p01/speed_range.py --n 4          # smoke test: 4 realizations per point
fi
python scripts/run_uncertainty_mc.py
if [[ "$QUICK" != "--quick" ]]; then
  python scripts/p01/noise_robustness.py
  python scripts/p01/summarize_noise_robustness.py
  python scripts/p01/noise_robustness.py --f-min 0 --tag _fmin0
  python scripts/p01/compare_fmin.py
fi
python scripts/p01/grid_refinement.py
python scripts/p01/wall_compliance_study.py
if [[ "$QUICK" != "--quick" ]]; then
  python figures/render_p1_figures.py
else
  python figures/render_p1_figures.py fig08_sound_speed_profile fig09_das_image     fig10_window_resolution fig11_speed_gauge figS2_validation_fe31 figS3_validation_sagar
fi
echo "done"
