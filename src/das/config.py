from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"

DATA_RAW = DATA_DIR / "raw"
DATA_WORKING = DATA_DIR / "working"
DATA_REFERENCES = DATA_DIR / "references"
CASES_DIR = DATA_DIR / "cases"
STUDIES_DIR = DATA_DIR / "studies"            # analysis input configs (YAML)
RESULTS_DIR = REPO_ROOT / "results"           # tracked figure-feeding artifacts (CSV)
FIGURES_DIR = REPO_ROOT / "docs" / "figures"  # tracked rendered figures + manifest
OUTPUTS_DIR = REPO_ROOT / "outputs"           # gitignored raw/large intermediates


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Required path missing: {path}. "
            f"Check the repository checkout."
        )
    return path
