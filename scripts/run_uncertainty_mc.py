"""Driver 1 (compute): run the uncertainty study, write the tidy CSV artifacts.

Reads data/studies/uncertainty_mc.yaml, propagates the two uncertainty groups
through the acoustic chain, and writes the tracked CSV artifacts under
results/uncertainty_mc/ (one per analysis) plus a provenance sidecar each.
Recompute only when the config or code changes; figures are rendered separately
from the CSVs by figures/render_p1_figures.py.

    python scripts/run_uncertainty_mc.py
"""

from __future__ import annotations

from das import config
from das.analysis import provenance
from das.analysis import uncertainty as un

# artifact name -> compute function (all take the StudyConfig)
ARTIFACTS = {
    "resolution_curve": un.resolution_curve,
    "sensitivity": un.sensitivity_decomposition,
    "depth_profile": un.depth_profile,
}


def run():
    cfg = un.StudyConfig.from_yaml()
    op = un.operating_point(cfg.base_case)
    base = config.RESULTS_DIR / "uncertainty_mc"
    base.mkdir(parents=True, exist_ok=True)

    for name, fn in ARTIFACTS.items():
        df = fn(cfg)
        path = base / f"{name}.csv"
        df.to_csv(path, index=False)
        rec = provenance.capture(
            config_path=cfg.path, seed=cfg.seed,
            source="scripts/run_uncertainty_mc.py",
            extra={
                "study": "uncertainty_mc", "artifact": name,
                "base_case": cfg.base_case, "fg_base": op.f_g_base,
                "n_samples": cfg.n_samples, "fg_n": cfg.fg_n,
            },
        )
        provenance.write_sidecar(rec, path)
        print(f"Wrote {path}  ({len(df)} rows)")

    commit = (rec["git_commit"] or "no-git")[:10]
    print(f"  commit {commit}{' (dirty)' if rec['git_dirty'] else ''}, version {rec['package_version']}, "
          f"seed {cfg.seed}, base_case {cfg.base_case}")


if __name__ == "__main__":
    run()
