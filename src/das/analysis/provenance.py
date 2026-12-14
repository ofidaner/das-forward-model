"""Provenance capture for traceable analysis artifacts.

Every analysis artifact (a figure-feeding CSV, a rendered figure) records *how it
was made*: the git commit, whether the working tree was clean, the input config
and its content hash, the RNG seed, and a UTC timestamp. The record returned by
``capture()`` is

  * written to a ``<artifact>.provenance.json`` sidecar next to each artifact,
  * embedded in rendered PNG metadata (matplotlib ``savefig(metadata=...)``), and
  * indexed one row per figure in a figure manifest,

so any figure can be traced back to the exact code + config + data that produced
it.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]


def _git(*args) -> str:
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, cwd=_REPO, timeout=10
        )
        return out.stdout.strip()
    except Exception:
        return ""


def git_commit() -> str:
    return _git("rev-parse", "HEAD")


# Regenerable OUTPUT locations. Dirt here never undermines "which code and
# config produced this artifact" -- and in any multi-step re-run, earlier
# steps' outputs are necessarily on disk (modified/untracked) when later steps
# capture provenance, so counting them would make a clean-tree pipeline
# structurally impossible. Everything else (src/, scripts/, tests/, data/
# configs, docs text) still flags.
_OUTPUT_PREFIXES = ("results/", "docs/figures/", "outputs/")
# Rendered paper figures and their manifests (the render_*.py drivers next to them still flag).
_FIGURE_OUTPUT = re.compile(r"(^|/)figures_[^/]+/([^/]+\.(png|pdf|json)|MANIFEST\.md)$")


def git_dirty() -> bool:
    """True if CODE or CONFIG in the working tree differs from the recorded
    commit. Paths under the declared output locations are ignored -- see
    ``_OUTPUT_PREFIXES``."""
    for line in _git("status", "--porcelain").splitlines():
        # "XY path": _git() strips the whole output, so the FIRST line may have lost
        # its leading space (" M path" -> "M path"); split on whitespace instead of
        # slicing a fixed column.
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        path = parts[1]
        if " -> " in path:                      # rename: "R  old -> new"
            path = path.split(" -> ", 1)[1]
        path = path.strip('"')
        if not (path.startswith(_OUTPUT_PREFIXES) or _FIGURE_OUTPUT.search(path)):
            return True
    return False


def file_sha256(path) -> str:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def capture(*, config_path=None, seed=None, source=None, extra=None) -> dict:
    """Collect a provenance record.

    Parameters
    ----------
    config_path : path to the input config (its SHA-256 is recorded).
    seed        : RNG seed used (None if the artifact is deterministic).
    source      : the script/module that produced the artifact.
    extra       : any additional key/values (e.g. base_case, n_samples).
    """
    # Git only when the package root is itself a git work tree; an unpacked release (no .git), or one
    # unpacked inside some other repository, must not record a foreign or empty "clean" commit.
    in_git = (_REPO / ".git").exists()
    src_rel, src_sha = source, None
    if source is not None:
        sp = Path(source)
        if sp.exists():
            src_sha = file_sha256(sp)
            try:
                src_rel = str(sp.resolve().relative_to(_REPO))
            except ValueError:
                src_rel = sp.name
    from das import __version__
    rec = {
        "git_commit": git_commit() if in_git else None,
        "git_dirty": git_dirty() if in_git else None,
        "package_version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": src_rel,
        "source_sha256": src_sha,
        "seed": seed,
    }
    if config_path is not None:
        # Store repo-relative so artifacts stay portable (no /Users/... leak,
        # works in a freshly-cloned repo); hash from the real file.
        cp = Path(config_path)
        try:
            cp = cp.resolve().relative_to(_REPO)
        except ValueError:
            pass
        rec["config_path"] = str(cp)
        rec["config_sha256"] = file_sha256(config_path)
    if extra:
        rec.update(extra)
    return rec


def write_sidecar(record: dict, artifact_path) -> Path:
    """Write ``<artifact>.provenance.json`` next to an artifact; return its path."""
    side = Path(str(artifact_path) + ".provenance.json")
    side.write_text(json.dumps(record, indent=2, sort_keys=True))
    return side


def png_metadata(record: dict) -> dict:
    """Flatten a provenance record into PNG tEXt metadata (string values only)."""
    return {f"prov_{k}": str(v) for k, v in record.items() if v is not None}


def update_manifest(figure_path, record: dict, manifest_json) -> dict:
    """Upsert one figure's provenance into the machine ledger ``manifest.json``."""
    mp = Path(manifest_json)
    data = json.loads(mp.read_text()) if mp.exists() else {}
    data[Path(figure_path).name] = record
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(data, indent=2, sort_keys=True))
    return data


def render_manifest_md(manifest_json, md_path) -> Path:
    """Regenerate the human-readable ``MANIFEST.md`` table from the JSON ledger."""
    data = json.loads(Path(manifest_json).read_text())
    lines = [
        "# Figure provenance manifest",
        "",
        "Auto-generated from `manifest.json` by the render drivers (do not hand-edit).",
        "Each row ties a tracked figure to the exact script, input config, data",
        "artifact, and git commit that produced it -- full traceability.",
        "",
        "| Figure | Script | Config | Data artifact | Git commit | Seed | Built (UTC) |",
        "|---|---|---|---|---|---|---|",
    ]
    for fig in sorted(data):
        r = data[fig]
        commit = ((r.get("git_commit") or "")[:10] or r.get("package_version") or "—")
        if r.get("git_dirty"):
            commit += " (dirty)"
        lines.append(
            f"| `{fig}` | `{r.get('source', '')}` | `{r.get('config_path', '')}` "
            f"| `{r.get('data_artifact', '')}` | `{commit}` | {r.get('seed', '')} "
            f"| {r.get('timestamp_utc', '')} |"
        )
    out = Path(md_path)
    out.write_text("\n".join(lines) + "\n")
    return out
