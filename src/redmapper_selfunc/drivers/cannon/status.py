"""Cannon Slurm queue inspection and missing sky-tile detector."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from redmapper_selfunc.utils.run_config import AnalysisConfig


def detect_missing_tiles(cfg: AnalysisConfig) -> list[int]:
    """Return sorted tile indices missing their HDF5 output file."""
    manifest_path = Path(cfg.paths.sky_tile_manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    in_dir = Path(cfg.paths.sky_tile_profiles_dir)
    missing: list[int] = []
    for idx, hp8 in enumerate(manifest["supertiles"]):
        fp = in_dir / f"tile_{idx:03d}_hp8_{int(hp8)}.h5"
        if not fp.exists():
            missing.append(idx)
    return missing


def query_slurm_status(cfg: AnalysisConfig) -> dict[str, Any]:
    """Query ``squeue`` for jobs matching this run tag and report missing sky tiles."""
    tag = cfg.run.tag
    try:
        out = subprocess.check_output(
            ["squeue", "-u", "$USER", "-o", "%i %j %T %M %R"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        lines = [ln for ln in out.splitlines() if tag in ln]
    except Exception:
        lines = []
    missing = detect_missing_tiles(cfg) if Path(cfg.paths.sky_tile_manifest).exists() else []
    return {
        "run_tag": tag,
        "active_jobs": lines,
        "n_missing_tiles": len(missing),
        "missing_tile_indices": missing,
    }
