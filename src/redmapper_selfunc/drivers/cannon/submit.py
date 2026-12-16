"""Render Jinja2 .sbatch templates and submit the 3-stage Cannon Slurm DAG."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from redmapper_selfunc.utils.run_config import AnalysisConfig

_TEMPLATE_DIR = Path(__file__).resolve().parent


def _n_tiles_from_manifest(manifest_path: Path) -> int:
    if not manifest_path.exists():
        return 138
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "n_supertiles" in data:
        return int(data["n_supertiles"])
    return len(data.get("supertiles", []))


def render_sbatch_scripts(
    cfg: AnalysisConfig,
    config_yaml: str | Path,
    *,
    out_dir: str | Path | None = None,
    venv_bin: str | Path | None = None,
    params_ini: str | Path | None = None,
    tile_indices: list[int] | None = None,
) -> dict[str, Path]:
    """Render the 3 Cannon ``.sbatch`` scripts from Jinja2 templates."""
    target_dir = Path(out_dir) if out_dir is not None else Path(cfg.paths.output_dir) / "sbatch"
    target_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(cfg.slurm.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    vbin = str(venv_bin) if venv_bin is not None else str(Path(sys.executable).parent)
    if tile_indices is not None:
        array_spec = ",".join(str(i) for i in tile_indices)
    else:
        n_tiles = _n_tiles_from_manifest(Path(cfg.paths.sky_tile_manifest))
        array_spec = f"0-{max(n_tiles - 1, 0)}"

    env = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)), autoescape=False)
    common = {
        "run_tag": cfg.run.tag,
        "account": cfg.slurm.account,
        "partition": cfg.slurm.partition,
        "log_dir": str(log_dir),
        "venv_bin": vbin,
        "config_yaml": str(Path(config_yaml).resolve()),
        "params_ini": str(Path(params_ini).resolve()) if params_ini is not None else "",
    }

    specs = [
        (
            "annular_profiles",
            "annular_profiles.sbatch.j2",
            {
                **common,
                "cpus": cfg.slurm.measure_profiles.cpus,
                "mem_gb": cfg.slurm.measure_profiles.mem_gb,
                "time_limit": cfg.slurm.measure_profiles.time,
                "array_spec": array_spec,
            },
        ),
        (
            "fullsky_stack",
            "fullsky_stack.sbatch.j2",
            {
                **common,
                "cpus": cfg.slurm.stack_fullsky.cpus,
                "mem_gb": cfg.slurm.stack_fullsky.mem_gb,
                "time_limit": cfg.slurm.stack_fullsky.time,
            },
        ),
        (
            "selection_estimator",
            "selection_estimator.sbatch.j2",
            {
                **common,
                "cpus": cfg.slurm.calibrate_estimator.cpus,
                "mem_gb": cfg.slurm.calibrate_estimator.mem_gb,
                "time_limit": cfg.slurm.calibrate_estimator.time,
            },
        ),
    ]

    rendered: dict[str, Path] = {}
    for key, tpl_name, ctx in specs:
        tpl = env.get_template(tpl_name)
        out_p = target_dir / f"{key}.sbatch"
        out_p.write_text(tpl.render(**ctx), encoding="utf-8")
        rendered[key] = out_p
    return rendered


def _sbatch_submit(script: Path, *, dependency: str | None = None) -> str:
    cmd = ["sbatch", "--parsable"]
    if dependency:
        cmd.extend(["--dependency", dependency])
    cmd.append(str(script))
    out = subprocess.check_output(cmd, text=True).strip()
    return out.split(";")[0]


def submit_cannon_dag(
    cfg: AnalysisConfig,
    config_yaml: str | Path,
    *,
    params_ini: str | Path | None = None,
    dry_run: bool = False,
    tile_indices: list[int] | None = None,
    skip_measure: bool = False,
    skip_stack: bool = False,
) -> dict[str, Any]:
    """Render and optionally submit the 3-stage Slurm dependency chain on Cannon."""
    scripts = render_sbatch_scripts(
        cfg, config_yaml, params_ini=params_ini, tile_indices=tile_indices
    )
    if dry_run:
        return {"dry_run": True, "scripts": {k: str(v) for k, v in scripts.items()}}

    job_ids: dict[str, str] = {}
    dep: str | None = None
    if not skip_measure:
        jid_tile = _sbatch_submit(scripts["annular_profiles"])
        job_ids["annular_profiles"] = jid_tile
        dep = f"afterok:{jid_tile}"
    if not skip_stack:
        jid_stack = _sbatch_submit(scripts["fullsky_stack"], dependency=dep)
        job_ids["fullsky_stack"] = jid_stack
        dep = f"afterok:{jid_stack}"
    jid_est = _sbatch_submit(scripts["selection_estimator"], dependency=dep)
    job_ids["selection_estimator"] = jid_est

    out_dir = Path(cfg.paths.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "slurm_job_ids.json").write_text(json.dumps(job_ids, indent=2), encoding="utf-8")
    return {"dry_run": False, "job_ids": job_ids, "scripts": {k: str(v) for k, v in scripts.items()}}
