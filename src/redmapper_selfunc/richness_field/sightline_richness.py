"""Wrapper around ``estevesjh/redmapper`` non-iterative sightline richness field."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from redmapper_selfunc.utils.timing import timed


@timed
def measure_sightline_field(
    redmapper_config_yaml: str | Path,
    *,
    pixel_id: int | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run ``redmapper.RunFieldRichness`` to compute the non-negative lambda_tot(R, z) field.

    Args:
        redmapper_config_yaml: Path to the redMaPPer configuration YAML.
        pixel_id: Optional HEALPix pixel ID for single-pixel execution.
        output_dir: Optional output directory override.

    Returns:
        Summary dictionary with config path, pixel ID, and output path.
    """
    from redmapper import Configuration
    from redmapper.run_field_richness import RunFieldRichness

    cfg_path = Path(redmapper_config_yaml).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"redMaPPer configuration not found: {cfg_path}")

    rm_cfg = Configuration(str(cfg_path))
    if output_dir is not None:
        rm_cfg.outpath = str(Path(output_dir).resolve())
    if pixel_id is not None:
        rm_cfg.hpix = [int(pixel_id)]

    runner = RunFieldRichness(rm_cfg)
    runner.run()
    return {
        "config": str(cfg_path),
        "pixel_id": pixel_id,
        "outpath": getattr(rm_cfg, "outpath", str(output_dir or "")),
    }
