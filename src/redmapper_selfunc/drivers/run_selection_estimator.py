"""End-to-end strictly blind Estimator driver writing the Output DataBlock."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from redmapper_selfunc.richness_field.likelihood_profile_calibration import calibrate_all_slices
from redmapper_selfunc.richness_field.member_richness_inference import deconvolve_all_slices
from redmapper_selfunc.utils.config_io import load_analysis_config
from redmapper_selfunc.utils.data_products import (
    FullSkyRichnessStack,
    MemberRichnessInference,
    RichnessProfileCalibration,
)
from redmapper_selfunc.utils.io import (
    read_fullsky_stack,
    write_cluster_catalog_fits,
    write_datablock_manifest,
    write_fullsky_stack_hdf5,
    write_selection_model_hdf5,
)
from redmapper_selfunc.utils.timing import reset_global_timings, timed


@timed
def run_calibrate_profile(
    yaml_path: str | Path,
    *,
    params_ini_override: str | Path | None = None,
    stack: FullSkyRichnessStack | None = None,
    write_stack_hdf5: bool = False,
) -> tuple[list[RichnessProfileCalibration], Path]:
    """Run stacked-profile calibration and write ``selection_model.h5``."""
    cfg, params = load_analysis_config(yaml_path, params_ini_override=params_ini_override)
    reset_global_timings(enabled=cfg.run.profile_timings)
    out_dir = Path(cfg.paths.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if write_stack_hdf5:
        st = stack or read_fullsky_stack(
            cfg.paths.fullsky_stack_path,
            color_coord_path=cfg.paths.color_coord_path,
            color_midpoints_path=cfg.paths.color_midpoints_path,
        )
        write_fullsky_stack_hdf5(out_dir / "richness_field_stack.h5", st)

    calibrations = calibrate_all_slices(cfg, params, stack=stack)
    model_path = write_selection_model_hdf5(out_dir / "selection_model.h5", calibrations)
    write_datablock_manifest(
        out_dir, cfg, params, yaml_path=yaml_path, ini_path=params_ini_override
    )
    return calibrations, model_path


@timed
def run_infer_member_richness(
    yaml_path: str | Path,
    calibrations: list[RichnessProfileCalibration],
    *,
    params_ini_override: str | Path | None = None,
    stack: FullSkyRichnessStack | None = None,
) -> tuple[list[MemberRichnessInference], Path, Path]:
    """Run per-cluster member-richness deconvolution and write Output DataBlock files."""
    cfg, params = load_analysis_config(yaml_path, params_ini_override=params_ini_override)
    out_dir = Path(cfg.paths.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inferences = deconvolve_all_slices(cfg, params, calibrations, stack=stack)
    model_path = write_selection_model_hdf5(out_dir / "selection_model.h5", calibrations, inferences)
    cat_path = write_cluster_catalog_fits(out_dir / "cluster_catalog.fits", inferences)
    write_datablock_manifest(
        out_dir, cfg, params, yaml_path=yaml_path, ini_path=params_ini_override
    )
    return inferences, model_path, cat_path


@timed
def run_estimate_selection_bias(
    yaml_path: str | Path,
    *,
    params_ini_override: str | Path | None = None,
    export_stack_hdf5: bool = True,
) -> dict[str, Any]:
    """Run end-to-end blind calibration -> deconvolution and write the complete Output DataBlock."""
    cfg, params = load_analysis_config(yaml_path, params_ini_override=params_ini_override)
    reset_global_timings(enabled=cfg.run.profile_timings)
    out_dir = Path(cfg.paths.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stack_out_path = out_dir / "richness_field_stack.h5"
    if export_stack_hdf5:
        st = read_fullsky_stack(
            cfg.paths.fullsky_stack_path,
            color_coord_path=cfg.paths.color_coord_path,
            color_midpoints_path=cfg.paths.color_midpoints_path,
        )
        write_fullsky_stack_hdf5(stack_out_path, st)

    calibrations = calibrate_all_slices(cfg, params)
    inferences = deconvolve_all_slices(cfg, params, calibrations)

    model_path = write_selection_model_hdf5(out_dir / "selection_model.h5", calibrations, inferences)
    cat_path = write_cluster_catalog_fits(out_dir / "cluster_catalog.fits", inferences)
    manifest_path, timing_path = write_datablock_manifest(
        out_dir,
        cfg,
        params,
        yaml_path=yaml_path,
        ini_path=params_ini_override,
        extra={
            "outputs": {
                "richness_field_stack": str(stack_out_path) if export_stack_hdf5 else cfg.paths.fullsky_stack_path,
                "selection_model": str(model_path),
                "cluster_catalog": str(cat_path),
            },
            "n_z_slices": len(calibrations),
            "n_clusters_total": int(sum(len(inf.cluster_id) for inf in inferences)),
        },
    )
    return {
        "output_dir": str(out_dir),
        "richness_field_stack": str(stack_out_path) if export_stack_hdf5 else cfg.paths.fullsky_stack_path,
        "selection_model": str(model_path),
        "cluster_catalog": str(cat_path),
        "run_manifest": str(manifest_path),
        "timing_profile": str(timing_path),
        "calibrations": calibrations,
        "inferences": inferences,
    }
