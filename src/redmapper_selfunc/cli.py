"""Typer CLI for ``redmapper-selfunc`` (strictly blind Estimator subcommands)."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from redmapper_selfunc.drivers.cannon.status import detect_missing_tiles, query_slurm_status
from redmapper_selfunc.drivers.cannon.submit import submit_cannon_dag
from redmapper_selfunc.drivers.run_selection_estimator import (
    run_calibrate_profile,
    run_estimate_selection_bias,
)
from redmapper_selfunc.richness_field.annular_density import measure_sky_tile
from redmapper_selfunc.richness_field.fullsky_stack import stack_fullsky
from redmapper_selfunc.richness_field.sightline_richness import measure_sightline_field
from redmapper_selfunc.utils.config_io import load_analysis_config
from redmapper_selfunc.utils.timing import format_timing_table

app = typer.Typer(
    name="redmapper-selfunc",
    help="Halo-model richness-density estimator and deconvolution pipeline for redMaPPer.",
    no_args_is_help=True,
)
slurm_app = typer.Typer(help="FASRC Cannon Slurm submission, status, and tile retry commands.")
app.add_typer(slurm_app, name="slurm")


def _print_timings() -> None:
    typer.echo("\n=== @timed Runtime Profile ===")
    typer.echo(format_timing_table())


@app.command("check-config")
def cmd_check_config(
    config_yaml: Path = typer.Argument(..., help="Path to survey YAML configuration."),
    params_ini: Path | None = typer.Option(None, "--params-ini", help="Optional INI override."),
    check_paths: bool = typer.Option(False, "--check-paths", help="Verify input paths exist on disk."),
) -> None:
    """Validate YAML + INI schemas against Pydantic contracts."""
    cfg, params = load_analysis_config(config_yaml, params_ini_override=params_ini)
    typer.echo(f"Config OK: run={cfg.run.name} tag={cfg.run.tag} variant={cfg.run.finder_variant}")
    typer.echo(
        f"  Grid: {cfg.profile_grid.n_rings} rings x {cfg.profile_grid.n_color_bands} bands "
        f"= {cfg.profile_grid.n_cells} cells, {len(cfg.binning.z_bins)} z-slices"
    )
    typer.echo(
        f"  Physics: eta_R_rnd={params.physics_assumptions.estimate_eta_R_from_randoms}, "
        f"pmem_inv={params.physics_assumptions.use_pmem_invariant_response}, "
        f"corr_kernel={params.physics_assumptions.use_correlated_sightline_kernel}, "
        f"float_bkg={params.physics_assumptions.float_local_lambda_rnd}"
    )
    if check_paths:
        missing = [
            f"{k}={v}"
            for k, v in (
                ("fullsky_stack_path", cfg.paths.fullsky_stack_path),
                ("color_coord_path", cfg.paths.color_coord_path),
            )
            if not Path(v).exists()
        ]
        if missing:
            typer.echo("Missing input paths: " + ", ".join(missing), err=True)
            raise typer.Exit(code=1)
        typer.echo("  Input paths verified.")


@app.command("measure-sightline-field")
def cmd_measure_sightline_field(
    redmapper_config: Path = typer.Argument(..., help="Path to redMaPPer YAML configuration."),
    pixel_id: int | None = typer.Option(None, "--pixel-id", help="Optional single HEALPix pixel."),
    output_dir: Path | None = typer.Option(None, "--output-dir", help="Optional output directory."),
) -> None:
    """Run non-iterative redMaPPer lambda_tot(R, z) sightline richness field."""
    res = measure_sightline_field(redmapper_config, pixel_id=pixel_id, output_dir=output_dir)
    typer.echo(json.dumps(res, indent=2))
    _print_timings()


@app.command("measure-annular-profiles")
def cmd_measure_annular_profiles(
    config_yaml: Path = typer.Argument(..., help="Path to survey YAML configuration."),
    tile_idx: int = typer.Option(..., "--tile-idx", help="Sky-tile index from sky_tile_manifest."),
) -> None:
    """Measure 44-cell (x <= 20) cluster and random densities for one sky tile."""
    cfg, _ = load_analysis_config(config_yaml)
    tile, out_path = measure_sky_tile(cfg, tile_idx, write_output=True)
    typer.echo(
        f"Tile {tile_idx:03d} (hp8={tile.hp8_pixel}): "
        f"N_cls={len(tile.z_lam):,}, N_rnd={int(tile.rnd_cnt_s.sum()):,} -> {out_path}"
    )
    _print_timings()


@app.command("stack-fullsky-profiles")
def cmd_stack_fullsky_profiles(
    config_yaml: Path = typer.Argument(..., help="Path to survey YAML configuration."),
) -> None:
    """Pool sky-tile HDF5 stacks via Chan/Welford into richness_field_stack.h5."""
    cfg, _ = load_analysis_config(config_yaml)
    stack, out_path = stack_fullsky(cfg, write_output=True)
    typer.echo(
        f"Stacked full-sky: N_cls={len(stack.z_lam):,}, "
        f"N_rnd={int(stack.rnd_cnt_s.sum()):,} -> {out_path}"
    )
    _print_timings()


@app.command("calibrate-profile")
def cmd_calibrate_profile(
    config_yaml: Path = typer.Argument(..., help="Path to survey YAML configuration."),
    params_ini: Path | None = typer.Option(None, "--params-ini", help="Optional INI override."),
) -> None:
    """Run joint blind stacked-profile and counts calibration -> selection_model.h5."""
    cals, model_path = run_calibrate_profile(config_yaml, params_ini_override=params_ini)
    for cal in cals:
        typer.echo(
            f"  [{cal.z_label}] opt_success={cal.opt_success} nit={cal.opt_nit} "
            f"mu20={cal.sightline_params.get('mu20_phys', float('nan')):.2f} "
            f"sig20={cal.sightline_params.get('sigma_ln_lambda_2h_lambda20', float('nan')):.3f} "
            f"chi2_red={cal.chi2_red_stack:.3f}"
        )
    typer.echo(f"Saved -> {model_path}")
    _print_timings()


@app.command("infer-member-richness")
def cmd_infer_member_richness(
    config_yaml: Path = typer.Argument(..., help="Path to survey YAML configuration."),
    params_ini: Path | None = typer.Option(None, "--params-ini", help="Optional INI override."),
) -> None:
    """Run calibration followed by per-cluster lambda_1h posterior deconvolution."""
    res = run_estimate_selection_bias(config_yaml, params_ini_override=params_ini, export_stack_hdf5=False)
    typer.echo(f"Saved cluster catalog -> {res['cluster_catalog']}")
    typer.echo(f"Saved selection model -> {res['selection_model']}")
    _print_timings()


@app.command("estimate-selection-bias")
def cmd_estimate_selection_bias(
    config_yaml: Path = typer.Argument(..., help="Path to survey YAML configuration."),
    params_ini: Path | None = typer.Option(None, "--params-ini", help="Optional INI override."),
    skip_stack_export: bool = typer.Option(False, "--skip-stack-export", help="Skip copying stack to output_dir."),
) -> None:
    """End-to-end blind calibration -> per-cluster deconvolution + Output DataBlock."""
    res = run_estimate_selection_bias(
        config_yaml,
        params_ini_override=params_ini,
        export_stack_hdf5=not skip_stack_export,
    )
    for cal in res["calibrations"]:
        typer.echo(
            f"  [{cal.z_label}] opt_success={cal.opt_success} nit={cal.opt_nit} "
            f"mu20={cal.sightline_params.get('mu20_phys', float('nan')):.2f} "
            f"sig20={cal.sightline_params.get('sigma_ln_lambda_2h_lambda20', float('nan')):.3f} "
            f"eta_R20={cal.xi_summary.get('eta_R_20', float('nan')):.3f} "
            f"r12_20={cal.xi_summary.get('corr_1h_2h_20', float('nan')):.3f}"
        )
    typer.echo(f"Output DataBlock written to: {res['output_dir']}")
    _print_timings()


@slurm_app.command("submit")
def cmd_slurm_submit(
    config_yaml: Path = typer.Argument(..., help="Path to survey YAML configuration."),
    params_ini: Path | None = typer.Option(None, "--params-ini", help="Optional INI override."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Render .sbatch scripts without submitting."),
    skip_measure: bool = typer.Option(False, "--skip-measure", help="Skip sky-tile measurement stage."),
    skip_stack: bool = typer.Option(False, "--skip-stack", help="Skip full-sky stacking stage."),
) -> None:
    """Render and submit the 3-stage FASRC Cannon Slurm DAG."""
    cfg, _ = load_analysis_config(config_yaml, params_ini_override=params_ini)
    res = submit_cannon_dag(
        cfg, config_yaml, params_ini=params_ini, dry_run=dry_run,
        skip_measure=skip_measure, skip_stack=skip_stack,
    )
    typer.echo(json.dumps(res, indent=2))


@slurm_app.command("status")
def cmd_slurm_status(
    config_yaml: Path = typer.Argument(..., help="Path to survey YAML configuration."),
) -> None:
    """Check active Cannon jobs and report missing sky tiles."""
    cfg, _ = load_analysis_config(config_yaml)
    typer.echo(json.dumps(query_slurm_status(cfg), indent=2))


@slurm_app.command("retry")
def cmd_slurm_retry(
    config_yaml: Path = typer.Argument(..., help="Path to survey YAML configuration."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Render retry script without submitting."),
) -> None:
    """Detect missing sky-tile HDF5 files and resubmit only failed tiles."""
    cfg, _ = load_analysis_config(config_yaml)
    missing = detect_missing_tiles(cfg)
    if not missing:
        typer.echo("All sky tiles present; nothing to retry.")
        return
    res = submit_cannon_dag(cfg, config_yaml, dry_run=dry_run, tile_indices=missing)
    typer.echo(json.dumps(res, indent=2))
