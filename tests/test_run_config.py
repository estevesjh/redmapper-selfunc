"""Tests for YAML + INI config loading, interpolation, and Pydantic validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from redmapper_selfunc.utils.config_io import load_analysis_config, serialize_params_to_ini


def test_load_des_y3_fiducial(repo_root: Path) -> None:
    cfg, params = load_analysis_config(repo_root / "configs/des_y3_fiducial.yaml")
    assert cfg.run.name == "des_y3"
    assert cfg.profile_grid.n_rings == 11
    assert cfg.profile_grid.n_color_bands == 4
    assert cfg.profile_grid.n_cells == 44
    assert params.physics_assumptions.use_correlated_sightline_kernel is True
    assert params.physics_assumptions.float_local_lambda_rnd is False
    assert params.member_richness_inference.neighbor_x_max == 10.0


def test_load_model_variants_overlay(repo_root: Path) -> None:
    _, p_float = load_analysis_config(
        repo_root / "configs/des_y3_fiducial.yaml",
        params_ini_override=repo_root / "configs/model_variants/floating_local_lambda_rnd.ini",
    )
    assert p_float.physics_assumptions.float_local_lambda_rnd is True
    assert p_float.physics_assumptions.use_correlated_sightline_kernel is True

    _, p_uncorr = load_analysis_config(
        repo_root / "configs/des_y3_fiducial.yaml",
        params_ini_override=repo_root / "configs/model_variants/uncorrelated_sightline.ini",
    )
    assert p_uncorr.physics_assumptions.use_correlated_sightline_kernel is False
    assert p_uncorr.physics_assumptions.use_pmem_invariant_response is False


def test_load_buzzard_simulation_config(repo_root: Path) -> None:
    cfg, params = load_analysis_config(
        repo_root / "validation/simulations/configs/buzzard_optical_default.yaml"
    )
    assert cfg.run.name == "buzzard_qe_v22"
    assert params.physics_assumptions.float_local_lambda_rnd is True
    assert params.member_richness_inference.neighbor_x_max == 4.5
    ini_text = serialize_params_to_ini(params)
    assert "[physics_assumptions]" in ini_text
    assert "float_local_lambda_rnd = true" in ini_text


def test_configs_root_has_no_simulation_files(repo_root: Path) -> None:
    for p in (repo_root / "configs").rglob("*"):
        if p.is_file():
            assert "buzzard" not in p.name.lower(), f"Simulation config found in root configs/: {p}"


def test_invalid_monotonic_edges_rejected(repo_root: Path) -> None:
    from redmapper_selfunc.utils.run_config import AnnularColorGrid

    with pytest.raises(ValueError, match="strictly increasing"):
        AnnularColorGrid(R_over_Rlambda_edges=[0.2, 1.0, 0.8])
