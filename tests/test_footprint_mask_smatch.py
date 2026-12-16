"""Tests for smatch annular fracgood AND AST architectural/library guards."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from redmapper_selfunc.survey.footprint_mask import compute_annular_fracgood

_FORBIDDEN_TREE_SYMBOLS = {"cKDTree", "KDTree", "BallTree", "match_coordinates_sky", "search_around_sky"}


def test_ast_guard_no_ckdtree_or_camb_or_validation_in_src(repo_root: Path) -> None:
    """Enforce smatch-only matching, CLensPy-first cosmology, and blind Estimator isolation."""
    src_dir = repo_root / "src" / "redmapper_selfunc"
    py_files = sorted(src_dir.rglob("*.py"))
    assert len(py_files) > 10

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod != "camb", f"Direct camb import forbidden in {py_file}"
                    assert root_mod != "validation", f"Estimator src/ must never import validation in {py_file}"
                    assert alias.name not in _FORBIDDEN_TREE_SYMBOLS, f"Forbidden tree import in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root_mod = mod.split(".")[0]
                assert root_mod != "camb", f"Direct camb import forbidden in {py_file}"
                assert root_mod != "validation", f"Estimator src/ must never import validation in {py_file}"
                for alias in node.names:
                    assert alias.name not in _FORBIDDEN_TREE_SYMBOLS, (
                        f"Forbidden spatial tree symbol {alias.name!r} in {py_file}"
                    )
            elif isinstance(node, ast.Attribute):
                assert node.attr not in _FORBIDDEN_TREE_SYMBOLS, (
                    f"Forbidden spatial tree attribute {node.attr!r} in {py_file}"
                )


def test_compute_annular_fracgood_synthetic_smatch() -> None:
    x_edges = np.array([0.20, 0.50, 1.00, 2.00], dtype=np.float64)
    c_ra = np.array([180.0], dtype=np.float64)
    c_dec = np.array([0.0], dtype=np.float64)
    c_chi = np.array([800.0], dtype=np.float64)
    c_rlam = np.array([1.0], dtype=np.float64)
    c_fg = np.array([0.95], dtype=np.float64)

    # Place mask pixels around (180, 0)
    rng = np.random.default_rng(7)
    cp_ra = 180.0 + rng.uniform(-0.25, 0.25, size=500)
    cp_dec = rng.uniform(-0.25, 0.25, size=500)
    cp_fg = np.full(500, 0.90, dtype=np.float64)

    area_eff, f_good = compute_annular_fracgood(
        c_ra, c_dec, c_chi, c_rlam, c_fg, cp_ra, cp_dec, cp_fg,
        x_edges=x_edges, R_min_hiMpc=0.20, R_max_hiMpc=30.0, min_unmasked_pixels=4.0,
    )
    assert area_eff.shape == (1, 3)
    assert f_good.shape == (1, 3)
    assert np.all(area_eff > 0.0)
    assert np.all((f_good >= 0.0) & (f_good <= 1.0))
