"""CLI smoke tests for redmapper-selfunc check-config and slurm dry-run."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from redmapper_selfunc.cli import app

runner = CliRunner()


def test_cli_check_config(repo_root: Path) -> None:
    res = runner.invoke(app, ["check-config", str(repo_root / "configs/des_y3_fiducial.yaml")])
    assert res.exit_code == 0, res.output
    assert "Config OK: run=des_y3" in res.output


def test_cli_slurm_submit_dry_run(repo_root: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("REDMAPPER_SELFUNC_WORK_DIR", str(tmp_path))
    res = runner.invoke(
        app,
        ["slurm", "submit", str(repo_root / "configs/des_y3_fiducial.yaml"), "--dry-run"],
    )
    assert res.exit_code == 0, res.output
    assert '"dry_run": true' in res.output
    assert (tmp_path / "runs/des_y3_fiducial/sbatch/selection_estimator.sbatch").exists()
