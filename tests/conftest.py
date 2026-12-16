"""Shared pytest fixtures for redmapper-selfunc unit and contract tests."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the root directory of the redmapper-selfunc repository."""
    return Path(__file__).resolve().parents[1]
