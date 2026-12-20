"""Shared fixtures for Week 24 tests (output under labs/week_24/output/pytest/, git-ignored)."""

import shutil
from pathlib import Path

import pytest

PYTEST_OUT = Path(__file__).resolve().parent / "output" / "pytest"


@pytest.fixture
def output_dir(request) -> Path:
    path = PYTEST_OUT / request.node.name.replace("[", "_").replace("]", "")
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return path
