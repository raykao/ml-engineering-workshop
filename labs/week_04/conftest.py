"""Shared fixtures for Week 4 tests.

Test output goes under labs/week_04/output/pytest/ (git-ignored) instead of pytest's tmp_path,
so MLflow databases and artifacts from a failing test are easy to inspect afterwards.
"""

import shutil
from pathlib import Path

import pytest

PYTEST_OUT = Path(__file__).resolve().parent / "output" / "pytest"


@pytest.fixture
def out_dir(request) -> Path:
    path = PYTEST_OUT / request.node.name.replace("[", "_").replace("]", "")
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return path
