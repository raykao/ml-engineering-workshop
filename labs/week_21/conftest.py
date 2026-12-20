"""Shared fixtures for Week 21 tests.

Test output goes under labs/week_21/output/pytest/ (git-ignored) instead of pytest's tmp_path,
so files from a failing test are easy to inspect afterwards.
"""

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
