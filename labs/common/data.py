"""Shared helpers for loading the course datasets from any working directory."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from labs.common.make_ci_dataset import generate

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "labs" / "data"


def load_ci_runs(drifted: bool = False, rows: int = 20_000, seed: int = 42) -> pd.DataFrame:
    """Load the CI-runs dataset, generating and caching it on first use."""
    path = DATA_DIR / ("ci_runs_drifted.csv" if drifted else "ci_runs.csv")
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        generate(rows=rows, seed=seed, drift=drifted).to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=["timestamp"])
