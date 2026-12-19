"""Data validation for the CI-runs dataset: schema, domains, ranges, missingness, label sanity.

Run as a CI step (non-zero exit on any problem):

    uv run python -m labs.week_04.ci.validate_data [--csv path/to/ci_runs.csv]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from labs.common.make_ci_dataset import (
    BRANCH_TYPES,
    CATEGORICAL_FEATURES,
    LANGUAGES,
    NUMERIC_FEATURES,
    RUNNER_OS,
    TARGET,
)

DOMAINS = {"runner_os": set(RUNNER_OS), "branch_type": set(BRANCH_TYPES), "language": set(LANGUAGES)}
RANGES = {  # inclusive [low, high]; None = unbounded
    "lines_added": (0, None),
    "lines_deleted": (0, None),
    "files_changed": (1, None),
    "tests_changed": (0, None),
    "dependency_update": (0, 1),
    "author_tenure_days": (0, None),
    "author_recent_failures": (0, None),
    "hour_of_day": (0, 23),
    "day_of_week": (0, 6),
    "repo_flaky_tests": (0, None),
    "cache_hit": (0, 1),
}
MAX_MISSING = {"cache_hit": 0.15}  # every other column must be complete
FAILURE_RATE_BOUNDS = (0.05, 0.50)
MIN_ROWS = 1_000


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of human-readable problems (empty list = data is fit for training)."""
    problems: list[str] = []
    required = CATEGORICAL_FEATURES + NUMERIC_FEATURES + [TARGET, "timestamp", "run_id"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        return [f"missing columns: {missing_cols}"]  # nothing else is meaningful

    if len(df) < MIN_ROWS:
        problems.append(f"only {len(df)} rows (< {MIN_ROWS})")
    if df["run_id"].duplicated().any():
        problems.append(f"{int(df['run_id'].duplicated().sum())} duplicate run_id values")

    for col in NUMERIC_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"{col}: expected numeric dtype, got {df[col].dtype}")
    for col in CATEGORICAL_FEATURES:
        if pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"{col}: expected string/categorical dtype, got {df[col].dtype}")

    for col, allowed in DOMAINS.items():
        unknown = set(df[col].dropna().unique()) - allowed
        if unknown:
            problems.append(f"{col}: unexpected categories {sorted(map(str, unknown))}")

    for col, (lo, hi) in RANGES.items():
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        values = df[col].dropna()
        if lo is not None and (values < lo).any():
            problems.append(f"{col}: {int((values < lo).sum())} values below {lo}")
        if hi is not None and (values > hi).any():
            problems.append(f"{col}: {int((values > hi).sum())} values above {hi}")
    if (df["tests_changed"] > df["files_changed"]).any():
        problems.append("tests_changed exceeds files_changed in some rows")

    for col in required:
        frac = float(df[col].isna().mean())
        limit = MAX_MISSING.get(col, 0.0)
        if frac > limit:
            problems.append(f"{col}: {frac:.1%} missing (limit {limit:.0%})")

    labels = set(df[TARGET].dropna().unique())
    if not labels <= {0, 1}:
        problems.append(f"{TARGET}: labels must be 0/1, found {sorted(labels)}")
    else:
        rate = float(df[TARGET].mean())
        lo, hi = FAILURE_RATE_BOUNDS
        if not lo <= rate <= hi:
            problems.append(f"{TARGET}: failure rate {rate:.1%} outside [{lo:.0%}, {hi:.0%}]")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, help="defaults to the course dataset")
    args = parser.parse_args(argv)
    if args.csv:
        df = pd.read_csv(args.csv, parse_dates=["timestamp"])
    else:
        from labs.common.data import load_ci_runs

        df = load_ci_runs()
    problems = validate(df)
    if problems:
        print(f"data validation FAILED ({len(problems)} problems):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"data validation passed: {len(df):,} rows, failure rate {df[TARGET].mean():.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
