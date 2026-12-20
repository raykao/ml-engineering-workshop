"""Declarative data validation with pandera (Day 52).

Month 1's ``labs/week_04/ci/validate_data.py`` checks the same expectations with hand-written
loops. This version states them as a *schema*: a versioned, importable object that can be applied
in training, in CI and (on a sample of traffic) in serving, and that reports every failure at once
with the offending rows.

Two levels of check:

* column checks: dtype, domain, range, nullability, uniqueness;
* table checks: properties of the whole frame (row count, label rate, missingness).
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from labs.common.make_ci_dataset import BRANCH_TYPES, LANGUAGES, REPOS, RUNNER_OS

SCHEMA_VERSION = "2026-01"
MIN_ROWS = 1_000
MAX_CACHE_HIT_MISSING = 0.15
FAILURE_RATE_BOUNDS = (0.05, 0.50)


def _nonneg_int(**kwargs) -> pa.Column:
    return pa.Column(int, pa.Check.ge(0), **kwargs)


def _table_checks() -> list[pa.Check]:
    return [
        pa.Check(lambda df: len(df) >= MIN_ROWS, error=f"fewer than {MIN_ROWS} rows"),
        pa.Check(
            lambda df: FAILURE_RATE_BOUNDS[0] <= df["failed"].mean() <= FAILURE_RATE_BOUNDS[1],
            error=f"failure rate outside {FAILURE_RATE_BOUNDS}",
        ),
        pa.Check(
            lambda df: df["cache_hit"].isna().mean() <= MAX_CACHE_HIT_MISSING,
            error=f"more than {MAX_CACHE_HIT_MISSING:.0%} of cache_hit is missing",
        ),
    ]


CI_RUNS_SCHEMA = pa.DataFrameSchema(
    {
        "run_id": pa.Column(int, unique=True),
        "timestamp": pa.Column("datetime64[us]"),
        "repo": pa.Column(str, pa.Check.isin(REPOS)),
        "language": pa.Column(str, pa.Check.isin(LANGUAGES)),
        "runner_os": pa.Column(str, pa.Check.isin(RUNNER_OS)),
        "branch_type": pa.Column(str, pa.Check.isin(BRANCH_TYPES)),
        # Upper bounds are plausibility limits, not business rules: they catch unit mistakes.
        "lines_added": pa.Column(int, pa.Check.in_range(0, 1_000_000)),
        "lines_deleted": pa.Column(int, pa.Check.in_range(0, 1_000_000)),
        "files_changed": pa.Column(int, pa.Check.in_range(1, 100_000)),
        "tests_changed": _nonneg_int(),
        "dependency_update": pa.Column(int, pa.Check.isin([0, 1])),
        "author_tenure_days": pa.Column(int, pa.Check.in_range(0, 20_000)),
        "author_recent_failures": _nonneg_int(),
        "hour_of_day": pa.Column(int, pa.Check.in_range(0, 23)),
        "day_of_week": pa.Column(int, pa.Check.in_range(0, 6)),
        "repo_flaky_tests": _nonneg_int(),
        "cache_hit": pa.Column(float, pa.Check.in_range(0, 1), nullable=True),
        "failed": pa.Column(int, pa.Check.isin([0, 1])),
    },
    checks=_table_checks(),
    # build_duration_sec is deliberately not listed: it is a leaky column, and non-strict mode
    # lets it pass through the schema without blessing it as a feature.
    strict=False,
    coerce=False,
    name=f"ci_runs_{SCHEMA_VERSION}",
)


def validate(df: pd.DataFrame) -> list[str]:
    """Every problem found, one line each (an empty list means the frame is valid)."""
    try:
        CI_RUNS_SCHEMA.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        cases = exc.failure_cases
        problems = set()
        for (column, check), group in cases.groupby(["column", "check"], dropna=False):
            if check == "column_in_dataframe":
                problems.update(f"missing column: {name}" for name in group["failure_case"])
            else:
                where = (
                    column
                    if isinstance(column, str) and column != CI_RUNS_SCHEMA.name
                    else "<table>"
                )
                problems.add(f"{where}: {check} ({len(group)} failing)")
        return sorted(problems)
    return []


if __name__ == "__main__":
    # Validate the "fresh" data the retrain job will use; a non-zero exit stops the workflow.
    from labs.common.data import load_ci_runs

    found = validate(load_ci_runs(drifted=True))
    print("\n".join(found) if found else "data ok")
    raise SystemExit(1 if found else 0)
