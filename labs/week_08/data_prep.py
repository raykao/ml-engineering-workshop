"""Data preparation for the CI-runs model, written twice: pandas here, Spark in ``spark/data_prep_spark.py``.

The two implementations must agree. The pandas one runs anywhere (and is what the tests check); the
Spark one runs on Databricks, where the data would be too big for one machine's memory.

The one non-trivial feature is a *leak-free rolling failure rate per repo*: the share of the previous
``window`` runs of the same repo that failed. "Previous" is the whole point: if the current run's own
label were in the window the model would be handed the answer.
"""

from __future__ import annotations

import pandas as pd

from labs.common.make_ci_dataset import TARGET

WINDOW = 50
MIN_HISTORY = 5
ROLLING = "repo_recent_fail_rate"


def validate(df: pd.DataFrame) -> dict[str, int]:
    """Row counts for each data-quality rule. On Databricks these become Delta CHECK constraints or
    pipeline expectations; here they are plain assertions about the frame."""
    return {
        "duplicate_run_id": int(df["run_id"].duplicated().sum()),
        "null_target": int(df[TARGET].isna().sum()),
        "negative_lines": int(((df["lines_added"] < 0) | (df["lines_deleted"] < 0)).sum()),
        "bad_hour": int((~df["hour_of_day"].between(0, 23)).sum()),
        "null_timestamp": int(df["timestamp"].isna().sum()),
    }


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that violate ``validate`` (keeping the first of any duplicate run id)."""
    out = df.drop_duplicates("run_id", keep="first")
    out = out.dropna(subset=[TARGET, "timestamp"])
    ok = (out["lines_added"] >= 0) & (out["lines_deleted"] >= 0) & out["hour_of_day"].between(0, 23)
    return out[ok]


def add_rolling_fail_rate(df: pd.DataFrame, window: int = WINDOW, min_history: int = MIN_HISTORY) -> pd.DataFrame:
    """Add ``repo_recent_fail_rate``: mean of ``failed`` over the previous ``window`` runs of the repo.

    NaN until the repo has ``min_history`` earlier runs. Ties on timestamp are broken by ``run_id``.
    """
    out = df.sort_values(["timestamp", "run_id"]).copy()
    previous = out.groupby("repo")[TARGET].shift(1)  # excludes the current row's own label
    out[ROLLING] = (
        previous.groupby(out["repo"]).rolling(window, min_periods=min_history).mean().reset_index(level=0, drop=True)
    )
    return out


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """clean -> rolling feature, ordered by time. The result is the 'silver' table."""
    return add_rolling_fail_rate(clean(df))
