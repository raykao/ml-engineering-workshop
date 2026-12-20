"""A local Delta Lake with ``deltalake`` (delta-rs), so Day 37's lakehouse ideas can be run without Spark.

Delta Lake is a table format, not a service: Parquet data files plus a ``_delta_log`` directory of JSON
commits. delta-rs reads and writes the same format from Python, with no JVM. Spark on Databricks
reads these tables too: they are the same files.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
from deltalake import DeltaTable, write_deltalake


def write_table(df: pd.DataFrame, path: Path, mode: str = "overwrite") -> None:
    """Create (``overwrite``) or add to (``append``) a Delta table. Appends enforce the stored schema."""
    write_deltalake(str(path), df, mode=mode)


def read_table(path: Path, version: int | None = None) -> pd.DataFrame:
    """Read the latest version, or an earlier one (time travel)."""
    return DeltaTable(str(path), version=version).to_pandas()


def history(path: Path) -> pd.DataFrame:
    """One row per commit: the version, the operation and the commit time."""
    rows = [
        {"version": h.get("version"), "operation": h.get("operation"), "timestamp": h.get("timestamp")}
        for h in DeltaTable(str(path)).history()
    ]
    return pd.DataFrame(rows).sort_values("version").reset_index(drop=True)


def upsert(path: Path, updates: pd.DataFrame, key: str) -> dict:
    """``MERGE INTO``: update matching rows, insert new ones. Returns the commit's metrics."""
    return (
        DeltaTable(str(path))
        .merge(pa.Table.from_pandas(updates, preserve_index=False), predicate=f"t.{key} = s.{key}",
               source_alias="s", target_alias="t")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute()
    )


def data_files(path: Path) -> list[str]:
    """The Parquet files the latest version points to."""
    return sorted(Path(u).name for u in DeltaTable(str(path)).file_uris())


def restore(path: Path, version: int) -> None:
    """``RESTORE TABLE ... TO VERSION AS OF``: a *new* commit that makes the old contents current again."""
    DeltaTable(str(path)).restore(version)


def vacuum_dry_run(path: Path, retention_hours: int = 168) -> list[str]:
    """Files ``VACUUM`` would delete (unreferenced and older than the retention window). Deletes nothing."""
    return sorted(Path(f).name for f in DeltaTable(str(path)).vacuum(retention_hours=retention_hours, dry_run=True))


def log_files(path: Path) -> list[str]:
    """The JSON commits in ``_delta_log``: this directory *is* the table's history."""
    return sorted(p.name for p in (Path(path) / "_delta_log").glob("*.json"))
