"""Spark version of ``labs/week_08/data_prep.py``.

Not executed in the reference run: it needs a Spark session (Databricks, or a laptop with Java and
``pyspark``). It is syntax-checked in the tests, and every ``pyspark`` name it uses was checked
against the installed ``pyspark`` package's API. On Databricks, ``spark`` already exists in a notebook.

    from labs.week_08.spark.data_prep_spark import prepare_spark
    silver = prepare_spark(spark.table("main.ml.ci_runs_bronze"))
    silver.write.mode("overwrite").saveAsTable("main.ml.ci_runs_silver")
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

WINDOW = 50
MIN_HISTORY = 5


def clean_spark(df: DataFrame) -> DataFrame:
    """Same rules as ``clean`` in pandas: one row per run_id, no null label or time, sane values."""
    return (
        df.withColumn("timestamp", F.to_timestamp("timestamp"))
        .dropna(subset=["failed", "timestamp"])
        .filter((F.col("lines_added") >= 0) & (F.col("lines_deleted") >= 0))
        .filter(F.col("hour_of_day").between(0, 23))
        .dropDuplicates(["run_id"])
    )


def add_rolling_fail_rate(df: DataFrame, window: int = WINDOW, min_history: int = MIN_HISTORY) -> DataFrame:
    """Mean of ``failed`` over the previous ``window`` runs of the same repo (the current row excluded).

    ``rowsBetween(-window, -1)`` is the Spark spelling of pandas' ``shift(1).rolling(window)``.
    Spark has no notion of "NaN until enough history", so the minimum is a ``when`` on the count.
    """
    w = Window.partitionBy("repo").orderBy("timestamp", "run_id").rowsBetween(-window, -1)
    return df.withColumn(
        "repo_recent_fail_rate",
        F.when(F.count("failed").over(w) >= min_history, F.avg("failed").over(w)),
    )


def prepare_spark(df: DataFrame) -> DataFrame:
    return add_rolling_fail_rate(clean_spark(df)).orderBy("timestamp", "run_id")


def time_split_spark(df: DataFrame, val_start: str = "2026-09-01", test_start: str = "2026-11-01") -> tuple[DataFrame, ...]:
    """The Day 11 time split. A random ``randomSplit`` would leak the future into training."""
    t = F.col("timestamp")
    return (
        df.filter(t < F.lit(val_start).cast("timestamp")),
        df.filter((t >= F.lit(val_start).cast("timestamp")) & (t < F.lit(test_start).cast("timestamp"))),
        df.filter(t >= F.lit(test_start).cast("timestamp")),
    )


def failure_rate_by(df: DataFrame, *cols: str) -> DataFrame:
    """A group-by aggregation: the pandas version is ``df.groupby(list(cols))['failed'].agg(['count', 'mean'])``."""
    return df.groupBy(*cols).agg(F.count("*").alias("runs"), F.avg("failed").alias("fail_rate")).orderBy(*cols)


def build_silver_tables(spark, raw, catalog: str, schema: str) -> dict[str, int]:
    """Land a pandas frame as a bronze Delta table in Unity Catalog, then derive the silver table.

    Returns the row counts. ``saveAsTable`` creates *managed* tables: Unity Catalog owns the storage.
    """
    bronze, silver = f"{catalog}.{schema}.ci_runs_bronze", f"{catalog}.{schema}.ci_runs_silver"
    spark.createDataFrame(raw).write.mode("overwrite").saveAsTable(bronze)
    prepare_spark(spark.table(bronze)).write.mode("overwrite").saveAsTable(silver)
    return {bronze: spark.table(bronze).count(), silver: spark.table(silver).count()}
