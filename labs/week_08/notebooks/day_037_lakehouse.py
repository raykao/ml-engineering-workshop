# Databricks notebook source
# MAGIC %md
# MAGIC # Day 37 — Lakehouse data prep (runs on Databricks *and* on a laptop)
# MAGIC
# MAGIC Bronze (raw) -> silver (validated, with a leak-free feature). On Databricks the tables are Unity
# MAGIC Catalog tables and the transformation is Spark. On a laptop they are local Delta tables and the
# MAGIC transformation is pandas. Both paths call functions that implement the same rules.
# MAGIC
# MAGIC Local run: `uv run python -m labs.week_08.run_notebook labs/week_08/notebooks/day_037_lakehouse.py`

# COMMAND ----------

from pathlib import Path

from labs.common.make_ci_dataset import generate
from labs.week_08.dbx import on_databricks

try:
    spark  # noqa: B018 - defined by Databricks, absent locally
    use_spark = True
except NameError:
    use_spark = False

# Free Edition gives every workspace a catalog named `workspace` with a `default` schema.
CATALOG, SCHEMA = "workspace", "default"
print("on Databricks:", on_databricks(), "| using Spark:", use_spark)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Bronze: land the raw data
# MAGIC `saveAsTable("catalog.schema.table")` creates a **managed Delta table** in Unity Catalog.

# COMMAND ----------

raw = generate()  # same rows as load_ci_runs(), without writing a CSV next to the code
if use_spark:
    from labs.week_08.spark.data_prep_spark import build_silver_tables

    bronze_name = f"{CATALOG}.{SCHEMA}.ci_runs_bronze"
    silver_name = f"{CATALOG}.{SCHEMA}.ci_runs_silver"
    print(build_silver_tables(spark, raw, CATALOG, SCHEMA))  # noqa: F821
else:
    from labs.week_08 import lakehouse

    local_root = Path("labs/week_08/output/notebook_lakehouse")
    bronze_path = local_root / "ci_runs_bronze"
    lakehouse.write_table(raw, bronze_path)
    print("wrote", bronze_path, len(lakehouse.read_table(bronze_path)), "rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver: validate, clean, add `repo_recent_fail_rate`
# MAGIC On Databricks `build_silver_tables` (above) already did bronze -> silver with Spark
# MAGIC (`labs/week_08/spark/data_prep_spark.py`). Locally the pandas twin (`labs/week_08/data_prep.py`) does it.

# COMMAND ----------

if not use_spark:
    from labs.week_08.data_prep import prepare, validate

    silver = prepare(lakehouse.read_table(bronze_path))
    silver_path = local_root / "ci_runs_silver"
    lakehouse.write_table(silver, silver_path)
    print("violations after cleaning:", validate(silver))
    print("wrote", silver_path, len(silver), "rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Inspect the table's history
# MAGIC On Databricks that is `DESCRIBE HISTORY`; locally it is the Delta log read by delta-rs.

# COMMAND ----------

if use_spark:
    display(spark.sql(f"DESCRIBE HISTORY {silver_name}"))  # noqa: F821
else:
    print(lakehouse.history(silver_path).drop(columns="timestamp").to_string(index=False))
