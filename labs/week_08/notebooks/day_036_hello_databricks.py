# Databricks notebook source
# MAGIC %md
# MAGIC # Day 36 — Hello, Databricks (and hello, laptop)
# MAGIC
# MAGIC This file is a Databricks **source-format notebook**: the first line is a marker, cells are separated
# MAGIC by `# COMMAND ----------`, and Markdown cells are `# MAGIC %md`. Import it into a Git folder and it
# MAGIC opens as a notebook; run it locally with
# MAGIC `uv run python -m labs.week_08.run_notebook labs/week_08/notebooks/day_036_hello_databricks.py`.

# COMMAND ----------

import os
import platform
import sys

from labs.week_08.dbx import on_databricks

print("python        :", sys.version.split()[0], platform.platform())
print("on Databricks :", on_databricks())
print("runtime       :", os.environ.get("DATABRICKS_RUNTIME_VERSION", "(not on Databricks)"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## What objects does this environment give me?
# MAGIC On Databricks, `spark` (a `SparkSession`) and `dbutils` already exist in a notebook. A plain Python
# MAGIC process has neither, so code that must run in both places asks first.

# COMMAND ----------

try:
    spark  # noqa: B018 - defined by Databricks, absent locally
    has_spark = True
except NameError:
    has_spark = False
print("spark available:", has_spark)

if has_spark:
    # Databricks only: the catalog and schema this session writes to by default.
    print(spark.sql("SELECT current_catalog() AS catalog, current_schema() AS schema").toPandas())  # noqa: F821

# COMMAND ----------

# MAGIC %md
# MAGIC ## Same MLflow code, different backend
# MAGIC `configure_mlflow` picks the SQLite file locally and the workspace server plus the Unity Catalog
# MAGIC registry on Databricks.

# COMMAND ----------

import mlflow

from labs.week_08.dbx import configure_mlflow

experiment = "/Users/you@example.com/day-36-hello" if on_databricks() else "day-36-hello"
target = configure_mlflow(experiment)
with mlflow.start_run(run_name="hello") as run:
    mlflow.log_param("where", "databricks" if on_databricks() else "laptop")
    mlflow.log_metric("answer", 42.0)
print("tracking :", target.tracking_uri)
print("registry :", target.registry_uri)
print("run id   :", run.info.run_id)
