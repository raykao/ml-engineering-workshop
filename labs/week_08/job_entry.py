"""Entry point for Databricks job tasks (``spark_python_task``): ``job_entry.py <command> [args]``.

A ``spark_python_task`` runs a *file*, not a module, and a bundle deploys the repository as plain files
(it does not pip-install it). So the first job here is to put the repository root on ``sys.path``.

    ingest  --catalog C --schema S        generate the synthetic CI runs, write bronze + silver Delta tables
    train   [train_register.py arguments]  train, track, register and gate (see ``train_register.py``)

Not executed in the reference run: it needs a Databricks workspace. Locally, ``train`` works as
``python labs/week_08/job_entry.py train`` and is exactly ``python -m labs.week_08.train_register``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def ingest(argv: list[str]) -> int:
    from pyspark.sql import SparkSession

    from labs.common.make_ci_dataset import generate
    from labs.week_08.spark.data_prep_spark import build_silver_tables

    p = argparse.ArgumentParser(prog="job_entry.py ingest")
    p.add_argument("--catalog", required=True)
    p.add_argument("--schema", required=True)
    a = p.parse_args(argv)
    spark = SparkSession.builder.getOrCreate()
    print(build_silver_tables(spark, generate(), a.catalog, a.schema))
    return 0


def main(argv: list[str]) -> int:
    commands = {"ingest": ingest}
    if argv and argv[0] == "train":
        from labs.week_08.train_register import main as train_main

        return train_main(argv[1:])
    if not argv or argv[0] not in commands:
        sys.exit("usage: job_entry.py {ingest|train} [args]")
    return commands[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
