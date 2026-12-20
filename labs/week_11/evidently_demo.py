"""Evidently's data-drift report on the CI-runs data (Day 53). NOT part of the course environment.

Evidently 0.7.x does not import under pandas 3, which this repository pins, so run it in a
throwaway environment with pandas 2:

    uv venv labs/week_11/output/evvenv --python 3.12
    uv pip install --python labs/week_11/output/evvenv/bin/python "pandas<3" evidently
    labs/week_11/output/evvenv/bin/python labs/week_11/evidently_demo.py
"""

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

ref = pd.read_csv("labs/data/ci_runs.csv")
cur = pd.read_csv("labs/data/ci_runs_drifted.csv")
# Pass only the model's inputs: IDs, timestamps and the label are not features to monitor.
numeric = ["lines_added", "lines_deleted", "files_changed", "tests_changed", "dependency_update",
           "author_tenure_days", "author_recent_failures", "hour_of_day", "day_of_week",
           "repo_flaky_tests", "cache_hit"]  # fmt: skip
categorical = ["repo", "language", "runner_os", "branch_type"]
ref, cur = ref[numeric + categorical], cur[numeric + categorical]
schema = DataDefinition(numerical_columns=numeric, categorical_columns=categorical)
snapshot = Report([DataDriftPreset()]).run(
    Dataset.from_pandas(cur, data_definition=schema),
    Dataset.from_pandas(ref, data_definition=schema),
)
snapshot.save_html("labs/week_11/output/evidently_drift.html")
result = snapshot.dict()
for metric in result["metrics"]:
    print(metric["metric_name"], "->", metric["value"])
