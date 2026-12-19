"""Stage 1: validate the raw CSV, drop leaky columns, split by time into train/test parquet."""

from pathlib import Path

import pandas as pd
import yaml
from pipeline import time_split

params = yaml.safe_load(Path("params.yaml").read_text())["prepare"]
df = pd.read_csv("data/ci_runs.csv", parse_dates=["timestamp"])

required = {"timestamp", "failed", "runner_os", "lines_added", "cache_hit"}
missing = required - set(df.columns)
if missing:
    raise SystemExit(f"raw data is missing columns: {sorted(missing)}")

# build_duration_sec is only known after a run finishes: never let it reach training.
df = df.drop(columns=["build_duration_sec"], errors="ignore")
train, test = time_split(df, test_frac=params["test_frac"])

out = Path("data/prepared")
out.mkdir(parents=True, exist_ok=True)
train.to_parquet(out / "train.parquet", index=False)
test.to_parquet(out / "test.parquet", index=False)
print(f"prepare: {len(train):,} train rows, {len(test):,} test rows")
