"""Stage 2: fit the pipeline described in params.yaml and save it."""

from pathlib import Path

import joblib
import pandas as pd
import yaml
from pipeline import build_pipeline, features_and_target

params = yaml.safe_load(Path("params.yaml").read_text())["train"]
X, y = features_and_target(pd.read_parquet("data/prepared/train.parquet"))

pipe = build_pipeline(params["model"], seed=params["seed"], **params.get("hyperparams", {}))
pipe.fit(X, y)

Path("models").mkdir(exist_ok=True)
joblib.dump(pipe, "models/model.joblib")
print(f"train: fitted {params['model']} {params.get('hyperparams', {})} on {len(X):,} rows")
