"""Stage 3: score the saved model on the test split and write metrics.json."""

import json
from pathlib import Path

import joblib
import pandas as pd
import yaml
from pipeline import evaluate, features_and_target

params = yaml.safe_load(Path("params.yaml").read_text())["evaluate"]
X, y = features_and_target(pd.read_parquet("data/prepared/test.parquet"))
pipe = joblib.load("models/model.joblib")

metrics = evaluate(
    y, pipe.predict_proba(X)[:, 1],
    threshold=params["threshold"], cost_fp=params["cost_fp"], cost_fn=params["cost_fn"],
)
metrics = {k: round(v, 4) for k, v in metrics.items()}
Path("metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
print(f"evaluate: roc_auc={metrics['roc_auc']} pr_auc={metrics['pr_auc']} "
      f"cost_per_run={metrics['cost_per_run']}")
