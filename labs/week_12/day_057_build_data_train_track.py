# %% [markdown]
# # Day 57 — Build: data pipeline, training, tracking
#
# 1. validate the data (and show validation catching a corrupted copy)
# 2. one command trains, exports and tracks a candidate; run it twice to prove reproducibility
# 3. train a second family (HistGradientBoosting) and compare the two in MLflow
# 4. register the logreg as the champion; judge the hgb challenger with the eval gate's
#    non-inferiority check

# %%
import shutil
from pathlib import Path

import mlflow
import numpy as np

from labs.common.data import load_ci_runs
from labs.week_11.validation import validate
from labs.week_12.eval_gate import evaluate_candidate
from labs.week_12.pipeline import REGISTERED_MODEL, data_fingerprint, train_and_package

OUT = Path(__file__).parent / "output" / "day57"
shutil.rmtree(OUT, ignore_errors=True)
tracking = f"sqlite:///{(OUT / 'mlflow.db').resolve()}"
OUT.mkdir(parents=True)

# %% [markdown]
# ## 1. Validate: clean data, then a corrupted copy

# %%
df = load_ci_runs()
print("clean data problems:", validate(df) or "none")
bad = df.copy()
bad.loc[bad.index[:5], "duration_minutes"] = -3.0
bad.loc[bad.index[5:8], "runner_os"] = "plan9"
bad.loc[bad.index[8], "failed"] = 2
for problem in validate(bad):
    print("  caught:", problem)
print("fingerprint(clean) :", data_fingerprint(df))
print("fingerprint(bad)   :", data_fingerprint(bad))

# %% [markdown]
# ## 2. One command, twice: same data fingerprint, same model

# %%
a = train_and_package(OUT / "a", tracking_uri=tracking, register=True)
b = train_and_package(OUT / "b", tracking_uri=tracking)
print("roc_auc a / b:", a.metrics["roc_auc"], b.metrics["roc_auc"])
same_scores = np.allclose(
    a.pipeline.predict_proba(a.splits.X_test), b.pipeline.predict_proba(b.splits.X_test)
)
print("identical scores:", same_scores)

# %% [markdown]
# ## 3. A second family, tracked in the same experiment

# %%
h = train_and_package(OUT / "hgb", family="hgb", tracking_uri=tracking, version="1.1.0")
mlflow.set_tracking_uri(tracking)
runs = mlflow.search_runs(experiment_names=["capstone"], order_by=["start_time ASC"])
cols = ["run_id", "params.family", "metrics.roc_auc", "metrics.pr_auc", "tags.git_sha"]
runs["run_id"] = runs["run_id"].str[:8]
print(runs[[c for c in cols if c in runs.columns]].to_string(index=False))

# %% [markdown]
# ## 4. Challenger vs champion, through the same gate the CI will use

# %%
report = evaluate_candidate(
    h.bundle,
    splits=h.splits,
    reference_scores=h.pipeline.predict_proba(h.splits.X_test)[:, 1],
    champion_bundle=a.bundle,
)
print(report.to_markdown())
client = mlflow.MlflowClient()
versions = client.search_model_versions(f"name='{REGISTERED_MODEL}'")
print("registered versions:", [(v.version, v.run_id[:8]) for v in versions])
