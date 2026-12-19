# %% [markdown]
# # Day 16 — Experiment tracking with MLflow
#
# Run a small hyperparameter sweep over three model families, log *everything* to MLflow
# (params, metrics, datasets, plots, an eval report and the model itself), then query the runs
# programmatically to find the best one.
#
# Tracking target:
# * default: a local SQLite file at labs/week_04/output/mlflow.db (no server needed)
# * with a server: `MLFLOW_TRACKING_URI=http://127.0.0.1:5000 uv run python labs/week_04/day_016_mlflow_tracking.py`

# %%
import warnings

import mlflow
import mlflow.sklearn

from labs.week_04.pipeline import build_pipeline, features_and_target
from labs.week_04.tracking import (
    SELECTION_METRIC,
    best_run,
    configure_tracking,
    get_or_create_experiment,
    load_splits,
    run_sweep,
)

uri = configure_tracking()
exp_id = get_or_create_experiment()
print(f"tracking URI : {uri}")
print(f"experiment id: {exp_id} ({mlflow.get_experiment(exp_id).artifact_location})")

# %% [markdown]
# ## 1. Data: a time-based 60/20/20 split
# Train on the oldest runs, choose models on the next slice (validation), and keep the newest
# slice (test) untouched until Day 17's champion/challenger decision.

# %%
splits = load_splits()
for name, part in [("train", splits.train), ("val", splits.val), ("test", splits.test)]:
    print(f"{name:<5} {len(part):>6,} rows  failure rate {part['failed'].mean():.1%}  "
          f"{part['timestamp'].min():%Y-%m-%d} -> {part['timestamp'].max():%Y-%m-%d}")

# %% [markdown]
# ## 2. A manual-logging sweep
# Each config becomes one MLflow **run**: params, validation metrics, the train/val datasets,
# two plots, a JSON + Markdown eval report and the fitted pipeline as an MLflow 3 LoggedModel.

# %%
results = run_sweep(splits)

# %% [markdown]
# ## 3. Autologging, for comparison
# One line, lots of logging, but look at *what* it logs: every constructor argument of every
# pipeline step, and **training-set** metrics. Useful for exploration, not a substitute for
# your own held-out evaluation.

# %%
warnings.filterwarnings("ignore", category=FutureWarning)  # autolog's metric patching vs sklearn 1.10
mlflow.sklearn.autolog(log_models=False, silent=True)
X_train, y_train = features_and_target(splits.train)
with mlflow.start_run(run_name="autolog-demo-hgb", tags={"sweep": "autolog"}) as run:
    build_pipeline("hgb", learning_rate=0.1, max_iter=200).fit(X_train, y_train)
mlflow.sklearn.autolog(disable=True)

auto = mlflow.get_run(run.info.run_id)
print(f"autolog logged {len(auto.data.params)} params, e.g. "
      f"{sorted(auto.data.params)[:3]}")
print("autolog metrics:", {k: round(v, 3) for k, v in sorted(auto.data.metrics.items())})

# %% [markdown]
# ## 4. Query runs like a database
# `search_runs` returns a pandas DataFrame: filter on params/metrics/tags, order, slice.

# %%
runs = mlflow.search_runs(
    experiment_ids=[exp_id],
    filter_string="tags.sweep = 'day16' and attributes.status = 'FINISHED'",
    order_by=[f"metrics.{SELECTION_METRIC} DESC"],
)
cols = ["tags.mlflow.runName", "metrics.val_roc_auc", "metrics.val_pr_auc",
        "metrics.val_cost_per_run", "metrics.val_threshold"]
print(f"{len(runs)} sweep runs in the experiment (re-running the script adds more)")
print(runs[cols].head(5).round(4).to_string(index=False))

hgb_only = mlflow.search_runs(
    experiment_ids=[exp_id],
    filter_string="params.model = 'hgb' and metrics.val_roc_auc > 0.70",
    order_by=["metrics.val_roc_auc DESC"],
)
print(f"\nhgb runs with val_roc_auc > 0.70: {len(hgb_only)}")

# %% [markdown]
# ## 5. The best run and its LoggedModel
# In MLflow 3 a logged model is a first-class object with its own id (`m-...`), linked to the
# run that produced it and carrying its own metrics.

# %%
best = best_run(exp_id, filter_string="tags.sweep = 'day16'")
print(f"best run   : {best['tags.mlflow.runName']} ({best['run_id']})")
print(f"{SELECTION_METRIC:<11}: {best[f'metrics.{SELECTION_METRIC}']:.4f}")

models = mlflow.search_logged_models(
    experiment_ids=[exp_id],
    filter_string=f"source_run_id = '{best['run_id']}'",
    output_format="list",
)
lm = models[0]
print(f"model id   : {lm.model_id}")
print(f"model uri  : {lm.model_uri}")
print(f"metrics on the LoggedModel: {sorted({m.key for m in lm.metrics})[:4]} ...")
print("artifacts  :", [a.path for a in mlflow.MlflowClient().list_artifacts(best["run_id"])])
