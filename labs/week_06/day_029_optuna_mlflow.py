# %% [markdown]
# # Day 29 — Hyperparameter optimization with Optuna and MLflow nested runs
#
#     uv run python labs/week_06/day_029_optuna_mlflow.py
#     uv run mlflow ui --backend-store-uri sqlite:///labs/week_06/output/mlflow.db --port 18201
#
# Takes about 2-3 minutes on a laptop CPU (two studies of 20 trials).

# %%
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow

from labs.week_05.compare import set_threads
from labs.week_05.tabular import make_tabular_data
from labs.week_06.hpo import default_tracking_uri, run_hpo

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
set_threads(4)
(OUT / "mlflow.db").unlink(missing_ok=True)
uri = default_tracking_uri(OUT)
d = make_tabular_data(engineered=True)

# %% [markdown]
# ## Step 1 — Two studies: TPE (Bayesian-style) vs random search, same budget

# %%
results = {}
for sampler in ("tpe", "random"):
    results[sampler] = run_hpo(d, n_trials=20, epochs=12, sampler=sampler, tracking_uri=uri)
    r = results[sampler]
    print(f"{sampler:<7} best val loss {r.best_val_loss:.4f}  complete {r.n_complete}  pruned {r.n_pruned}  "
          f"val AUC {r.val_auc:.4f}  test AUC {r.test_auc:.4f}  ({r.seconds:.0f}s)")
    print("        best params:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.best_params.items()})

fig, ax = plt.subplots(figsize=(6, 3.6))
for name, r in results.items():
    ax.plot(r.best_so_far, label=name)
ax.set(xlabel="trial", ylabel="best validation loss so far", title="TPE vs random search")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day_029_search.png", dpi=110)

# %% [markdown]
# ## Step 2 — Look at the MLflow run tree

# %%
mlflow.set_tracking_uri(uri)
exp = mlflow.get_experiment_by_name("day-29-hpo")
runs = mlflow.search_runs([exp.experiment_id], output_format="pandas")
parents = runs[runs["tags.mlflow.parentRunId"].isna()]
children = runs[runs["tags.mlflow.parentRunId"].notna()]
print(f"\nexperiment 'day-29-hpo': {len(parents)} parent runs, {len(children)} nested trial runs")
for _, p in parents.iterrows():
    kids = children[children["tags.mlflow.parentRunId"] == p["run_id"]]
    states = kids["tags.optuna.state"].value_counts().to_dict()
    print(f"  {p['tags.mlflow.runName']:<12} test_auc={p['metrics.test_auc']:.4f}  children={len(kids)} {states}")
best_child = children.sort_values("metrics.best_val_loss").iloc[0]
print("best single trial run:", best_child["tags.mlflow.runName"], f"val loss {best_child['metrics.best_val_loss']:.4f}")

# %% [markdown]
# ## Step 3 — Compare with the untuned baseline from Day 24
# The Day 24 MLP (32 hidden units, Adam 1e-3) scored about 0.7214 test AUC on the same features.
