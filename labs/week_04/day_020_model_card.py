# %% [markdown]
# # Day 20 — Evidence for the model card
#
# A model card is only as good as its numbers. This script pulls the current `champion` from
# the registry and computes everything section 7 ("Quantitative analyses") of the card needs:
#
# 1. overall metrics on the held-out test split
# 2. the same metrics per slice (runner OS, branch type) at the *same* threshold
# 3. metrics on next year's drifted data (`load_ci_runs(drifted=True)`)
#
# It then fills `model_card_template.md` and writes `output/model_card_generated.md`.
# Run `day_016_mlflow_tracking.py` and `day_017_model_registry.py` first.

# %%
import datetime as dt
import hashlib

import mlflow
import pandas as pd
from mlflow import MlflowClient

from labs.common.data import DATA_DIR, load_ci_runs
from labs.week_04.pipeline import DEFAULT_COST_FN, evaluate, features_and_target
from labs.week_04.tracking import MODEL_NAME, OUTPUT_DIR, configure_tracking, load_splits

HERE = OUTPUT_DIR.parent
COLUMNS = ["n", "base_rate", "roc_auc", "pr_auc", "brier", "precision", "recall", "cost_per_run"]

configure_tracking()
client = MlflowClient()
champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
uri = f"models:/{MODEL_NAME}@champion"
model = mlflow.pyfunc.load_model(uri)
threshold = float(champion.tags["threshold"])
run = client.get_run(champion.run_id)
print(f"champion = v{champion.version} ({run.info.run_name}), threshold {threshold}")


def score(df: pd.DataFrame) -> dict[str, float]:
    X, y = features_and_target(df)
    m = evaluate(y, model.predict(X)[:, 1], threshold=threshold)
    return {"n": len(df), **m}


def table(rows: dict[str, dict[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows).T[COLUMNS].astype({"n": int}).round(3)


# %% [markdown]
# ## 1. Overall, on the untouched test split

# %%
test = load_splits().test
overall = table({"test (2026-10-17 → 12-31)": score(test)})
print(overall.to_string())

# %% [markdown]
# ## 2. Slices: does the model work equally well for everyone it is used on?
#
# Slices with few rows have wide error bars — always print `n` next to a slice metric.

# %%
slices = {}
for col in ["runner_os", "branch_type"]:
    for value, part in test.groupby(col):
        if part["failed"].nunique() == 2:
            slices[f"{col}={value}"] = score(part)
slice_df = table(slices)
print(slice_df.to_string())

# %% [markdown]
# ## 3. Next year: the same model on drifted data
#
# The 2027 data has more Windows and Dependabot runs, bigger changes and a higher failure rate.

# %%
drifted = load_ci_runs(drifted=True)
drift_df = table({"test split, 2026": score(test), "all runs, 2027 (drifted)": score(drifted)})
print(drift_df.to_string())

# %% [markdown]
# ## 4. Fill the template

# %%
model_type = run.data.params.get("model", "?")
params = ", ".join(f"{k}={v}" for k, v in sorted(run.data.params.items()) if k not in {"model", "seed"})
data_md5 = hashlib.md5((DATA_DIR / "ci_runs.csv").read_bytes()).hexdigest()
fields = {
    "model_name": MODEL_NAME,
    "alias": "champion",
    "model_uri": uri,
    "date": dt.date.today().isoformat(),
    "model_version": champion.version,
    "run_id": champion.run_id,
    "model_type": f"scikit-learn Pipeline ending in `{model_type}` ({params})",
    "threshold": f"{threshold:.2f}",
    "cost_fn": f"{DEFAULT_COST_FN:g}",
    "eval_data": f"last 20% of 2026 by time: {len(test):,} runs, failure rate "
                 f"{test['failed'].mean():.1%}",
    "training_data": f"first 80% of 2026 by time (trained on: {champion.tags.get('trained_on')}).",
    "metrics_table": overall.to_markdown(),
    "slice_table": slice_df.to_markdown(),
    "drift_table": drift_df.to_markdown(),
    "data_md5": data_md5,
}
card = (HERE / "model_card_template.md").read_text()
for key, value in fields.items():
    card = card.replace("{{" + key + "}}", str(value))
out = OUTPUT_DIR / "model_card_generated.md"
out.write_text(card)
print(f"wrote {out.relative_to(HERE.parent.parent)}; remaining TODOs: {card.count('TODO')}")
