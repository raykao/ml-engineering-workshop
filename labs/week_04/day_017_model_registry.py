# %% [markdown]
# # Day 17 — MLflow Models and the Model Registry
#
# 1. Register the best Day 16 model and give it the `champion` alias.
# 2. Look inside the MLflow Model (MLmodel file, signature, requirements).
# 3. Load it *by alias* and predict; watch the signature reject bad input.
# 4. Train two challengers, compare each against the champion on the untouched test split,
#    and promote only the one that passes the gate.
#
# Serving over REST is in `serve_champion.sh` (run it after this script).

# %%
import shutil

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import average_precision_score

from labs.week_04.gate import all_passed, bootstrap_delta, compare, render_markdown
from labs.week_04.pipeline import build_pipeline, evaluate, features_and_target
from labs.week_04.tracking import (
    MODEL_NAME,
    OUTPUT_DIR,
    best_run,
    configure_tracking,
    get_or_create_experiment,
    load_splits,
    log_fitted_model,
    run_sweep,
)

configure_tracking()
exp_id = get_or_create_experiment()
client = MlflowClient()
splits = load_splits()
X_test, y_test = features_and_target(splits.test)


def version_by_alias(alias: str):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    except MlflowException:
        return None


def parse_params(params: dict[str, str]) -> tuple[str, dict]:
    """MLflow stores params as strings; turn them back into the kwargs build_pipeline wants."""
    out = {}
    for k, v in params.items():
        if k in ("model", "n_train"):
            continue
        out[k] = int(v) if v.lstrip("-").isdigit() else float(v)
    return params["model"], out


# %% [markdown]
# ## 1. Register the best sweep model as version 1 and alias it `champion`

# %%
best = best_run(exp_id, filter_string="tags.sweep = 'day16'")
if best is None:
    print("No Day 16 sweep found in this tracking store; running it now...")
    run_sweep(splits)
    best = best_run(exp_id, filter_string="tags.sweep = 'day16'")

champion = version_by_alias("champion")
if champion is None:
    logged = mlflow.search_logged_models(
        experiment_ids=[exp_id], filter_string=f"source_run_id = '{best['run_id']}'",
        output_format="list",
    )[0]
    mv = mlflow.register_model(
        logged.model_uri, MODEL_NAME,
        tags={"threshold": f"{best['metrics.val_threshold']:.2f}", "selected_on": "val_pr_auc",
              "trained_on": "train"},
    )
    client.update_registered_model(
        MODEL_NAME, description="Predicts whether a GitHub Actions run will fail (Month 1)."
    )
    client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
    champion = version_by_alias("champion")
    print(f"registered {MODEL_NAME} v{mv.version} from run {best['tags.mlflow.runName']}")
else:
    print(f"{MODEL_NAME} already has a champion (v{champion.version}); not re-registering")

print(f"champion -> version {champion.version}, source {champion.source}, "
      f"threshold tag {champion.tags['threshold']}")

# %% [markdown]
# ## 2. What is actually in an MLflow Model?

# %%
local_dir = OUTPUT_DIR / "champion_model"
shutil.rmtree(local_dir, ignore_errors=True)
path = mlflow.artifacts.download_artifacts(
    artifact_uri=f"models:/{MODEL_NAME}@champion", dst_path=str(local_dir)
)
print(sorted(p.name for p in local_dir.iterdir()))
mlmodel = (local_dir / "MLmodel").read_text().splitlines()
print("\n".join(line for line in mlmodel if line.split(":")[0].strip() in
                {"flavors", "python_function", "sklearn", "loader_module", "predict_fn",
                 "serialization_format", "sklearn_version", "mlflow_version", "model_id"}))
print("requirements.txt:", (local_dir / "requirements.txt").read_text().split())

# %% [markdown]
# ## 3. Load by alias and predict
# Consumers never hard-code a version: `models:/<name>@champion` resolves at load time.

# %%
model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
print("input schema columns:", model.metadata.get_input_schema().input_names()[:5], "...")
proba = model.predict(X_test.head(5))
threshold = float(champion.tags["threshold"])
print(pd.DataFrame({"p_fail": proba[:, 1].round(3), "flag": proba[:, 1] >= threshold,
                    "actual": y_test.head(5).to_numpy()}))

# %% [markdown]
# The signature is enforced at predict time: missing columns or un-coercible types fail loudly,
# exactly like a schema-validated API.

# %%
bad_inputs = {
    "missing column": X_test.head(2).drop(columns=["runner_os"]),
    "wrong type": X_test.head(2).assign(lines_added="lots"),
}
for label, bad in bad_inputs.items():
    try:
        model.predict(bad)
        print(f"{label}: accepted (!)")
    except MlflowException as e:
        print(f"{label}: rejected -> {str(e).split('Error: ')[-1][:120]}")

# %% [markdown]
# ## 4. Champion vs challengers on the untouched test split

# %%
p_champion = model.predict(X_test)[:, 1]
champion_metrics = evaluate(y_test, p_champion, threshold=threshold)
print("champion test metrics:", {k: round(v, 4) for k, v in champion_metrics.items()})

champ_family, champ_params = parse_params(mlflow.get_run(champion.run_id).data.params)
X_train, y_train = features_and_target(splits.train)
X_val, y_val = features_and_target(splits.val)
X_trval, y_trval = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])

hgb_params = {"learning_rate": 0.05, "max_iter": 200, "max_depth": 3}
hgb = build_pipeline("hgb", **hgb_params).fit(X_train, y_train)
hgb_threshold = evaluate(y_val, hgb.predict_proba(X_val)[:, 1])["threshold"]

challengers = [
    # A different model family, trained on the same data as the champion.
    ("hgb-depth3", "hgb", hgb_params, hgb, hgb_threshold, "train"),
    # The champion's recipe refreshed on more recent data (train + val). No val left to tune a
    # threshold on, so it inherits the champion's.
    ("champion-refresh", champ_family, champ_params,
     build_pipeline(champ_family, **champ_params).fit(X_trval, y_trval), threshold, "train+val"),
]

for name, family, params, pipe, thr, trained_on in challengers:
    p = pipe.predict_proba(X_test)[:, 1]
    metrics = evaluate(y_test, p, threshold=thr)
    _, model_id = log_fitted_model(
        pipe, family, params, X_test, {f"test_{k}": v for k, v in metrics.items()},
        run_name=name, tags={"sweep": "day17-challenger"},
    )
    mv = mlflow.register_model(
        f"models:/{model_id}", MODEL_NAME,
        tags={"threshold": f"{thr:.2f}", "trained_on": trained_on},
    )
    client.set_registered_model_alias(MODEL_NAME, "challenger", mv.version)

    rows = compare(metrics, champion_metrics)
    print()
    print(render_markdown(rows, title=f"{name} (v{mv.version}) vs champion v{champion.version}",
                          reference_name="champion"))
    d, lo, hi = bootstrap_delta(y_test, p_champion, p, average_precision_score)
    print(f"PR-AUC delta {d:+.4f}, 95% bootstrap CI [{lo:+.4f}, {hi:+.4f}]")

    if all_passed(rows):
        client.set_registered_model_alias(MODEL_NAME, "previous", champion.version)
        client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
        client.set_model_version_tag(MODEL_NAME, mv.version, "gate", "passed")
        print(f"PROMOTED v{mv.version} to champion; v{champion.version} kept as 'previous'")
        champion, champion_metrics, p_champion = version_by_alias("champion"), metrics, p
    else:
        client.set_model_version_tag(MODEL_NAME, mv.version, "gate", "failed")
        print(f"REJECTED v{mv.version}; champion stays v{champion.version}")
    client.delete_registered_model_alias(MODEL_NAME, "challenger")

# %% [markdown]
# ## 5. Final registry state

# %%
rm = client.get_registered_model(MODEL_NAME)
print("aliases:", dict(sorted(rm.aliases.items())))
for v in sorted(client.search_model_versions(f"name = '{MODEL_NAME}'"), key=lambda v: int(v.version)):
    print(f"  v{v.version}: trained_on={v.tags.get('trained_on')} gate={v.tags.get('gate', '-')}")

rollback_uri = f"models:/{MODEL_NAME}@previous"
print("rollback is one alias move away:", rollback_uri if "previous" in rm.aliases else "n/a")
