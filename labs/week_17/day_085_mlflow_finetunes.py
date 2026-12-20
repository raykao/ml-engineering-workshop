# %% [markdown]
# # Day 85 — Tracking fine-tunes in MLflow
#
# Reference solution for the Day 85 lab (run Day 84 first: it trains and caches the triage-v1
# adapter and writes output/metrics/day084.json):
#
#     uv run python labs/week_17/day_085_mlflow_finetunes.py
#
# 1. Log the Day 84 fine-tune by hand: params, loss curve, before/after metrics, dataset
#    fingerprints and the adapter files.
# 2. Log it again as an MLflow *model* with the transformers flavour. For a PEFT model MLflow
#    stores only the adapter plus a reference to the base model, and rebuilds it on load.
# 3. A short second fine-tune with report_to="mlflow": the Trainer streams its own logs.
# 4. Compare the runs with mlflow.search_runs.
#
# Everything goes to labs/week_17/output/mlflow.db unless MLFLOW_TRACKING_URI is set.

# %%
import hashlib
import json
import os
from dataclasses import asdict

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow

from labs.week_04.tracking import configure_tracking, get_or_create_experiment
from labs.week_17.dataprep import load_clean_splits
from labs.week_17.finetune import ADAPTERS, FinetuneConfig, ensure_adapter, train_adapter
from labs.week_17.triage import (
    OUT,
    load_model,
    predict_rank,
    rows_of,
    set_threads,
    triage_metrics,
)

EXPERIMENT = "m05-triage-finetunes"


def fingerprint(df) -> str:
    """Short content hash of a dataset split: log it so you know exactly what a run trained on."""
    payload = df[["issue_id", "title", "body", "label"]].to_json(orient="records")
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def flat_params(cfg: dict) -> dict:
    return {k: ",".join(map(str, v)) if isinstance(v, list) else v for k, v in cfg.items()}


set_threads()
print("tracking URI:", configure_tracking(OUT / "mlflow.db"))
get_or_create_experiment(EXPERIMENT, OUT / "mlartifacts")
splits = load_clean_splits()
adapter = ensure_adapter("triage-v1")
summary = json.loads((adapter / "train_summary.json").read_text())
metrics_file = OUT / "metrics" / "day084.json"
if not metrics_file.exists():
    raise SystemExit("run day_084_lora_finetune.py first (it writes output/metrics/day084.json)")
day84 = json.loads(metrics_file.read_text())

# %% [markdown]
# ## 1. Log the Day 84 fine-tune by hand

# %%
print("\n== 1. Log the Day 84 fine-tune by hand ==")
with mlflow.start_run(run_name="triage-v1") as run:
    mlflow.set_tags({"task": "issue-triage", "method": "lora-sft", "trainer": "trl.SFTTrainer",
                     "base_model": summary["config"]["base_model"]})
    mlflow.log_params(flat_params(summary["config"]))
    mlflow.log_params({"trainable_params": summary["trainable_params"],
                       "train_fingerprint": fingerprint(splits["train"]),
                       "eval_fingerprint": fingerprint(splits["eval"])})
    for h in summary["loss_history"]:
        mlflow.log_metric("train_loss", h["loss"], step=h["step"])
    for when in ("before", "after"):
        for mode in ("generate", "rank"):
            for k, v in day84[when][mode].items():
                mlflow.log_metric(f"eval_{mode}_{k}_{when}", v)
    mlflow.log_metric("train_seconds", summary["train_seconds"])
    mlflow.log_artifacts(str(adapter), artifact_path="adapter")
    if (OUT / "day084_loss.png").exists():
        mlflow.log_artifact(str(OUT / "day084_loss.png"))
    run_v1 = run.info.run_id
client = mlflow.MlflowClient()
arts = [a.path for a in client.list_artifacts(run_v1, "adapter")]
print("run", run_v1[:8], "artifacts:", arts)
print("loss history from the tracking store:",
      [(m.step, round(m.value, 3)) for m in client.get_metric_history(run_v1, "train_loss")])

# %% [markdown]
# ## 2. Log the PEFT model with the transformers flavour

# %%
print("\n== 2. Log the PEFT model with the transformers flavour ==")
tok, model = load_model(adapter)
with mlflow.start_run(run_id=run_v1):
    info = mlflow.transformers.log_model(
        transformers_model={"model": model, "tokenizer": tok},
        name="triage-model", task="text-generation",
    )
local = mlflow.artifacts.download_artifacts(info.model_uri)
files = sorted(os.path.relpath(os.path.join(d, f), local) for d, _, fs in os.walk(local) for f in fs)
size_mb = sum(os.path.getsize(os.path.join(local, f)) for f in files) / 1e6
print(f"logged {info.model_uri} -> {size_mb:.1f} MB, files:")
for f in files:
    print("   ", f)
loaded = mlflow.transformers.load_model(info.model_uri, return_type="components")
print("reloaded:", type(loaded["model"]).__name__, "| tokenizer padding side:",
      loaded["tokenizer"].padding_side)
rows = rows_of(splits["eval"].head(32))
_, p_mem = predict_rank(tok, model, rows)
_, p_mlf = predict_rank(loaded["tokenizer"], loaded["model"].eval(), rows)
print(f"max |prob difference| vs the in-memory model on 32 eval issues: {abs(p_mem - p_mlf).max():.1e}")

# %% [markdown]
# ## 3. Let the Trainer log to MLflow

# %%
print("\n== 3. A quick variant with report_to='mlflow' (r=4, 10 steps) ==")
cfg = FinetuneConfig(r=4, lora_alpha=8, max_steps=10, n_train=80, report_to="mlflow")
with mlflow.start_run(run_name="triage-r4-10steps") as run:
    mlflow.log_params({f"cfg_{k}": v for k, v in flat_params(asdict(cfg)).items()})
    quick = train_adapter(splits["train"], ADAPTERS / "triage-r4-10steps", cfg)
    tok4, model4 = load_model(ADAPTERS / "triage-r4-10steps")
    pred4, _ = predict_rank(tok4, model4, rows_of(splits["eval"]))
    m4 = triage_metrics(list(splits["eval"]["label"]), pred4)
    mlflow.log_metrics({"eval_rank_accuracy_after": m4["accuracy"], "eval_rank_macro_f1_after": m4["macro_f1"]})
    run_r4 = run.info.run_id
keys = sorted(client.get_run(run_r4).data.metrics)
print(f"train time {quick['train_seconds']}s; Trainer-logged metric keys: "
      f"{[k for k in keys if not k.startswith('eval_rank')][:8]}")

# %% [markdown]
# ## 4. Compare runs

# %%
print("\n== 4. Compare runs ==")
df = mlflow.search_runs(experiment_names=[EXPERIMENT], order_by=["start_time DESC"], max_results=10)
cols = ["tags.mlflow.runName", "params.r", "params.cfg_r", "params.max_steps", "params.cfg_max_steps",
        "metrics.eval_rank_accuracy_after", "metrics.eval_rank_macro_f1_after"]
print(df[[c for c in cols if c in df.columns]].head(4).to_string(index=False))
