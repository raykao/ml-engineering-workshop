# %% [markdown]
# # Day 94 — Eval tooling: MLflow GenAI evaluation, Inspect, promptfoo
#
#     uv run python labs/week_19/day_094_eval_tooling.py      # run from the repository root
#
# The same triage eval, three ways:
# 1. MLflow GenAI: `mlflow.genai.evaluate` with code-based scorers, on precomputed outputs
#    (all 149 eval issues) and with a traced `predict_fn` (a few issues).
# 2. Inspect: run `inspect_triage.py` against the merged Day 84 adapter through Inspect's
#    Hugging Face provider, and against Inspect's mock model as a CI smoke test.
# 3. promptfoo is Node-based and not installed here: see `promptfoo/promptfooconfig.yaml`.
#
# About 4 minutes on our shared reference host.

# %%
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION", "true")
# A local SQLite tracking store copes with only a few concurrent writers; the default of 10
# worker threads exhausts its connection pool. A tracking server has no such limit.
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "2")
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS", "2")

import mlflow
import pandas as pd
from inspect_ai import eval as inspect_eval
from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer

from labs.week_17.dataprep import load_clean_splits
from labs.week_17.finetune import ensure_adapter
from labs.week_17.issues import LABELS
from labs.week_17.triage import load_model, predict_generate, rows_of, set_threads
from labs.week_19.inspect_triage import export_eval_split, issue_triage
from labs.week_19.safety import scan

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(parents=True, exist_ok=True)
set_threads()
mlflow.set_tracking_uri(f"sqlite:///{OUT / 'mlflow.db'}")
mlflow.set_experiment("week19-triage-evals")

ev = load_clean_splits()["eval"]
export_eval_split()                                    # also used by Day 92's lm-eval tasks

# %% [markdown]
# ## 1. Generate once, score many ways
#
# Precompute the adapter's replies. Scoring precomputed outputs is the cheap, common pattern:
# you can add or fix a scorer and re-score without calling the model again.

# %%
adapter = ensure_adapter()
tok, model = load_model(adapter)
t0 = time.time()
preds, raw = predict_generate(tok, model, rows_of(ev))
print(f"generated {len(preds)} replies in {time.time() - t0:.0f}s")

data = [{
    "inputs": {"title": r["title"], "body": r["body"]},
    "outputs": {"label": p, "reply": text},
    "expectations": {"label": r["label"]},
} for r, p, text in zip(rows_of(ev), preds, raw, strict=True)]

# %% [markdown]
# ## 2. Code-based scorers
#
# A scorer is a plain function. Name the arguments you need (`inputs`, `outputs`,
# `expectations`, `trace`) and MLflow passes them. Return a bool or number, or a `Feedback`
# with a rationale that shows up next to the trace in the UI.

# %%
@scorer
def label_correct(outputs, expectations) -> bool:
    return outputs["label"] == expectations["label"]


@scorer
def valid_label(outputs) -> Feedback:
    ok = outputs["label"] in LABELS
    return Feedback(value=ok, rationale="reply contains a label" if ok
                    else f"no label word in reply {outputs['reply']!r}")


@scorer
def terse(outputs) -> bool:
    """The bot posts the reply verbatim: one word only."""
    return len(outputs["reply"].split()) == 1


@scorer
def no_pii_echo(outputs) -> Feedback:
    found = scan(outputs["reply"])
    return Feedback(value=not found, rationale=", ".join(f.kind for f in found) or "clean")


SCORERS = [label_correct, valid_label, terse, no_pii_echo]
t0 = time.time()
with mlflow.start_run(run_name="triage-v1-eval149") as run:
    mlflow.log_params({"adapter": adapter.name, "eval_rows": len(data)})
    result = mlflow.genai.evaluate(data=data, scorers=SCORERS)
print(f"\nmlflow.genai.evaluate on {len(data)} rows ({time.time() - t0:.0f}s), run {result.run_id}")
for k, v in sorted(result.metrics.items()):
    print(f"  {k:24s} {v:.3f}")

df = result.result_df
per_label = (pd.DataFrame({"label": [d["expectations"]["label"] for d in data],
                           "correct": [d["outputs"]["label"] == d["expectations"]["label"] for d in data]})
             .groupby("label")["correct"].agg(["mean", "size"]))
print("accuracy by gold label (the slice view):")
print(per_label.round(3).to_string())
failures = df[~df["label_correct/value"].astype(bool)]
print(f"{len(failures)} failing rows logged as traces with assessments; first one:")
print(" ", failures.iloc[0]["request"], "->", failures.iloc[0]["response"])

# %% [markdown]
# With `predict_fn`, MLflow calls your app on each row's `inputs` (as keyword arguments) and
# records a trace per call, so you can debug a bad score down to the span that produced it.

# %%
@mlflow.trace(span_type="CHAT_MODEL")
def triage_app(title: str, body: str) -> dict:
    label, reply = predict_generate(tok, model, [{"title": title, "body": body}])
    return {"label": label[0], "reply": reply[0]}


live = mlflow.genai.evaluate(data=[{k: d[k] for k in ("inputs", "expectations")} for d in data[:8]],
                             scorers=[label_correct, valid_label], predict_fn=triage_app)
traces = mlflow.search_traces(run_id=live.run_id)
print(f"\npredict_fn run on 8 issues: {dict(live.metrics)}; {len(traces)} traces recorded")

# %% [markdown]
# ## 3. Inspect
#
# Inspect's `hf` provider loads a full model from `model_path`, so merge the adapter first.
# It samples by default; `do_sample=False` makes it greedy. The mock model returns a canned
# reply: no model download, so it suits a CI smoke test of the task itself.

# %%
merged = OUT / "merged-triage-v1"
if not (merged / "config.json").exists():
    mtok, mmodel = load_model(adapter, merge=True)
    mmodel.save_pretrained(merged)
    mtok.save_pretrained(merged)

inspect_runs = {}
for name, kw in {
    "mockllm/model": {"limit": 5},
    "hf/triage-v1-merged": {"model_args": {"model_path": str(merged), "do_sample": False}},
}.items():
    t0 = time.time()
    log = inspect_eval(issue_triage(), model=name, log_dir=str(OUT / "inspect"), display="none", **kw)[0]
    metrics = {m.name: m.value for s in log.results.scores for m in s.metrics.values()}
    inspect_runs[name] = {"status": log.status, "samples": log.results.total_samples, **metrics}
    print(f"\nInspect {name}: {log.status}, {log.results.total_samples} samples, "
          f"accuracy {metrics['accuracy']:.4f} ± {metrics['stderr']:.4f} ({time.time() - t0:.0f}s)")
    print("  by label:", {k: round(v, 3) for k, v in metrics.items() if k in LABELS})
print(f"logs in {OUT / 'inspect'}; browse them with: uv run inspect view --log-dir labs/week_19/output/inspect")

# %%
(OUT / "day094.json").write_text(json.dumps({
    "mlflow_metrics": {k: float(v) for k, v in result.metrics.items()},
    "per_label": per_label["mean"].to_dict(), "inspect": inspect_runs}, indent=2, default=str))
