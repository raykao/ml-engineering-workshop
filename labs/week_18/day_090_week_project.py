# %% [markdown]
# # Day 90 — Week project: fine-tune a model for a GitHub task (issue triage)
#
# Reference solution for the Week 18 project:
#
#     uv run python labs/week_18/day_090_week_project.py
#
# The project brief is in the Day 90 session. This script is one honest way to meet it:
#
# 1. Candidates: TF-IDF baseline, the Day 84 SFT adapter, the Day 86 SFT+DPO adapter, Day 87's
#    SLERP merge of the two, the Day 88 JSON adapter with constrained decoding, and Day 88's
#    linear probe on frozen SmolLM2 features (the last two also predict priority).
# 2. Model selection on the eval split only.
# 3. One final measurement on the untouched test split, with bootstrap confidence intervals.
# 4. A release decision against acceptance criteria written *before* looking at test results.
# 5. A dry run of the GitHub automation: the `gh` commands the bot would execute.
# 6. Log the release candidate to MLflow and write a model card.
#
# Needs the adapters from Days 84 and 86 (run day_086_dpo.py first); the Day 88 JSON adapter is
# trained on demand if missing. Timing on our heavily shared reference host: ~25 min. An idle
# laptop is several times faster.

# %%
import json
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline

from labs.week_04.tracking import configure_tracking, get_or_create_experiment
from labs.week_17.dataprep import issue_text, load_clean_splits
from labs.week_17.finetune import FinetuneConfig, ensure_adapter
from labs.week_17.issues import LABELS, PRIORITIES
from labs.week_17.triage import (
    build_prompts,
    load_model,
    predict_rank,
    rows_of,
    set_threads,
    triage_metrics,
)
from labs.week_18.merging import slerp
from labs.week_18.structured import constrained_triage, last_token_features

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
set_threads()
torch.manual_seed(0)
splits = load_clean_splits()
train, ev, test = splits["train"], splits["eval"], splits["test"]
print(f"train {len(train)}  eval {len(ev)}  test {len(test)} (test is touched once, in step 3)")

# %% [markdown]
# ## 0. Acceptance criteria, written before any test-set number exists
#
# A release candidate ships only if, on the test split:
# - label macro-F1 is at least the TF-IDF baseline's minus 0.02 (we accept a small loss only if
#   the candidate adds something the baseline can't, such as priority);
# - every output is valid (100% schema-valid labels: automation can't act on "invalid");
# - priority accuracy beats always predicting the most common priority (if the candidate
#   predicts priority);
# - CPU latency is under 1 s per issue on the reference host.

# %%
CRITERIA = {"max_macro_f1_gap_to_baseline": 0.02, "min_valid_rate": 1.0, "max_seconds_per_issue": 1.0}


def bootstrap_ci(y_true, y_pred, metric: str = "accuracy", n: int = 1000, seed: int = 0):
    """95% percentile bootstrap interval: resample issues with replacement, recompute the metric."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        stats.append(triage_metrics(y_true[idx], y_pred[idx])[metric])
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


# %% [markdown]
# ## 1. Candidates

# %%
tfidf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                      LogisticRegression(max_iter=2000))
tfidf.fit(train.apply(issue_text, axis=1), train["label"])
tfidf_pri = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                          LogisticRegression(max_iter=2000))
tfidf_pri.fit(train.apply(issue_text, axis=1), train["priority"])

adapters = {"sft": ensure_adapter("triage-v1", FinetuneConfig()),
            "json": ensure_adapter("triage-json", FinetuneConfig(fmt="json", max_length=192))}
dpo_dir = OUT / "adapters" / "triage-dpo"
if not (dpo_dir / "adapter_config.json").exists():
    raise SystemExit("Run labs/week_18/day_086_dpo.py first (it saves the triage-dpo adapter).")
adapters["sft+dpo"] = dpo_dir
models = {name: load_model(path) for name, path in adapters.items()}


def slerp_merge(t: float = 0.5):
    """Day 87's best merge: SLERP halfway between the merged SFT and SFT+DPO weights."""
    tok, sft = load_model(adapters["sft"])
    _, dpo = load_model(dpo_dir)
    sft, dpo = sft.merge_and_unload(), dpo.merge_and_unload()
    sd_s, sd_d = sft.state_dict(), dpo.state_dict()
    sft.load_state_dict({k: v if torch.equal(v, sd_d[k]) else slerp(v, sd_d[k], t)
                         for k, v in sd_s.items()})
    return tok, sft.eval()


models["slerp(sft,dpo)"] = slerp_merge()

# Day 88's linear probe: logistic regression on frozen base-model features, trained on all 723
# training issues (the same data TF-IDF gets), one head for label and one for priority.
base_tok, base_model = load_model()


def probe_features(df: pd.DataFrame) -> np.ndarray:
    return last_token_features(base_tok, base_model, build_prompts(base_tok, rows_of(df)))


t0 = time.time()
x_train = probe_features(train)
probe_label = LogisticRegression(max_iter=2000).fit(x_train, train["label"])
probe_priority = LogisticRegression(max_iter=2000).fit(x_train, train["priority"])
print(f"linear probe trained on {len(train)} issues ({time.time() - t0:.0f}s)")


def predict(name: str, df: pd.DataFrame) -> tuple[list[str], list[str] | None, float]:
    """Returns (labels, priorities or None, seconds per issue)."""
    t0 = time.time()
    if name == "tfidf":
        text = df.apply(issue_text, axis=1)
        out = list(tfidf.predict(text)), list(tfidf_pri.predict(text))
    elif name == "probe":
        x = probe_features(df)
        out = list(probe_label.predict(x)), list(probe_priority.predict(x))
    elif name == "json":
        tok, model = models["json"]
        objs = [constrained_triage(tok, model, r) for r in rows_of(df)]
        out = [o.label for o in objs], [o.priority for o in objs]
    else:
        tok, model = models[name]
        out = predict_rank(tok, model, rows_of(df))[0], None
    return *out, (time.time() - t0) / len(df)


# %% [markdown]
# ## 2. Select on the eval split

# %%
def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


selection = {}
for name in ["tfidf", "probe", *models]:
    labels, pri, spi = predict(name, ev)
    m = triage_metrics(ev["label"], labels)
    selection[name] = {**m, "priority_accuracy": None if pri is None else
                       float(np.mean(np.array(pri) == ev["priority"].to_numpy())),
                       "seconds_per_issue": round(spi, 3)}
    print(f"eval  {name:8s} accuracy={m['accuracy']:.3f}  macro-F1={m['macro_f1']:.3f}  "
          f"priority acc={_fmt(selection[name]['priority_accuracy'])}  {spi:.3f}s/issue")

llm = {k: v for k, v in selection.items() if k != "tfidf"}
candidate = max(llm, key=lambda k: (llm[k]["macro_f1"], llm[k]["priority_accuracy"] or 0))
print(f"release candidate (best LLM-based model on eval): {candidate}")

# %% [markdown]
# ## 3. One measurement on the test split

# %%
final = {}
for name in ("tfidf", candidate):
    labels, pri, spi = predict(name, test)
    m = triage_metrics(test["label"], labels)
    final[name] = {
        **m,
        "accuracy_ci95": bootstrap_ci(test["label"], labels, "accuracy"),
        "macro_f1_ci95": bootstrap_ci(test["label"], labels, "macro_f1"),
        "priority_accuracy": None if pri is None else
        float(np.mean(np.array(pri) == test["priority"].to_numpy())),
        "seconds_per_issue": round(spi, 3),
        "labels": labels, "priorities": pri,
    }
    lo, hi = final[name]["macro_f1_ci95"]
    print(f"test  {name:8s} accuracy={m['accuracy']:.3f}  macro-F1={m['macro_f1']:.3f} "
          f"[{lo:.3f}, {hi:.3f}]  priority acc={_fmt(final[name]['priority_accuracy'])}  {spi:.3f}s/issue")

majority_priority = train["priority"].value_counts().idxmax()
majority_acc = float((test["priority"] == majority_priority).mean())
print(f"always-'{majority_priority}' priority accuracy on test: {majority_acc:.3f}")
cm = confusion_matrix(test["label"], final[candidate]["labels"], labels=LABELS)
print(f"{candidate} confusion matrix (rows = gold {LABELS}):\n{cm}")

# %% [markdown]
# ## 4. Release decision

# %%
c, b = final[candidate], final["tfidf"]
checks = {
    "macro_f1_within_gap": c["macro_f1"] >= b["macro_f1"] - CRITERIA["max_macro_f1_gap_to_baseline"],
    "all_outputs_valid": 1 - c["invalid_rate"] >= CRITERIA["min_valid_rate"],
    "priority_beats_majority": c["priority_accuracy"] is None or c["priority_accuracy"] > majority_acc,
    "latency_ok": c["seconds_per_issue"] <= CRITERIA["max_seconds_per_issue"],
}
decision = "ship" if all(checks.values()) else "do not ship"
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")
print(f"decision for {candidate}: {decision.upper()}")

# %% [markdown]
# ## 5. Dry run of the GitHub automation
#
# The bot only *prints* the gh commands. Shipping it means running them from a GitHub Actions
# workflow triggered on `issues: opened` with `issues: write` permission.

# %%
shipped = candidate if decision == "ship" else "tfidf"
for i, row in enumerate(test.head(4).itertuples()):
    label = final[shipped]["labels"][i]
    pri = (final[shipped]["priorities"] or [None] * len(test))[i]
    flags = f"--add-label {label}" + (f" --add-label {pri}" if pri else "")
    print(f"gh issue edit {1000 + i} {flags}   # {row.title[:50]!r} (gold: {row.label}/{row.priority})")

# %% [markdown]
# ## 6. Track the candidate in MLflow and write a model card

# %%
week17_out = Path(__file__).resolve().parents[1] / "week_17" / "output"
configure_tracking(week17_out / "mlflow.db")
get_or_create_experiment("issue-triage-releases", week17_out / "mlartifacts")
summary = {k: {kk: vv for kk, vv in v.items() if kk not in ("labels", "priorities")}
           for k, v in final.items()}
with mlflow.start_run(run_name=f"release-candidate-{candidate}") as run:
    mlflow.set_tags({"task": "issue-triage", "candidate": candidate, "decision": decision,
                     "split": "test"})
    mlflow.log_params({"candidate": candidate, "baseline": "tfidf", **CRITERIA})
    for name, m in summary.items():
        mlflow.log_metrics({f"{name}_test_accuracy": m["accuracy"], f"{name}_test_macro_f1": m["macro_f1"],
                            f"{name}_seconds_per_issue": m["seconds_per_issue"]})
    mlflow.log_dict({"selection_on_eval": selection, "test": summary, "checks": checks}, "report.json")
    if candidate in adapters:
        mlflow.log_artifacts(str(adapters[candidate]), artifact_path="adapter")
    elif candidate == "probe":
        mlflow.sklearn.log_model(probe_label, name="probe_label")
        mlflow.sklearn.log_model(probe_priority, name="probe_priority")
    else:   # a merged model has no adapter: record the recipe that rebuilds it
        mlflow.log_dict({"recipe": "slerp", "t": 0.5, "a": str(adapters["sft"]), "b": str(dpo_dir)},
                        "merge_recipe.json")
print(f"MLflow run {run.info.run_id} in experiment issue-triage-releases")

card = f"""# Model card: issue-triage {candidate} (built on SmolLM2-135M-Instruct)

**Decision:** {decision}. **Shipped for labels:** {shipped}.

## Intended use
Suggest a label ({", ".join(LABELS)}) and priority ({", ".join(PRIORITIES)}) for new GitHub issues
in one repository. A maintainer confirms every label; the bot never closes issues.

## Data
Synthetic issues from `labs/week_17/issues.py` (seed 17), deduplicated and decontaminated (Day 81).
Train {len(train)} issues with ~6% deliberate label noise; selection on eval ({len(ev)}); one
measurement on test ({len(test)}).

## Results on the test split
| Model | Accuracy | Macro-F1 (95% CI) | Priority accuracy | s/issue (CPU) |
| --- | --- | --- | --- | --- |
""" + "\n".join(
    f"| {n} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} [{m['macro_f1_ci95'][0]:.3f}, "
    f"{m['macro_f1_ci95'][1]:.3f}] | {m['priority_accuracy'] if m['priority_accuracy'] is None else round(m['priority_accuracy'], 3)} | "
    f"{m['seconds_per_issue']} |" for n, m in summary.items()) + f"""

Always predicting `{majority_priority}` scores {majority_acc:.3f} priority accuracy.

## Acceptance checks
""" + "\n".join(f"- {'PASS' if v else 'FAIL'}: {k}" for k, v in checks.items()) + """

## Limitations
Synthetic data with only four labels and templated text, so a bag-of-words model is very strong.
A 135M-parameter model fine-tuned for 30 steps on 320 issues on CPU is a teaching artefact, not a
production model. Re-run the cloud recipe (Day 84) with a larger model before drawing conclusions.
"""
(OUT / "model_card.md").write_text(card)
(OUT / "day090.json").write_text(json.dumps({"selection": selection, "test": summary,
                                             "checks": checks, "decision": decision}, indent=2))
print(f"wrote {OUT / 'model_card.md'}")
