# %% [markdown]
# # Day 99 — Error-analysis loops: slice → label → fix data → retrain
#
#     uv run python labs/week_20/day_099_error_analysis.py                       # one full loop
#     uv run python labs/week_20/day_099_error_analysis.py --variant labels-only  # the smaller fix
#
# 1. Slice: where does triage-v1 fail? Slices, confusion, per-label precision and recall.
# 2. Label: read the failures and give them causes (open coding), then count the causes.
# 3. Find label noise in the training data with cross-validated predictions (confident
#    learning, simplified) and send the flagged rows to a review queue.
# 4. Fix the data and retrain: triage-v2 uses the reviewed labels and all 723 deduplicated
#    training rows (v1 used a 320-row sample), one epoch. `--variant labels-only` keeps v1's
#    320 rows and 30 steps and only fixes the labels.
# 5. Gate v2 against v1 on the eval split, decide what to do with a failing slice, and confirm
#    on the untouched test split.
#
# Needs Day 96's results (`output/results/triage-v1.json`). About 13 minutes on our shared
# reference host, 10 of them training (labels-only: about 6 minutes). Reruns skip training.

# %%
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from labs.week_17.dataprep import load_clean_splits
from labs.week_17.finetune import FinetuneConfig, clean_train, ensure_adapter
from labs.week_17.issues import LABELS
from labs.week_17.triage import set_threads
from labs.week_20.harness import (
    CachedPredictor,
    EvalResult,
    GateConfig,
    adapter_predictor,
    compare,
    confusion,
    gate,
    items_from_rows,
    markdown_report,
    run,
    summary_line,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
CACHE, RESULTS = OUT / "cache", OUT / "results"
if not (RESULTS / "triage-v1.json").exists():
    raise SystemExit("Run labs/week_20/day_096_offline_harness.py first.")
parser = argparse.ArgumentParser()
parser.add_argument("--variant", choices=["full", "labels-only"], default="full")
args = parser.parse_args(sys.argv[1:] if "ipykernel" not in sys.modules else [])
set_threads()
splits = load_clean_splits()
v1 = EvalResult.from_json(RESULTS / "triage-v1.json")


def per_label(res: EvalResult) -> pd.DataFrame:
    """Recall (of the true label) and precision (of the predicted label), per label."""
    r = res.rows
    rows = []
    for lab in LABELS:
        tp = int(((r["label"] == lab) & (r["pred"] == lab)).sum())
        rows.append({"label": lab, "support": int((r["label"] == lab).sum()),
                     "predicted": int((r["pred"] == lab).sum()),
                     "recall": tp / max(1, (r["label"] == lab).sum()),
                     "precision": tp / max(1, (r["pred"] == lab).sum())})
    return pd.DataFrame(rows).set_index("label").round(3)


# %% [markdown]
# ## 1. Slice: where does v1 fail?
#
# Day 96 already saved v1's per-item results with slice tags. Accuracy per slice says *where*;
# the confusion matrix and per-label precision say *how*.

# %%
print(summary_line(v1))
print(v1.slice_table().to_string(), "\n")
print(confusion(v1).to_string(), "\n")
print(per_label(v1).to_string())

# %% [markdown]
# ## 2. Label the failures
#
# Read every error (35 of them) and write down what went wrong, in your own words (open coding).
# Reading the reference run's errors suggested three things to count: which confusion it is,
# whether the issue's phrasing (template) was held out of training, and whether the body has the
# filler sentences reporters add to bug reports ("It happens roughly 1 in 86 times", "We pinned
# the version"). Do the reading yourself before you trust these counts.

# %%
ev = splits["eval"].assign(issue_id=lambda d: d["issue_id"].astype(str)).set_index("issue_id")
FILLER = ("happens roughly", "pinned the version", "noticed it on", "Request ID", "Tested on main")


def has_filler(issue_id: str) -> bool:
    return any(f in ev.loc[issue_id, "body"] for f in FILLER)


errors = v1.rows[~v1.rows["label_correct"]].copy()
errors["confusion"] = errors["label"] + " -> " + errors["pred"]
errors["unseen_template"] = errors["slices"].map(lambda s: "template=unseen" in s)
errors["bug_like_filler"] = errors["id"].map(has_filler)
print(errors.groupby("confusion").agg(n=("id", "size"), unseen_template=("unseen_template", "sum"),
                                      bug_like_filler=("bug_like_filler", "sum"))
      .sort_values("n", ascending=False).to_string(), "\n")
for _, e in errors.groupby("confusion").head(1).iterrows():
    it = ev.loc[e["id"]]
    print(f"[{e['confusion']}] {it['title']!r}\n    ...{it['body'][-110:]!r}")

# A pattern from reading errors is a hypothesis about a slice. Test it on all items, not just errors.
docs = v1.rows[v1.rows["label"] == "docs"].assign(filler=lambda d: d["id"].map(has_filler))
for flag, g in docs.groupby("filler"):
    print(f"docs issues {'with' if flag else 'without'} bug-like filler: accuracy {g['label_correct'].mean():.3f} (n={len(g)})")

# %% [markdown]
# ## 3. Is the training data part of the problem? Look for label noise
#
# Cross-validated predictions: train a cheap TF-IDF classifier on 4/5 of the training rows,
# predict the other 1/5, rotate. A row whose given label disagrees with a confident out-of-fold
# prediction is a candidate label error (Northcutt et al.'s confident learning, simplified).
# Flagged rows go to a human review queue; nothing is relabelled automatically.

# %%
train = clean_train(splits["train"])
y = train["label"].to_numpy()
pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(max_iter=2000))
proba = cross_val_predict(pipe, train["text"].tolist(), y, method="predict_proba",
                          cv=StratifiedKFold(5, shuffle=True, random_state=0))
classes = np.array(sorted(set(y)))
y_idx = np.searchsorted(classes, y)
given_conf = proba[np.arange(len(y)), y_idx]
# Confident-learning threshold: a row "confidently" belongs to class k if its predicted
# probability for k is at least the average self-confidence of rows labelled k.
thresholds = np.array([given_conf[y_idx == k].mean() for k in range(len(classes))])
above = proba >= thresholds
confident_other = above.any(1) & (np.where(above, proba, -1).argmax(1) != y_idx)
disagree = proba.argmax(1) != y_idx
print(f"{len(train)} training rows after dedup; out-of-fold argmax disagrees with the given label on "
      f"{disagree.sum()}, confidently on {confident_other.sum()}")

# The review queue: highest-disagreement first. Our "reviewer" is the generator's hidden clean
# label, standing in for a maintainer reading each issue.
queue = train[disagree].assign(suggested=classes[proba[disagree].argmax(1)],
                               given_conf=given_conf[disagree]).sort_values("given_conf")
queue["reviewed"] = queue["_clean_label"]
real = queue["reviewed"] != queue["label"]
print(f"review queue: {len(queue)} rows; reviewer changed {real.sum()} labels, kept {(~real).sum()}")
print(f"label errors in train (hidden truth): {(train['label'] != train['_clean_label']).sum()}; "
      f"found by the queue: {real.sum()}; the 'confident' rule alone would have found "
      f"{(confident_other & (train['label'] != train['_clean_label']).to_numpy()).sum()}")
print("changes:", dict(Counter(zip(queue.loc[real, "label"], queue.loc[real, "reviewed"], strict=True)).most_common(6)))
print(queue[["title", "label", "suggested", "reviewed"]].head(5).to_string(index=False))

fixed = train.copy()
fixed.loc[queue.index, "label"] = queue["reviewed"]
OUT.mkdir(parents=True, exist_ok=True)
queue[["issue_id", "label", "suggested", "reviewed", "given_conf"]].rename(columns={"label": "was"}).to_json(
    OUT / "label_fixes.jsonl", orient="records", lines=True)

# %% [markdown]
# ## 4. Fix the data and retrain
#
# The label mix of v1's 320-row sample is also worth a look: it is what the model learned its
# priors from. v2 trains on every deduplicated row, with the reviewed labels, for one epoch.

# %%
v1_rows = train.sample(n=320, random_state=FinetuneConfig().seed)
print("label mix, v1's 320-row sample:", v1_rows["label"].value_counts().to_dict())
print("label mix, eval split:         ", splits["eval"]["label"].value_counts().to_dict())
if args.variant == "full":
    name, data, cfg = "triage-v2", fixed, FinetuneConfig(n_train=None, max_steps=90)
else:
    name, data, cfg = "triage-v2-labels-only", fixed.loc[v1_rows.index], FinetuneConfig(n_train=None)
print(f"{name}: {len(data)} rows, {cfg.max_steps} steps x batch {cfg.batch_size} = "
      f"{cfg.max_steps * cfg.batch_size / len(data):.2f} epochs")
adapter = ensure_adapter(name, cfg, train_df=data)
print("train summary:", {k: v for k, v in json.loads((adapter / "train_summary.json").read_text()).items()
                         if k in ("n_train_examples", "train_seconds")})

# %% [markdown]
# ## 5. Gate v2 against v1, then confirm on test
#
# We chose this fix by looking at eval errors, so eval is no longer a clean judge of it: confirm
# on the test split, which nobody has looked at.

# %%
eval_items = items_from_rows(splits["eval"].to_dict("records"))
v2_pred = CachedPredictor(adapter_predictor(adapter, name=name), CACHE)
v2 = run(v2_pred, eval_items)
v2.to_json(RESULTS / f"{name}.json")
print(summary_line(v1))
print(summary_line(v2))
print(confusion(v2).to_string(), "\n")
print(pd.concat({"v1": per_label(v1), "v2": per_label(v2)}, axis=1).to_string(), "\n")
v2_errors = v2.rows[~v2.rows["label_correct"]]
print("v2's remaining errors by template:", ev.loc[v2_errors["id"], "template_id"].value_counts().to_dict())

cmp = compare(v1, v2)
decision = gate(cmp, v2, GateConfig())
print("gate on eval:", "PASS" if decision.passed else "FAIL")
for r in decision.reasons:
    print("  blocked by:", r)

# %% [markdown]
# A slice failed? Look at *why* before anything else. v1's perfect feature recall came from
# labelling 62 of 149 issues "feature" (precision 0.55), and every one of v2's errors is the same
# unseen phrasing ("Would love to ..."). Shipping v2 anyway is a judgement a person makes and
# signs: a waiver with a reason and a follow-up, printed in every report. `gate()` refuses a
# waiver for a slice that isn't failing, so waivers can't quietly outlive their reason.

# %%
FEATURE_WAIVER = ("v1's feature recall came from over-predicting feature (precision 0.55, v2 1.00); "
                  "v2 misses the unseen 'Would love to ...' phrasing. Accepted by the triage owner; "
                  "follow-up: add paraphrased feature requests to train")
failing = {c["name"].removeprefix("slice ") for c in decision.checks
           if not c["passed"] and c["name"].startswith("slice ")}
waivers = {"label=feature": FEATURE_WAIVER} if "label=feature" in failing else {}
print("waivers:", json.dumps(waivers, indent=2))
decision_w = gate(cmp, v2, GateConfig(waivers=waivers))
print("gate on eval with waivers:", "PASS" if decision_w.passed else "FAIL", decision_w.reasons)

test_items = items_from_rows(splits["test"].to_dict("records"))
v1_test = run(CachedPredictor(adapter_predictor(ensure_adapter("triage-v1", FinetuneConfig())), CACHE), test_items)
v2_test = run(v2_pred, test_items)
cmp_t = compare(v1_test, v2_test)
dec_t = gate(cmp_t, v2_test, GateConfig())
test_waivers = {t: w for t, w in waivers.items() if f"slice {t}" in {c["name"] for c in dec_t.checks if not c["passed"]}}
dec_t = gate(cmp_t, v2_test, GateConfig(waivers=test_waivers))
print(f"\ntest split ({len(test_items)} items):")
print(summary_line(v1_test))
print(summary_line(v2_test))
report = markdown_report(cmp_t, dec_t, v1_test, v2_test)
(OUT / f"gate-report-{name}-test.md").write_text(report)
print(report)
