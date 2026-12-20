# %% [markdown]
# # Day 96 — Build an offline eval harness for your fine-tuned model
#
#     uv run python labs/week_20/day_096_offline_harness.py      # run from the repository root
#
# `harness.py` is the reusable part (tested in `test_harness.py` with fake models). This script
# uses it the way a team would:
# 1. Load the frozen eval set with slice tags and fingerprint it.
# 2. Run four candidates through cached predictors: the Day 84 adapter (triage-v1), the Day 86
#    DPO adapter, the quick Day 85 adapter (r=4, 10 steps) and the Day 90 TF-IDF bot.
# 3. Rerun to show the cache: the second pass costs no model calls.
# 4. Compare each candidate with the current release (triage-v1) and apply the release gate.
# 5. Save results as JSON for Days 97–100.
#
# About 5 minutes on our shared reference host (12 if the Day 85 adapter has to be trained).

# %%
import json
import time
from pathlib import Path

from labs.week_17.dataprep import load_clean_splits
from labs.week_17.finetune import FinetuneConfig, ensure_adapter
from labs.week_17.triage import set_threads
from labs.week_18.triage_bot import train_bot
from labs.week_20.harness import (
    CachedPredictor,
    GateConfig,
    adapter_predictor,
    bot_predictor,
    compare,
    confusion,
    dataset_hash,
    gate,
    items_from_rows,
    markdown_report,
    run,
    summary_line,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
CACHE, RESULTS = OUT / "cache", OUT / "results"
set_threads()

# %% [markdown]
# ## 1. The frozen eval set, with slices
#
# Every item carries tags: its true label, whether its template was held out of training,
# whether a human would find it ambiguous, and its body length. The dataset hash goes into every
# result, so two results can only be compared if they were scored on the same items.

# %%
splits = load_clean_splits()
items = items_from_rows(splits["eval"].to_dict("records"))
print(f"{len(items)} eval items, dataset hash {dataset_hash(items)}")
tags: dict[str, int] = {}
for it in items:
    for t in it.slices:
        tags[t] = tags.get(t, 0) + 1
print("slice sizes:", dict(sorted(tags.items())))

# %% [markdown]
# ## 2. Four candidates, cached
#
# A predictor's id includes a hash of its weights, so retraining under the same name can't
# reuse stale cached replies. The prompt version is part of every cache key.

# %%
train = splits["train"]
bot = train_bot(list(train["title"]), list(train["body"]), list(train["label"]), list(train["priority"]))
dpo_dir = HERE.parent / "week_18" / "output" / "adapters" / "triage-dpo"
if not (dpo_dir / "adapter_config.json").exists():
    raise SystemExit("Run labs/week_18/day_086_dpo.py first (it saves the triage-dpo adapter).")
candidates = {
    "triage-v1": adapter_predictor(ensure_adapter("triage-v1", FinetuneConfig())),
    "triage-dpo": adapter_predictor(dpo_dir),
    "triage-r4-10steps": adapter_predictor(
        ensure_adapter("triage-r4-10steps", FinetuneConfig(r=4, lora_alpha=8, max_steps=10, n_train=80))),
    "tfidf-bot": bot_predictor(bot),
}
cached = {name: CachedPredictor(p, CACHE) for name, p in candidates.items()}

results = {}
for name, pred in cached.items():
    t0 = time.time()
    results[name] = run(pred, items)
    print(f"{summary_line(results[name])}   ({time.time() - t0:5.1f} s, cache hits {pred.hits}, misses {pred.misses})")

# %% [markdown]
# ## 3. Run it again: the cache pays for itself
#
# Fresh `CachedPredictor` objects reload the cache file, as a new CI job would.

# %%
t0 = time.time()
for name, p in candidates.items():
    again = CachedPredictor(p, CACHE)
    res = run(again, items)
    assert res.rows["reply"].tolist() == results[name].rows["reply"].tolist()
    print(f"{name:20s} rerun: hits {again.hits}, misses {again.misses}")
print(f"all four reruns: {time.time() - t0:.1f} s")

# %% [markdown]
# ## 4. Read the results, not just the headline
#
# Accuracy by slice for the current release, and its confusion matrix.

# %%
v1 = results["triage-v1"]
print(v1.slice_table().round(3).to_string())
print("\nconfusion (rows = truth, columns = prediction):")
print(confusion(v1).to_string())

# %% [markdown]
# ## 5. Gate each candidate against the release
#
# Non-inferiority: a candidate passes if the *lower* end of the paired 95% interval for its
# accuracy difference is above -0.05; no slice of 15+ items shows a significant drop of more than
# 0.10; every reply is a valid label and none leaks PII.

# %%
cfg = GateConfig()
decisions = {}
for name in ("triage-dpo", "triage-r4-10steps", "tfidf-bot"):
    cmp = compare(v1, results[name])
    decisions[name] = gate(cmp, results[name], cfg)
    d = decisions[name]
    print(f"\n{name}: {'PASS' if d.passed else 'FAIL'}  diff {cmp['diff']:+.3f} "
          f"CI [{cmp['ci95'][0]:+.3f}, {cmp['ci95'][1]:+.3f}]  only-v1-right {cmp['only_base_right']}, "
          f"only-candidate-right {cmp['only_cand_right']}, McNemar p {cmp['mcnemar_p']:.2g}")
    for reason in d.reasons:
        print("   blocked by:", reason)
    if name == "tfidf-bot":
        report = markdown_report(cmp, d, v1, results[name])

# %% [markdown]
# ## 6. Save everything for the rest of the week

# %%
for name, res in results.items():
    res.to_json(RESULTS / f"{name}.json")
(OUT / "gate-report-tfidf.md").write_text(report)
(OUT / "decisions.json").write_text(json.dumps({k: {"passed": d.passed, "reasons": d.reasons}
                                                for k, d in decisions.items()}, indent=2))
print(report)
print(f"results in {RESULTS}")
