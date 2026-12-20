# %% [markdown]
# # Day 97 — Regression-testing LLMs in CI: eval gates, nondeterminism, flakiness, cost control
#
#     uv run python labs/week_20/day_097_regression_ci.py      # run from the repository root
#
# 1. Nondeterminism you can measure on a laptop: the same greedy model, batched differently.
# 2. Sampling noise: the same model at temperature 0.7 with five seeds.
# 3. Flaky gates: simulate three gate designs on a candidate that is exactly as good as the
#    release, and on one that is 5 points worse. Count false alarms and missed regressions.
# 4. Cost control: a stratified smoke tier, the cache, and what each tier buys you.
#
# Needs Day 96's results (`output/results/*.json`). About 9 minutes on our shared reference host.

# %%
import time
from pathlib import Path

import numpy as np
import torch

from labs.week_17.dataprep import load_clean_splits
from labs.week_17.finetune import FinetuneConfig, ensure_adapter
from labs.week_17.triage import (
    build_prompts,
    label_logits,
    load_model,
    parse_label,
    predict_generate,
    set_threads,
)
from labs.week_19.evalstats import items_needed, paired_bootstrap_diff, wilson_ci
from labs.week_20.harness import EvalResult, items_from_rows, stratified_sample

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
RESULTS = OUT / "results"
if not (RESULTS / "triage-v1.json").exists():
    raise SystemExit("Run labs/week_20/day_096_offline_harness.py first.")
set_threads()
ev = load_clean_splits()["eval"]
rows = ev.to_dict("records")
tok, model = load_model(ensure_adapter("triage-v1", FinetuneConfig()))

# %% [markdown]
# ## 1. Same model, same inputs, greedy decoding: different batch, different numbers
#
# With left padding, an issue's prompt sits next to different neighbours and different amounts
# of padding depending on the batch. The maths is identical; the floating-point order of
# operations is not.

# %%
t0 = time.time()
logits_b1 = label_logits(tok, model, rows, batch_size=1)
logits_b16 = label_logits(tok, model, rows, batch_size=16)
diff = np.abs(logits_b1 - logits_b16)
print(f"label logits, batch 1 vs batch 16: max |diff| {diff.max():.2e}, mean {diff.mean():.2e}")
print(f"argmax flips: {(logits_b1.argmax(1) != logits_b16.argmax(1)).sum()} of {len(rows)}")
margin = np.sort(logits_b16, axis=1)
gap = margin[:, -1] - margin[:, -2]
print(f"smallest top-2 logit gap: {gap.min():.2e}  (a flip needs a gap smaller than the noise)")
preds_b1, _ = predict_generate(tok, model, rows, batch_size=1)
preds_b16, _ = predict_generate(tok, model, rows, batch_size=16)
print(f"generated labels, batch 1 vs 16: {sum(a != b for a, b in zip(preds_b1, preds_b16, strict=True))} differ "
      f"({time.time() - t0:.0f} s)")

# %% [markdown]
# ## 2. Sampling: the spread you'd see if your eval ran at temperature 0.7

# %%
subset = rows[:60]
prompts = build_prompts(tok, subset)
enc_all = [tok(p, return_tensors="pt") for p in prompts]
accs = []
t0 = time.time()
for seed in range(5):
    torch.manual_seed(seed)
    labels = []
    for enc in enc_all:
        out = model.generate(**enc, max_new_tokens=4, do_sample=True, temperature=0.7, top_p=1.0,
                             pad_token_id=tok.pad_token_id)
        labels.append(parse_label(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)))
    accs.append(float(np.mean([p == r["label"] for p, r in zip(labels, subset, strict=True)])))
greedy = np.mean([p == r["label"] for p, r in zip(preds_b16[:60], subset, strict=True)])
print(f"60 issues, temperature 0.7, seeds 0-4: accuracy {[round(a, 3) for a in accs]}  "
      f"(range {max(accs) - min(accs):.3f}); greedy {greedy:.3f}  ({time.time() - t0:.0f} s)")

# %% [markdown]
# ## 3. Flaky gates, simulated
#
# Item-level truth: each eval item has a difficulty. The release and the candidate share those
# difficulties (that is what makes paired comparisons powerful), plus each run adds its own
# noise, like sampling or a batch-dependent flip. We run each gate 2,000 times.
#
# - **Fixed threshold:** pass if candidate accuracy >= 0.75 (a number someone picked once).
# - **Beat the last run:** pass if candidate accuracy >= the release's accuracy measured today.
# - **Non-inferiority:** pass if the lower 95% bound of the paired difference >= -margin
#   (margins 0.02 and 0.05; Day 96's gate uses 0.05).
# - **No significant drop:** fail only if the upper 95% bound is below zero.
#
# We also rerun the simulation with 4x as many items, as if the eval set were 596 issues.

# %%
v1 = EvalResult.from_json(RESULTS / "triage-v1.json")
n = len(v1.rows)
rng = np.random.default_rng(0)
# Difficulties fitted so that the mean matches the release's 0.765 and most items are easy or hard.
p_item = rng.beta(0.9, 0.28, size=n)
p_item = np.clip(p_item * 0.765 / p_item.mean(), 0, 1)


def draw(p, flip=0.03):
    """One eval run: each item right with its probability, plus a few run-specific flips."""
    correct = rng.random(len(p)) < p
    flips = rng.random(len(p)) < flip
    return np.where(flips, ~correct, correct)


def simulate(delta, p_base, trials=2000):
    cand_p = np.clip(p_base + delta, 0, 1)
    m = len(p_base)
    passes = dict.fromkeys(["fixed >= 0.75", "beat last run", "non-inferior, -0.02", "non-inferior, -0.05",
                            "no significant drop"], 0)
    for _ in range(trials):
        base, cand = draw(p_base), draw(cand_p)
        passes["fixed >= 0.75"] += cand.mean() >= 0.75
        passes["beat last run"] += cand.mean() >= base.mean()
        d = cand.astype(float) - base.astype(float)
        half = 1.96 * d.std(ddof=1) / np.sqrt(m)     # normal approximation to the paired interval, for speed
        passes["non-inferior, -0.02"] += d.mean() - half >= -0.02
        passes["non-inferior, -0.05"] += d.mean() - half >= -0.05
        passes["no significant drop"] += d.mean() + half >= 0
    return {k: v / trials for k, v in passes.items()}


for label, p_base in [(f"{n} items", p_item), (f"{4 * n} items", np.tile(p_item, 4))]:
    same, worse = simulate(0.0, p_base), simulate(-0.05, p_base)
    print(f"\n{label:12s} {'gate':22s} {'false alarm (same model)':>25s} {'catches a 5-point drop':>23s}")
    for k in same:
        print(f"{'':12s} {k:22s} {1 - same[k]:25.3f} {1 - worse[k]:23.3f}")

# Check the normal approximation against the bootstrap on one real pair from Day 96.
dpo = EvalResult.from_json(RESULTS / "triage-dpo.json")
a, b = dpo.rows["label_correct"].to_numpy(bool), v1.rows["label_correct"].to_numpy(bool)
boot = paired_bootstrap_diff(a, b)
d = a.astype(float) - b.astype(float)
print(f"\nDPO vs v1: bootstrap CI {np.round(boot['ci95'], 3).tolist()}, normal approx "
      f"[{d.mean() - 1.96 * d.std(ddof=1) / np.sqrt(n):.3f}, {d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(n):.3f}]")
print(f"items needed to detect a 2-point drop near 0.77 (unpaired, 80% power): {items_needed(0.77, 0.02)}; "
      f"5-point: {items_needed(0.77, 0.05)}")

# %% [markdown]
# ## 4. Cost control: tiers and the cache
#
# A stratified 30-item smoke tier for every pull request, the full eval on merge, the full eval
# plus safety and the untouched test split before a release. What does each tier's interval look
# like? The smoke tier can catch a broken model, not a 3-point regression.

# %%
items = items_from_rows(rows)
smoke = stratified_sample(items, 30, seed=0)
smoke_ids = {it.id for it in smoke}
k_smoke = int(v1.rows[v1.rows["id"].isin(smoke_ids)]["label_correct"].sum())
k_full = int(v1.rows["label_correct"].sum())
for name, k, m in [(f"smoke ({len(smoke)})", k_smoke, len(smoke)), (f"full eval ({n})", k_full, n)]:
    lo, hi = wilson_ci(k, m)
    print(f"{name:16s} accuracy {k / m:.3f}, 95% CI [{lo:.3f}, {hi:.3f}] (width {hi - lo:.3f})")
broken_lo, broken_hi = wilson_ci(int(0.25 * 30), 30)
print(f"a broken model at chance (0.25) on the smoke tier: CI [{broken_lo:.3f}, {broken_hi:.3f}] "
      "- no overlap with a healthy one, so a smoke tier does catch breakage")

cache_lines = sum(len(p.read_text().splitlines()) for p in (OUT / "cache").glob("*.jsonl"))
print(f"\ncached replies on disk: {cache_lines}. A pull request that edits 3 eval items and no model "
      "re-runs 3 items per model, not 149.")
