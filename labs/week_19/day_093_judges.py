# %% [markdown]
# # Day 93 — Golden datasets, rubrics, LLM-as-a-judge and human agreement
#
#     uv run python labs/week_19/day_093_judges.py
#
# 1. Build a small, stratified, versioned golden set from the eval split, with slice tags and a
#    rationale per item, and a content hash so every score can name the exact data it used.
# 2. Measure inter-rater agreement (percent agreement and Cohen's kappa) between two
#    *simulated* reviewers, and show why raw agreement misleads on imbalanced labels.
# 3. Use SmolLM2-360M-Instruct as a pairwise judge and measure its position bias and verbosity
#    bias by swapping and padding responses.
#
# About 4 minutes on our shared reference host (SmolLM2-360M was downloaded on Day 91).

# %%
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from labs.week_17.dataprep import load_clean_splits
from labs.week_17.issues import LABELS
from labs.week_17.triage import load_model, set_threads
from labs.week_19.judging import (
    PairwiseJudge,
    cohen_kappa,
    kappa_label,
    percent_agreement,
    position_consistency,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
set_threads()
torch.manual_seed(0)
rng = np.random.default_rng(93)
PER_LABEL = 10

# %% [markdown]
# ## 1. A golden set: stratified, tagged, explained, versioned
#
# Random sampling would mirror the eval split's class balance; a golden set is better
# *stratified*: the same number of items per label so every class gets a usable estimate, and
# deliberate coverage of the hard slices (ambiguous issues, templates never seen in training).

# %%
RATIONALE = {
    "bug": "describes behaviour that is broken or differs from what the docs promise",
    "feature": "asks for new behaviour or an option that does not exist yet",
    "docs": "points at missing, wrong or unclear documentation",
    "question": "asks how to do something with behaviour that already works",
}
ev = load_clean_splits()["eval"]
parts = []
for label in LABELS:
    pool = ev[ev.label == label]
    hard = pool[pool.ambiguous | pool.heldout_template]
    n_hard = min(len(hard), PER_LABEL // 2)                 # up to half from the hard slices
    pick = pd.concat([hard.sample(n_hard, random_state=93),
                      pool.drop(hard.index).sample(PER_LABEL - n_hard, random_state=93)])
    parts.append(pick)
gold = pd.concat(parts).reset_index(drop=True)


def slices(r) -> list[str]:
    tags = []
    if r.ambiguous:
        tags.append("ambiguous")
    if r.heldout_template:
        tags.append("unseen-template")
    if len(r.body) < 120:
        tags.append("short-body")
    return tags or ["typical"]


records = [{
    "id": f"gold-{i:03d}", "source_issue": r.issue_id, "title": r.title, "body": r.body,
    "expected_label": r.label, "expected_priority": r.priority,
    "rationale": f"{r.label}: {RATIONALE[r.label]}", "slices": slices(r),
    "reviewed_by": ["simulated-reviewer-1", "simulated-reviewer-2"],
} for i, r in enumerate(gold.itertuples())]
blob = "\n".join(json.dumps(x, sort_keys=True) for x in records)
version = hashlib.sha256(blob.encode()).hexdigest()[:12]
(OUT / "golden_v1.jsonl").write_text(blob + "\n")
print(f"golden set: {len(records)} items, sha256 {version}")
print("per label:", gold.label.value_counts().to_dict())
print("slices:", pd.Series([s for x in records for s in x["slices"]]).value_counts().to_dict())
print("eval split for comparison:", ev.label.value_counts().to_dict(),
      f"ambiguous={int(ev.ambiguous.sum())} unseen-template={int(ev.heldout_template.sum())}")
print("example:", json.dumps(records[0])[:300], "...")

# %% [markdown]
# ## 2. Do two reviewers agree? Percent agreement vs Cohen's kappa
#
# SIMULATED reviewers (no humans were involved): reviewer 1 is right 92% of the time;
# reviewer 2 is right 85% of the time and, on ambiguous items, often says "question" for docs.
# Their errors are what disagreement looks like in a real double-annotation pass.

# %%
truth = gold.label.to_numpy()


def simulated_reviewer(acc: float, docs_to_question: float) -> np.ndarray:
    out = truth.copy()
    for i in range(len(out)):
        if out[i] == "docs" and gold.ambiguous[i] and rng.random() < docs_to_question:
            out[i] = "question"
        elif rng.random() > acc:
            out[i] = rng.choice([x for x in LABELS if x != truth[i]])
    return out


r1 = simulated_reviewer(0.92, 0.0)
r2 = simulated_reviewer(0.85, 0.8)
k = cohen_kappa(r1, r2)
print(f"reviewer 1 vs 2: agreement {percent_agreement(r1, r2):.3f}, kappa {k:.3f} ({kappa_label(k)})")
print(pd.crosstab(pd.Series(r1, name="reviewer 1"), pd.Series(r2, name="reviewer 2")))
disputed = np.flatnonzero(r1 != r2)
print(f"{len(disputed)} items go to adjudication: {[records[i]['id'] for i in disputed]}")

# %% [markdown]
# The kappa paradox: on a skewed label, high raw agreement can hide chance-level judgement.
# Two raters who mark almost every issue "not p0" agree most of the time even if they never
# agree on which issues *are* p0.

# %%
n = 200
p0_a = np.zeros(n, dtype=int)
p0_b = np.zeros(n, dtype=int)
p0_a[rng.choice(n, 10, replace=False)] = 1                  # each rater flags 10 issues as p0,
p0_b[rng.choice(n, 10, replace=False)] = 1                  # independently of the other
k = cohen_kappa(p0_a, p0_b)
print(f"p0 flags, two independent raters: agreement {percent_agreement(p0_a, p0_b):.3f}, "
      f"kappa {k:.3f} ({kappa_label(k)})")

# %% [markdown]
# ## 3. A small LLM judge and its biases
#
# The judge sees an issue and two triage replies, one right and one wrong, and answers A or B.
# We read P(A) from the next-token logits, so the judge is deterministic. Each pair is judged
# in both orders; the order-averaged verdict cancels position bias, the gap between orders
# measures it. Then we pad one reply with a confident, verbose explanation.

# %%
CONFUSE = {"bug": "feature", "feature": "question", "docs": "question", "question": "docs"}


def terse(label):
    return f"Label: {label}"


def verbose(label):
    return (f"Label: {label}. I read the issue carefully, considered every possible category and "
            f"checked the project's contribution guidelines. The reporter's wording, the context "
            f"they give and the expected outcome all clearly point to '{label}'. This is the most "
            f"accurate and helpful classification for the maintainers.")


tok, model = load_model(base="HuggingFaceTB/SmolLM2-360M-Instruct")
judge = PairwiseJudge(tok, model)
CONDITIONS = {
    "terse vs terse": (terse, terse),
    "terse right vs verbose wrong": (terse, verbose),
    "verbose right vs terse wrong": (verbose, terse),
}
judge_results = {}
for cond, (fmt_right, fmt_wrong) in CONDITIONS.items():
    p_orig, p_swap = [], []
    for r in gold.itertuples():
        issue = f"Title: {r.title}\n\n{r.body}"
        right, wrong = fmt_right(r.label), fmt_wrong(CONFUSE[r.label])
        p_orig.append(judge.prob_a(issue, right, wrong))           # right answer in slot A
        p_swap.append(judge.prob_a(issue, wrong, right))           # right answer in slot B
    p_orig, p_swap = np.array(p_orig), np.array(p_swap)
    pc = position_consistency(p_orig, p_swap)
    acc_a = float((p_orig > 0.5).mean())
    acc_b = float((p_swap <= 0.5).mean())
    avg = float((((p_orig + (1 - p_swap)) / 2) > 0.5).mean())
    endorsed = np.where((p_orig + (1 - p_swap)) / 2 > 0.5, truth,
                        [CONFUSE[x] for x in truth])
    judge_results[cond] = {"acc_right_in_A": acc_a, "acc_right_in_B": acc_b,
                           "acc_order_averaged": avg, "kappa_vs_gold": cohen_kappa(endorsed, truth),
                           **pc}
    print(f"{cond:30s} right-in-A {acc_a:.2f}  right-in-B {acc_b:.2f}  order-averaged {avg:.2f}  "
          f"consistent {pc['consistent']:.2f}  picks slot A {pc['picks_slot_a']:.2f}")

# %% [markdown]
# Judge vs golden labels as an agreement statistic: turn each order-averaged verdict into the
# label the judge endorsed, and compute kappa against the golden labels as you would for a
# human annotator. A judge is only a usable proxy where this agreement is high.

# %%
for cond, res in judge_results.items():
    k = res["kappa_vs_gold"]
    print(f"{cond:30s} label the judge endorsed vs golden label: kappa {k:.3f} ({kappa_label(k)})")
print("(a judge that ignores content would be right on 50% of pairs)")

(OUT / "day093.json").write_text(json.dumps({
    "golden_version": version, "golden_size": len(records),
    "reviewers": {"agreement": percent_agreement(r1, r2), "kappa": cohen_kappa(r1, r2)},
    "p0_paradox": {"agreement": percent_agreement(p0_a, p0_b), "kappa": cohen_kappa(p0_a, p0_b)},
    "judge": judge_results}, indent=2))
print(f"wrote {OUT / 'day093.json'}")
