# %% [markdown]
# # Day 91 — The eval landscape: benchmarks, contamination, why leaderboards mislead
#
#     uv run python labs/week_19/day_091_eval_landscape.py
#
# 1. Score a real benchmark (ARC-Easy) the way lm-evaluation-harness does: log-likelihood of
#    each answer choice, `acc` and length-normalised `acc_norm`, for SmolLM2-135M and -360M.
# 2. How sure are those numbers? Wilson intervals, a paired bootstrap of the difference, how
#    often a smaller benchmark ranks the models the wrong way round, and items needed.
# 3. Prompt-format sensitivity: the same model and questions, four prompt formats.
# 4. A contamination signal: Min-K% Prob on text the model has almost certainly memorized
#    versus paraphrases of it.
#
# Downloads ARC-Easy (~1 MB) and SmolLM2-360M-Instruct (~720 MB) on first run. About 5 minutes
# on our shared reference host after the downloads.

# %%
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from labs.week_17.triage import set_threads
from labs.week_19.evalstats import (
    continuation_logprobs,
    items_needed,
    mc_predictions,
    min_k_prob,
    paired_bootstrap_diff,
    rank_flip_rate,
    token_logprobs,
    wilson_ci,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
set_threads()
torch.manual_seed(0)
N_QUESTIONS = 150
MODELS = {"135M": "HuggingFaceTB/SmolLM2-135M-Instruct", "360M": "HuggingFaceTB/SmolLM2-360M-Instruct"}

arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test").select(range(N_QUESTIONS))
print(f"ARC-Easy test: first {len(arc)} questions, 4-5 choices each")
print("example:", arc[0]["question"], "->", arc[0]["choices"]["text"])


def load(name):
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    model = AutoModelForCausalLM.from_pretrained(MODELS[name], dtype=torch.float32).eval()
    return tok, model


# %% [markdown]
# ## 1. Score the benchmark: acc and acc_norm
#
# Prompt as lm-evaluation-harness's `arc_easy` task does: "Question: ...\nAnswer:" and each choice
# as the continuation " <choice text>". The prediction is the choice with the highest total
# log-probability (acc) or the highest log-probability per character (acc_norm).

# %%
def score_arc(tok, model, template=lambda q: f"Question: {q}\nAnswer:", letters=False):
    acc, acc_norm = [], []
    for ex in arc:
        texts, gold = ex["choices"]["text"], ex["choices"]["label"].index(ex["answerKey"])
        if letters:   # MMLU-style: list the options, score the letter
            opts = "\n".join(f"{lab}. {t}" for lab, t in zip(ex["choices"]["label"], texts, strict=True))
            ctx, conts = f"Question: {ex['question']}\n{opts}\nAnswer:", [f" {lab}" for lab in ex["choices"]["label"]]
        else:
            ctx, conts = template(ex["question"]), [f" {t}" for t in texts]
        ll = continuation_logprobs(tok, model, ctx, conts)
        a, an = mc_predictions(ll, conts)
        acc.append(a == gold)
        acc_norm.append(an == gold)
    return np.array(acc), np.array(acc_norm)


results, correct = {}, {}
for name in MODELS:
    t0 = time.time()
    tok, model = load(name)
    acc, acc_norm = score_arc(tok, model)
    correct[name] = acc_norm
    lo, hi = wilson_ci(int(acc_norm.sum()), len(acc_norm))
    results[name] = {"acc": float(acc.mean()), "acc_norm": float(acc_norm.mean()), "acc_norm_ci95": [lo, hi]}
    print(f"SmolLM2-{name}: acc={acc.mean():.3f}  acc_norm={acc_norm.mean():.3f}  "
          f"95% CI for acc_norm [{lo:.3f}, {hi:.3f}]  ({time.time() - t0:.0f}s)")
    if name == "135M":
        tok135, model135 = tok, model
chance = float(np.mean([1 / len(ex["choices"]["text"]) for ex in arc]))
print(f"chance level: {chance:.3f}")

# %% [markdown]
# ## 2. How sure are we that 360M beats 135M?

# %%
paired = paired_bootstrap_diff(correct["360M"], correct["135M"])
print(f"360M - 135M acc_norm: {paired['diff']:+.3f}, paired 95% CI "
      f"[{paired['ci95'][0]:+.3f}, {paired['ci95'][1]:+.3f}], P(360M better) = {paired['p_a_better']:.3f}")
both = int((correct["360M"] & correct["135M"]).sum())
only = (int((correct["360M"] & ~correct["135M"]).sum()), int((~correct["360M"] & correct["135M"]).sum()))
print(f"both right {both}, only 360M right {only[0]}, only 135M right {only[1]}")
for subset in (25, 50, 100):
    print(f"benchmark of {subset:3d} random questions ranks 135M strictly first: "
          f"{rank_flip_rate(correct['360M'], correct['135M'], subset):.1%} of the time")
for gap in (0.10, 0.03, 0.01):
    print(f"items needed to detect a {gap:.0%} gap near 60% accuracy: ~{items_needed(0.6, gap):,}")

# %% [markdown]
# ## 3. Prompt-format sensitivity (SmolLM2-135M)

# %%
formats = {
    "Question/Answer (harness default)": {"template": lambda q: f"Question: {q}\nAnswer:"},
    "Q/A": {"template": lambda q: f"Q: {q}\nA:"},
    "bare question": {"template": lambda q: q},
    "lettered options (MMLU-style)": {"letters": True},
}
sensitivity = {}
for label, kw in formats.items():
    acc, acc_norm = score_arc(tok135, model135, **kw)
    sensitivity[label] = {"acc": float(acc.mean()), "acc_norm": float(acc_norm.mean())}
    print(f"{label:36s} acc={acc.mean():.3f}  acc_norm={acc_norm.mean():.3f}")

# %% [markdown]
# ## 4. Contamination signal: Min-K% Prob
#
# Three passages that appear thousands of times on the web (so almost certainly in SmolLM2's
# pretraining data), each with a paraphrase that means the same thing. Higher Min-K% (less
# negative) means fewer surprising tokens: a hint that the model has seen the exact text.

# %%
PASSAGES = {
    "Apache-2.0 header": (
        ('Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file '
        "except in compliance with the License. You may obtain a copy of the License at"),
        ("This file is covered by version 2.0 of the Apache License. You are only allowed to use it "
        "if you follow that License, and you can get your own copy of the License from")),
    "MIT licence": (
        ("THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, "
        "INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY"),
        ("THIS SOFTWARE COMES EXACTLY AS IT IS, AND NOBODY PROMISES ANYTHING ABOUT IT, WHETHER STATED "
        "OR SUGGESTED, INCLUDING ANY PROMISE THAT IT CAN BE SOLD")),
    "Declaration of Independence": (
        ("We hold these truths to be self-evident, that all men are created equal, that they are "
        "endowed by their Creator with certain unalienable Rights"),
        ("We think these facts are obvious: every person is born equal, and each one has been given "
        "by their maker some rights that cannot be taken away")),
}
contamination = {}
for name, (original, paraphrase) in PASSAGES.items():
    o = min_k_prob(token_logprobs(tok135, model135, original))
    p = min_k_prob(token_logprobs(tok135, model135, paraphrase))
    contamination[name] = {"original": o, "paraphrase": p}
    print(f"{name:28s} Min-20% log-prob: original {o:6.2f}   paraphrase {p:6.2f}")

(OUT / "day091.json").write_text(json.dumps(
    {"arc_easy": results, "paired": paired, "sensitivity": sensitivity,
     "min_k": contamination}, indent=2))
print(f"wrote {OUT / 'day091.json'}")
