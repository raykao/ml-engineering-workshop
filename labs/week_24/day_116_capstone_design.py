# %% [markdown]
# # Day 116 - Capstone design: evals first
#
# Before training anything for the reference capstone (an issue-triage assistant):
# 1. read the eval spec (labs/week_24/spec/eval_spec.yaml), the contract every later step obeys;
# 2. build the training/validation data and prove it does not overlap the hand-written tests;
# 3. score three baselines on the tests: a constant label, keyword rules, the zero-shot base model;
# 4. run the gate on the baselines: the bar the fine-tune must clear.
# Run: uv run python labs/week_24/day_116_capstone_design.py   (~1 minute)

# %%
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from labs.week_21.llm_evals import TRIAGE_SYSTEM_PROMPT, load_model
from labs.week_24 import evals, triage
from labs.week_24.issues_data import (
    decontaminate,
    generate_issues,
    keyword_baseline,
    load_test_sets,
    max_overlap,
)

torch.manual_seed(0)
torch.set_num_threads(8)
OUT = Path(__file__).resolve().parent / "output" / "capstone"
(OUT / "data").mkdir(parents=True, exist_ok=True)
MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"  # or your merged Month 5 model directory

# %% [markdown]
# ## 1. The spec

# %%
spec = evals.load_spec()
for section in ("quality", "regression", "packaging", "serving"):
    print(f"{section:10s}", spec[section])

# %% [markdown]
# ## 2. Data: generated train/val, hand-written test, and a contamination check

# %%
tests = load_test_sets()
test_rows = tests["test_a"] + tests["test_b"]
pool = generate_issues(180, seed=0)  # 720 unique rows, 180 per label
pool, dropped = decontaminate(pool, test_rows, n=4, threshold=0.5)
train, val, seen = [], [], Counter()
for r in pool:  # stratified split: the first 30 of each label go to validation
    seen[r["label"]] += 1
    (val if seen[r["label"]] <= 30 else train).append(r)


def write_jsonl(rows: list[dict], path: Path) -> str:
    text = "".join(json.dumps(r) + "\n" for r in rows)
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


data_card = {
    "train": {"n": len(train), "labels": Counter(r["label"] for r in train),
              "sha256": write_jsonl(train, OUT / "data" / "train.jsonl")},
    "val": {"n": len(val), "labels": Counter(r["label"] for r in val),
            "sha256": write_jsonl(val, OUT / "data" / "val.jsonl")},
    "test": {k: {"n": len(v), "labels": Counter(r["label"] for r in v)} for k, v in tests.items()},
    "dropped_for_contamination": len(dropped),
    "max_train_test_4gram_overlap": round(max(max_overlap(r, test_rows) for r in train), 3),
}  # fmt: skip
print(json.dumps(data_card, indent=1))
for r in train[:3]:
    print(f"  {r['label']:8s} | {r['title']} | {r['body']}")

# %% [markdown]
# ## 3. Baselines on test_a + test_b (80 items)

# %%
y = [r["label"] for r in test_rows]


def report(name: str, preds: list[str | None]) -> dict:
    m = evals.classification_metrics(y, preds)
    lo, hi = evals.bootstrap_ci([p == t for p, t in zip(preds, y)])
    by_set = {
        k: evals.classification_metrics([r["label"] for r in v], preds[i : i + len(v)])["accuracy"]
        for k, v, i in (("test_a", tests["test_a"], 0), ("test_b", tests["test_b"], 40))
    }
    return {
        "name": name,
        "quality": {**{k: m[k] for k in ("accuracy", "macro_f1", "min_class_recall",
                                          "format_compliance")}, "ci95": [lo, hi], **by_set},
        "per_class": m["per_class"],
        "confusion": m["confusion"],
        "preds": preds,
    }  # fmt: skip


reports = [
    report("constant 'bug'", ["bug"] * len(y)),  # chance level on a balanced test set
    report("keyword rules", [keyword_baseline(r["title"], r["body"]) for r in test_rows]),
]
model, tok = load_model(MODEL_ID)
for name, prompt in (("Week 21", TRIAGE_SYSTEM_PROMPT), ("capstone", triage.SYSTEM_PROMPT)):
    r = report(
        f"zero-shot, {name} prompt",
        triage.predict_logits(model, tok, test_rows, system_prompt=prompt),
    )
    # Logit scoring always returns a label; free generation is what a client would really get.
    free = triage.predict_generate(model, tok, test_rows, system_prompt=prompt)
    r["quality"]["format_compliance"] = sum(p is not None for p in free) / len(free)
    reports.append(r)
zs = reports[-1]
zs["free_generation_examples"] = [
    tok.decode(t)
    for t in model.generate(
        **tok(
            tok.apply_chat_template(
                triage.messages(test_rows[0]), add_generation_prompt=True, tokenize=False
            ),
            return_tensors="pt",
            add_special_tokens=False,
        ),
        max_new_tokens=12,
        do_sample=False,
    )[:, -12:]
]

print("\n| baseline | accuracy (95% CI) | test_a | test_b | macro-F1 | min recall | format |")
print("|---|---|---:|---:|---:|---:|---:|")
for r in reports:
    q = r["quality"]
    print(
        f"| {r['name']} | {q['accuracy']:.3f} ({q['ci95'][0]:.2f}-{q['ci95'][1]:.2f}) | "
        f"{q['test_a']:.3f} | {q['test_b']:.3f} | {q['macro_f1']:.3f} | "
        f"{q['min_class_recall']:.3f} | {q['format_compliance']:.3f} |"
    )
print("zero-shot free generation, first test item:", zs["free_generation_examples"])

# %% [markdown]
# ## 4. Run the gate on the baselines: nobody should pass yet

# %%
for r in reports[1:]:
    rows = evals.check(r, spec, ["quality"])
    print(evals.render_markdown(rows, f"Gate on {r['name']}"))
keyword = reports[1]
delta, lo, hi = evals.paired_bootstrap_delta(
    [p == t for p, t in zip(keyword["preds"], y)], [p == t for p, t in zip(zs["preds"], y)]
)
print(f"zero-shot minus keyword accuracy: {delta:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")

# The keyword rules are the process the model replaces: they are "production v0" for the
# non-inferiority check from Day 117 on.
(OUT / "production_report.json").write_text(json.dumps(keyword, indent=2))
(OUT / "baselines.json").write_text(json.dumps({"data": data_card, "baselines": reports}, indent=2))
# Freeze the spec as it was before any training: later days (and reviewers) can diff against it.
spec_text = evals.SPEC_PATH.read_text()
(OUT / "spec_snapshot.yaml").write_text(spec_text)
print("spec sha256:", hashlib.sha256(spec_text.encode()).hexdigest()[:16])
print("wrote", OUT / "baselines.json", "and", OUT / "production_report.json")
