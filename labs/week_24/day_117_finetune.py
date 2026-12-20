# %% [markdown]
# # Day 117 - Train (LoRA fine-tune), then evaluate against the spec
#
# 1. measure the base model on the capability we must not destroy (WikiText-2 perplexity,
#    40 multiple-choice facts);
# 2. LoRA fine-tune SmolLM2-135M-Instruct on the Day 116 training set (CPU, ~2 minutes);
# 3. evaluate the merged model on validation and on the hand-written tests, the way it will be
#    served (free generation, exact label or it counts as wrong);
# 4. run the spec gate: quality + regression + non-inferiority vs production (keyword rules);
# 5. save the merged model (safetensors) with a training manifest that makes it reproducible.
# Needs Day 116 output. Run: uv run python labs/week_24/day_117_finetune.py   (~4 minutes)

# %%
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import peft
import torch
import transformers
from huggingface_hub import snapshot_download

from labs.week_21.llm_evals import load_jsonl, load_model, mc_accuracy, perplexity, wikitext_ids
from labs.week_24 import evals, triage
from labs.week_24.issues_data import load_test_sets

torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
OUT = Path(__file__).resolve().parent / "output" / "capstone"
MODEL_ID = os.environ.get("BASE_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
if not (OUT / "data" / "train.jsonl").exists():
    sys.exit("run labs/week_24/day_116_capstone_design.py first")
train = load_jsonl(OUT / "data" / "train.jsonl")
val = load_jsonl(OUT / "data" / "val.jsonl")
tests = load_test_sets()
test_rows = tests["test_a"] + tests["test_b"]
spec = evals.load_spec()
cfg = triage.TrainConfig(steps=int(os.environ.get("STEPS", "25")))
print(f"train {len(train)}  val {len(val)}  test {len(test_rows)}  config {asdict(cfg)}")

# %% [markdown]
# ## 1. The base model's general capability (the regression baseline)

# %%
t0 = time.perf_counter()
model, tok = load_model(MODEL_ID)
wiki = wikitext_ids(tok, n_tokens=4 * 512)
base_ppl = perplexity(model, wiki, ctx=512)
base_mc = mc_accuracy(model, tok)
print(
    f"base: WikiText-2 PPL {base_ppl:.2f}, MC accuracy {base_mc:.3f}  ({time.perf_counter() - t0:.0f} s)"
)

# %% [markdown]
# ## 2. Fine-tune (LoRA on the top 15 of 30 layers, loss on the answer tokens only)

# %%
t0 = time.perf_counter()
model, train_info = triage.train_lora(model, tok, train, cfg)
train_s = time.perf_counter() - t0
print(f"trained {train_info['trainable_params']:,} LoRA parameters in {train_s:.0f} s")

# %% [markdown]
# ## 3. Evaluate the way it will be served

# %%
t0 = time.perf_counter()
val_logit = triage.predict_logits(model, tok, val)
val_acc = sum(p == r["label"] for p, r in zip(val_logit, val)) / len(val)
free = triage.predict_generate(model, tok, test_rows)
logit = triage.predict_logits(model, tok, test_rows)
y = [r["label"] for r in test_rows]
m = evals.classification_metrics(y, free)
lo, hi = evals.bootstrap_ci([p == t for p, t in zip(free, y)])
tuned_ppl = perplexity(model, wiki, ctx=512)
tuned_mc = mc_accuracy(model, tok)
print(f"eval {time.perf_counter() - t0:.0f} s")
print(f"validation (generated, in-distribution) accuracy: {val_acc:.3f}")
print(f"test accuracy, free generation: {m['accuracy']:.3f} (95% CI {lo:.2f}-{hi:.2f})")
print(f"test accuracy, label logits:    {sum(p == t for p, t in zip(logit, y)) / len(y):.3f}")
for name, rows, off in (("test_a", tests["test_a"], 0), ("test_b", tests["test_b"], 40)):
    acc = sum(p == r["label"] for p, r in zip(free[off : off + len(rows)], rows)) / len(rows)
    print(f"  {name}: {acc:.3f}")
print("per class:", {c: round(v["recall"], 2) for c, v in m["per_class"].items()}, "(recall)")
print("confusion (rows = truth):")
for t, row in m["confusion"].items():
    print(f"  {t:9s}", row)
print(
    f"tuned: WikiText-2 PPL {tuned_ppl:.2f} ({tuned_ppl / base_ppl:.3f}x base), MC {tuned_mc:.3f}"
)
print("\nerrors:")
for p, r in zip(free, test_rows):
    if p != r["label"]:
        print(f"  [{r['id']}] truth={r['label']:8s} pred={p!s:8s} {r['title']}")

# %% [markdown]
# ## 4. The gate

# %%
report = {
    "name": "smollm2-135m-triage-lora (HF, merged)",
    "quality": {
        **{k: m[k] for k in ("accuracy", "macro_f1", "min_class_recall", "format_compliance")},
        "ci95": [lo, hi],
        "logit_accuracy": sum(p == t for p, t in zip(logit, y)) / len(y),
        "val_accuracy": val_acc,
    },
    "regression": {
        "wikitext_ppl_ratio": tuned_ppl / base_ppl,
        "mc_accuracy_drop": base_mc - tuned_mc,
        "base_ppl": base_ppl,
        "tuned_ppl": tuned_ppl,
        "base_mc": base_mc,
        "tuned_mc": tuned_mc,
    },
    "per_class": m["per_class"],
    "confusion": m["confusion"],
    "preds": free,
}
production = json.loads((OUT / "production_report.json").read_text())
rows = evals.check(report, spec, ["quality", "regression", "non_inferiority"], production)
gate_md = evals.render_markdown(rows, "Day 117 gate: merged HF model")
print(gate_md)
delta, dlo, dhi = evals.paired_bootstrap_delta(
    [p == t for p, t in zip(production["preds"], y)], [p == t for p, t in zip(free, y)]
)
print(f"tuned minus keyword rules: {delta:+.3f} (95% CI {dlo:+.3f} to {dhi:+.3f})")

# %% [markdown]
# ## 5. Save the model and a manifest that lets anyone reproduce it

# %%
model_dir = OUT / "model"
model.save_pretrained(model_dir)  # safetensors by default
tok.save_pretrained(model_dir)
data_card = json.loads((OUT / "baselines.json").read_text())["data"]
git = subprocess.run(
    ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
).stdout.strip()
manifest = {
    "base_model": MODEL_ID,
    "base_revision": Path(snapshot_download(MODEL_ID)).name if "/" in MODEL_ID else None,
    "train_sha256": data_card["train"]["sha256"],
    "val_sha256": data_card["val"]["sha256"],
    "config": asdict(cfg),
    "trainable_params": train_info["trainable_params"],
    "train_seconds": round(train_s, 1),
    "loss": [round(h["loss"], 4) for h in train_info["history"]],
    "git_commit": git,
    "versions": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
    },
    "gate_passed": evals.passed(rows),
}
(model_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2))
(OUT / "candidate_hf.json").write_text(json.dumps(report, indent=2))
(OUT / "gate_day117.md").write_text(gate_md)
print(sorted(p.name for p in model_dir.iterdir()))
print(f"model.safetensors: {(model_dir / 'model.safetensors').stat().st_size / 2**20:.1f} MiB")
assert evals.passed(rows), "the candidate failed the gate: do not package it"
