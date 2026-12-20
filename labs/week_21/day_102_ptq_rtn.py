# %% [markdown]
# # Day 102 - Post-training quantization by round-to-nearest (RTN) on CPU
#
# Production GPTQ, AWQ and bitsandbytes tooling targets CUDA GPUs. The question they all answer is "how much
# quality do I lose when I store weights in fewer bits?" We can answer it ourselves on a
# CPU with the simplest PTQ method, round-to-nearest, applied to every Linear layer of
# SmolLM2-135M-Instruct, and three evals: WikiText-2 perplexity, top-1 agreement with
# the FP32 model, 40-item multiple-choice accuracy and 40-item issue-triage accuracy.
#
# Run: uv run python labs/week_21/day_102_ptq_rtn.py   (~20-40 minutes on a laptop CPU; GPTQ is most of it)
# Substitute your merged Month 5 fine-tune with: MODEL_ID=/path/to/merged uv run python ...

# %%
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from labs.week_21.gptq import gptq_quantize_model
from labs.week_21.llm_evals import (
    load_model,
    mc_accuracy,
    perplexity,
    triage_accuracy,
    wikitext_ids,
)
from labs.week_21.rtn import quantize_linear_layers

MODEL_ID = os.environ.get("MODEL_ID", "HuggingFaceTB/SmolLM2-135M-Instruct")
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
torch.manual_seed(0)
torch.set_num_threads(min(8, os.cpu_count() or 1))

# %% [markdown]
# ## 1. Baseline (FP32)
# 4,096 WikiText-2 tokens = 8 windows of 512 tokens. Small, so expect +/- a few percent noise
# in absolute perplexity; *differences* between schemes on the same tokens are much more stable.

# %%
model, tok = load_model(MODEL_ID)
ids = wikitext_ids(tok, n_tokens=4096)
fp32_state = {k: v.clone() for k, v in model.state_dict().items()}


def evaluate(label: str, ref_top1: torch.Tensor | None) -> dict:
    t0 = time.perf_counter()
    ppl, top1 = perplexity(model, ids, ctx=512, return_top1=True)
    row = {
        "scheme": label,
        "ppl": round(ppl, 2),
        "top1_agree": None
        if ref_top1 is None
        else round((top1 == ref_top1).float().mean().item(), 3),
        "mc_acc": mc_accuracy(model, tok),
        "triage_acc": triage_accuracy(model, tok),
    }
    row["seconds"] = round(time.perf_counter() - t0, 1)
    return row, top1


base, ref_top1 = evaluate("FP32 (reference)", None)
base["bits_per_weight"] = 32.0
print(base)

# %% [markdown]
# ## 2. Sweep: bits x granularity
# Each config restores the FP32 weights, then quantizes every Linear except `lm_head`
# (tied to the embedding in SmolLM2). Group sizes must divide in_features: 576 and 1536
# are both divisible by 32 and 64 but 576 is *not* divisible by 128.

# %%
CONFIGS = [
    ("INT8 per-channel", 8, None),
    ("INT4 per-channel", 4, None),
    ("INT4 g64", 4, 64),
    ("INT4 g32", 4, 32),
    ("INT3 g32", 3, 32),
]
rows = [base]
for label, bits, gs in CONFIGS:
    model.load_state_dict(fp32_state)
    stats = quantize_linear_layers(model, bits=bits, group_size=gs)
    row, _ = evaluate(label, ref_top1)
    row["bits_per_weight"] = round(stats["bits_per_weight"], 2)
    row["weight_rel_error"] = round(stats["rel_error"], 4)
    rows.append(row)
    print(row)

# %% [markdown]
# ## 3. GPTQ on CPU: same bits, smarter rounding
# `gptq.py` is a ~100-line GPTQ. It needs calibration data to estimate each layer's input
# Hessian H = 2XX^T; we use 16 x 256 tokens from the WikiText *train* split (never the test
# text we score on). It quantizes decoder layers in order, so each layer is calibrated on
# inputs that already carry the upstream layers' quantization error. ~10 minutes per run on CPU.

# %%
calib = wikitext_ids(tok, n_tokens=16 * 256, split="train").reshape(16, 256)
for label, bits in [("GPTQ INT4 g32", 4), ("GPTQ INT3 g32", 3)]:
    model.load_state_dict(fp32_state)
    t0 = time.perf_counter()
    gstats = gptq_quantize_model(model, [calib[:8], calib[8:]], bits=bits, group_size=32)
    q_seconds = round(time.perf_counter() - t0, 1)
    sq_err = sum(
        float(((fp32_state[n] - p.detach().float()) ** 2).sum())
        for n, p in model.named_parameters()
        if n.endswith("proj.weight")
    )
    sq_norm = sum(
        float((fp32_state[n] ** 2).sum())
        for n, _ in model.named_parameters()
        if n.endswith("proj.weight")
    )
    row, _ = evaluate(label, ref_top1)
    row["bits_per_weight"] = bits + 16 / 32
    row["weight_rel_error"] = round((sq_err / sq_norm) ** 0.5, 4)
    row["quantize_seconds"] = q_seconds
    rows.append(row)
    print(row)

# %%
cols = [
    "scheme",
    "bits_per_weight",
    "weight_rel_error",
    "ppl",
    "top1_agree",
    "mc_acc",
    "triage_acc",
]
print("\n| " + " | ".join(cols) + " |")
print("|" + "|".join(["---"] + ["---:"] * (len(cols) - 1)) + "|")
for r in rows:
    print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
print(
    f"\nquantized {stats['layers']} Linear layers, {stats['params'] / 1e6:.1f} M parameters "
    f"(of {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M total)"
)
(OUT / "day102_rtn_sweep.json").write_text(json.dumps(rows, indent=2))
print(f"saved {OUT / 'day102_rtn_sweep.json'}")

# %% [markdown]
# ## 4. Optional: bitsandbytes NF4 and LLM.int8() on CPU
# bitsandbytes is not in the course venv. Recent releases (0.49+) have a CPU backend, so
# you can try the real thing with a temporary overlay environment. Warning: the overlay
# resolves its own torch and may download a multi-GB CUDA build of PyTorch.
#   BNB=1 uv run --with bitsandbytes python labs/week_21/day_102_ptq_rtn.py

# %%
if os.environ.get("BNB"):
    import bitsandbytes as bnb
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    print(f"bitsandbytes {bnb.__version__}")
    configs = {
        "bnb NF4 (block 64)": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32
        ),
        "bnb LLM.int8()": BitsAndBytesConfig(load_in_8bit=True),
    }
    for label, cfg in configs.items():
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, quantization_config=cfg, device_map="cpu"
        ).eval()
        row, _ = evaluate(label, ref_top1)
        row["footprint_mb"] = round(model.get_memory_footprint() / 1e6, 1)
        print(row)
else:
    print("\n(skipping bitsandbytes section; set BNB=1 and use the overlay command above)")
