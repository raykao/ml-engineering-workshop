# %% [markdown]
# # Day 105 - The quantization evaluation matrix
#
# One row per GGUF variant, one column per thing you care about in production:
# file size, bits per weight, WikiText-2 perplexity, multiple-choice accuracy, issue-triage
# accuracy, generation speed. Then a decision: which file would you ship?
#
# Needs the F16 GGUF and imatrix from Day 104 (run that first).
# Run: uv run python labs/week_21/day_105_quant_eval_matrix.py   (~5-10 minutes, 9 variants)
# Faster: QUICK=1 uv run python ... (fewer variants and chunks)

# %%
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer

from labs.week_21 import llamacpp as lc
from labs.week_21.llm_evals import (
    MC_PATH,
    TRIAGE_PATH,
    label_token_ids,
    load_jsonl,
    triage_predict_http,
)

OUT = Path(__file__).resolve().parent / "output"
NAME = os.environ.get("GGUF_NAME", "smollm2-135m-instruct")
TOKENIZER = os.environ.get("MODEL_DIR", "HuggingFaceTB/SmolLM2-135M-Instruct")
QUICK = bool(os.environ.get("QUICK"))
THREADS = int(os.environ.get("THREADS", min(4, os.cpu_count() or 1)))
f16 = OUT / f"{NAME}-f16.gguf"
imat = OUT / f"{NAME}.imatrix.gguf"
if not (f16.exists() and imat.exists()):
    sys.exit("run labs/week_21/day_104_llama_cpp.py first (it creates the F16 GGUF and imatrix)")

# %% [markdown]
# ## 1. Build the variants (llama-quantize skips files that already exist)

# %%
VARIANTS = [
    ("F16", None, False),
    ("Q8_0", "Q8_0", False),
    ("Q6_K", "Q6_K", False),
    ("Q5_K_M", "Q5_K_M", False),
    ("Q4_K_M", "Q4_K_M", False),
    ("Q4_K_M+imat", "Q4_K_M", True),
    ("Q3_K_M", "Q3_K_M", False),
    ("Q3_K_M+imat", "Q3_K_M", True),
    ("Q2_K+imat", "Q2_K", True),
]
if QUICK:
    VARIANTS = [v for v in VARIANTS if v[0] in {"F16", "Q8_0", "Q4_K_M+imat", "Q3_K_M+imat"}]

files = {}
for label, qtype, use_imat in VARIANTS:
    if qtype is None:
        files[label] = f16
        continue
    suffix = "-imat" if use_imat else ""
    out = OUT / f"{NAME}-{qtype}{suffix}.gguf"
    lc.quantize(f16, out, qtype, imatrix=imat if use_imat else None, threads=THREADS)
    files[label] = out

# %% [markdown]
# ## 2. Evaluate every variant
# - PPL: llama-perplexity, WikiText-2 test, 512-token windows
# - MC: 40 multiple-choice facts via `llama-perplexity --hellaswag` (acc_norm scoring)
# - triage: 40 issues through llama-server's OpenAI-compatible API, logit-bias label scoring
# - tg t/s: llama-bench generation speed, 64 tokens

# %%
wiki = OUT / "wiki.test.raw"
mc_rows, triage_rows = load_jsonl(MC_PATH), load_jsonl(TRIAGE_PATH)
mc_file = lc.write_hellaswag_file(mc_rows, OUT / "tiny_knowledge_mc.hellaswag.txt")
label_ids = label_token_ids(AutoTokenizer.from_pretrained(TOKENIZER))
chunks = 4 if QUICK else 8

rows = []
for label, path in files.items():
    t0 = time.perf_counter()
    gguf_bytes = path.stat().st_size
    ppl, ppl_err = lc.perplexity(path, wiki, ctx=512, chunks=chunks, threads=THREADS)
    mc = lc.mc_accuracy(path, mc_file, n_tasks=len(mc_rows), threads=THREADS)
    with lc.llama_server(path, ctx=2048, parallel=1, threads=THREADS) as base:
        preds = triage_predict_http(base, triage_rows, label_ids)
    triage = sum(p == r["label"] for p, r in zip(preds, triage_rows)) / len(triage_rows)
    speed = lc.bench(path, n_prompt=128, n_gen=64, threads=THREADS, reps=3)
    rows.append(
        {
            "variant": label,
            "MiB": round(gguf_bytes / 2**20, 1),
            "bpw": round(8 * gguf_bytes / 134_515_008, 2),
            "ppl": round(ppl, 2),
            "ppl_err": round(ppl_err, 2),
            "mc_acc": mc,
            "triage_acc": triage,
            "pp_tps": speed["pp_tps"],
            "tg_tps": speed["tg_tps"],
            "preds": preds,
        }
    )
    print(f"  -> {label}: {time.perf_counter() - t0:.0f} s")

# %% [markdown]
# ## 3. The matrix
# `bpw` here is file bytes x 8 / 134.5 M parameters, so it includes metadata and the
# tokenizer; `dPPL` is the relative perplexity increase over F16.

# %%
base_ppl = rows[0]["ppl"]
print(
    "\n| variant | MiB | bpw | PPL | dPPL | MC acc | triage acc | flips vs F16 | pp t/s | tg t/s |"
)
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for r in rows:
    flips = sum(a != b for a, b in zip(r["preds"], rows[0]["preds"]))
    r["triage_flips_vs_f16"] = flips
    print(
        f"| {r['variant']} | {r['MiB']} | {r['bpw']} | {r['ppl']} +/- {r['ppl_err']} | "
        f"{100 * (r['ppl'] / base_ppl - 1):+.1f}% | {r['mc_acc']:.3f} | {r['triage_acc']:.3f} | "
        f"{flips} | {r['pp_tps']} | {r['tg_tps']} |"
    )

# %% [markdown]
# ## 4. A decision rule, written down before you look at the numbers
# Ship the smallest variant whose perplexity is within 5% of F16 and whose task accuracy is
# not more than 1 item (2.5 points) below F16 on both evals.

# %%
ok = [
    r
    for r in rows
    if r["ppl"] <= 1.05 * base_ppl
    and r["mc_acc"] >= rows[0]["mc_acc"] - 0.025
    and r["triage_acc"] >= rows[0]["triage_acc"] - 0.025
]
choice = min(ok, key=lambda r: r["MiB"])
print(
    f"\nship: {choice['variant']} ({choice['MiB']} MiB, PPL {choice['ppl']}, "
    f"MC {choice['mc_acc']:.3f}, triage {choice['triage_acc']:.3f})"
)
(OUT / "day105_matrix.json").write_text(json.dumps(rows, indent=2))
