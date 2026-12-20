# %% [markdown]
# # Day 108 - Speculative decoding from scratch: 135M drafts, 360M verifies
#
# SmolLM2-135M-Instruct proposes k tokens; SmolLM2-360M-Instruct checks them in one forward
# pass. With greedy decoding the output must be token-for-token identical to the 360M model
# alone; the question is only how much faster it gets. Then the same idea in llama.cpp:
# llama-server with `-md` (`--spec-draft-model`) and `--spec-type draft-simple`.
#
# Run: uv run python labs/week_22/day_108_speculative_decoding.py   (~2-4 minutes on CPU)

# %%
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from labs.week_21 import llamacpp as lc
from labs.week_22.speculative import greedy_generate, speculative_generate

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
DRAFT_ID = os.environ.get("DRAFT_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
TARGET_ID = os.environ.get("TARGET_MODEL", "HuggingFaceTB/SmolLM2-360M-Instruct")
MAX_NEW = int(os.environ.get("MAX_NEW", "96"))
torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get("THREADS", min(4, os.cpu_count() or 1))))

tok = AutoTokenizer.from_pretrained(TARGET_ID)
assert tok.get_vocab() == AutoTokenizer.from_pretrained(DRAFT_ID).get_vocab(), "vocab mismatch"
draft = AutoModelForCausalLM.from_pretrained(DRAFT_ID, dtype=torch.float32).eval()
target = AutoModelForCausalLM.from_pretrained(TARGET_ID, dtype=torch.float32).eval()

PROMPTS = {
    "code": "Write a Python function that returns the n-th Fibonacci number, with a docstring.",
    "list": "List the planets of the solar system in order from the Sun, one per line.",
    "open": "Write a short, original story about a lighthouse keeper who finds a robot.",
}


def ids_for(text: str) -> list[int]:
    return tok.apply_chat_template(
        [{"role": "user", "content": text}], add_generation_prompt=True, return_dict=False
    )


# %% [markdown]
# ## 1. Baseline: the 360M target alone, greedy

# %%
results = {}
for name, text in PROMPTS.items():
    prompt = ids_for(text)
    with torch.inference_mode():
        greedy_generate(target, prompt[:8], 4, tok.eos_token_id)  # warm-up
        base_out, base = greedy_generate(target, prompt, MAX_NEW, tok.eos_token_id)
    results[name] = {
        "prompt_tokens": len(prompt),
        "new_tokens": len(base_out),
        "target_only_s": round(base.seconds, 2),
        "target_only_tok_s": round(len(base_out) / base.seconds, 1),
        "rows": [],
    }
    print(f"[{name}] target alone: {len(base_out)} tokens in {base.seconds:.2f} s")
    print("   " + tok.decode(base_out, skip_special_tokens=True)[:160].replace("\n", " | "))

    # %% [markdown]
    # ## 2. Speculative: same output, fewer target calls (k = draft tokens per round)

    # %%
    for k in (2, 4, 6):
        with torch.inference_mode():
            spec_out, st = speculative_generate(target, draft, prompt, MAX_NEW, k, tok.eos_token_id)
        assert spec_out == base_out, f"speculative output differs from target greedy (k={k})"
        results[name]["rows"].append(
            {
                "k": k,
                "acceptance": round(st.acceptance_rate, 3),
                "tokens_per_target_call": round(st.tokens_per_target_call, 2),
                "target_calls": st.target_calls,
                "seconds": round(st.seconds, 2),
                "speedup": round(base.seconds / st.seconds, 2),
            }
        )

print(
    "\n| prompt | k | identical? | acceptance | tokens / target call | target calls | s | speed-up |"
)
print("|---|---:|---|---:|---:|---:|---:|---:|")
for name, r in results.items():
    print(
        f"| {name} | (target only) | - | - | 1.00 | {r['new_tokens']} | "
        f"{r['target_only_s']} | 1.00 |"
    )
    for row in r["rows"]:
        print(
            f"| {name} | {row['k']} | yes | {row['acceptance']:.0%} | "
            f"{row['tokens_per_target_call']} | {row['target_calls']} | {row['seconds']} | "
            f"{row['speedup']}x |"
        )

# %% [markdown]
# ## 3. The same thing in llama.cpp: llama-server -m target -md draft
#
# Convert the 360M model to GGUF (Q8_0) once, then compare the server's /completion timings
# with and without a draft. llama-server reports draft statistics in the response.

# %%
W21 = HERE.parent / "week_21" / "output"
draft_gguf = W21 / "smollm2-135m-instruct-Q8_0.gguf"
target_f16 = OUT / "smollm2-360m-instruct-f16.gguf"
target_gguf = OUT / "smollm2-360m-instruct-Q8_0.gguf"
server_rows = []
if draft_gguf.exists() and not os.environ.get("SKIP_LLAMA"):
    from huggingface_hub import snapshot_download

    if not target_gguf.exists():
        lc.convert_hf_to_gguf(snapshot_download(TARGET_ID), target_f16)
        lc.quantize(target_f16, target_gguf, "Q8_0")
        target_f16.unlink()
    body = {
        "prompt": tok.apply_chat_template(
            [{"role": "user", "content": PROMPTS["code"]}],
            tokenize=False,
            add_generation_prompt=True,
        ),
        "n_predict": MAX_NEW,
        "temperature": 0,
        "cache_prompt": False,
    }
    # -md loads the draft model; --spec-type selects the algorithm (default: none, so without
    # it the draft model is loaded but never used).
    spec = ["-md", str(draft_gguf), "--spec-type", "draft-simple"]
    for label, extra in (
        ("target only", []),
        ("+ draft k<=4", [*spec, "--spec-draft-n-max", "4"]),
        ("+ draft k<=8", [*spec, "--spec-draft-n-max", "8"]),
    ):
        with lc.llama_server(target_gguf, ctx=2048, parallel=1, threads=4, extra=extra) as base:
            httpx.post(f"{base}/completion", json={**body, "n_predict": 4}, timeout=300)  # warm-up
            t0 = time.perf_counter()
            r = httpx.post(f"{base}/completion", json=body, timeout=600).json()
            wall = time.perf_counter() - t0
        t = r["timings"]
        server_rows.append(
            {
                "config": label,
                "text_head": r["content"][:60],
                "tokens": t["predicted_n"],
                "decode_tok_s": round(t["predicted_per_second"], 1),
                "draft_n": t.get("draft_n"),
                "draft_n_accepted": t.get("draft_n_accepted"),
                "wall_s": round(wall, 2),
            }
        )
    print("\n| llama-server (360M Q8_0) | tokens | decode tok/s | drafted | accepted | wall s |")
    print("|---|---:|---:|---:|---:|---:|")
    for s in server_rows:
        print(
            f"| {s['config']} | {s['tokens']} | {s['decode_tok_s']} | {s['draft_n']} | "
            f"{s['draft_n_accepted']} | {s['wall_s']} |"
        )
    same = len({s["text_head"] for s in server_rows}) == 1
    print(f"same text from all three: {same}")
else:
    print("\nllama-server part skipped (needs Day 104's Q8_0 GGUF; SKIP_LLAMA unset)")

(OUT / "day108_speculative.json").write_text(
    json.dumps({"python": results, "llama_server": server_rows}, indent=2)
)
