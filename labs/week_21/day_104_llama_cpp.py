# %% [markdown]
# # Day 104 - llama.cpp: convert, quantize, calibrate, benchmark, measure perplexity
#
# Pipeline: Hugging Face safetensors -> F16 GGUF (convert_hf_to_gguf.py) -> Q8_0 / Q4_K_M
# (llama-quantize) -> importance matrix (llama-imatrix) -> Q4_K_M with imatrix ->
# llama-bench (speed) and llama-perplexity (quality).
#
# Uses the prebuilt CPU release of llama.cpp (no compiler needed). If you built it yourself:
#   LLAMA_CPP_BIN=~/src/llama.cpp/build/bin LLAMA_CPP_SRC=~/src/llama.cpp uv run python ...
# Your Month 5 fine-tune: MODEL_DIR=/path/to/merged-model uv run python labs/week_21/day_104_llama_cpp.py
#
# Run: uv run python labs/week_21/day_104_llama_cpp.py   (~5-10 minutes; first run downloads ~40 MB)

# %%
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from huggingface_hub import snapshot_download

from labs.week_21 import llamacpp as lc
from labs.week_21.llm_evals import write_wikitext_raw

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
MODEL_DIR = os.environ.get("MODEL_DIR") or snapshot_download("HuggingFaceTB/SmolLM2-135M-Instruct")
NAME = "smollm2-135m-instruct" if "MODEL_DIR" not in os.environ else Path(MODEL_DIR).name.lower()
THREADS = int(os.environ.get("THREADS", min(4, os.cpu_count() or 1)))

lc.ensure_llama_cpp()
lc.ensure_source()
print("llama.cpp:", lc.version())

# %% [markdown]
# ## 1. Convert: safetensors -> GGUF (F16)

# %%
t0 = time.perf_counter()
f16 = lc.convert_hf_to_gguf(MODEL_DIR, OUT / f"{NAME}-f16.gguf", outtype="f16")
print(f"{f16.name}: {f16.stat().st_size / 2**20:.1f} MiB ({time.perf_counter() - t0:.1f} s)")

# %% [markdown]
# ## 2. Quantize: Q8_0 and Q4_K_M

# %%
results: dict[str, dict] = {"F16": {"file": f16, "file_mib": f16.stat().st_size / 2**20}}
for qtype in ("Q8_0", "Q4_K_M"):
    out = OUT / f"{NAME}-{qtype}.gguf"
    info = lc.quantize(f16, out, qtype, threads=THREADS)
    results[qtype] = {"file": out, "file_mib": out.stat().st_size / 2**20, **info}
    print(f"{qtype}: {info}")

# %% [markdown]
# ## 3. Importance matrix from calibration text, then Q4_K_M again
# Calibration text = the WikiText-2 *train* split (never the test split we report perplexity on).

# %%
calib = write_wikitext_raw(OUT / "wiki.train.calib.txt", split="train", max_chars=400_000)
imat = lc.imatrix(f16, calib, OUT / f"{NAME}.imatrix.gguf", chunks=32, threads=THREADS)
out = OUT / f"{NAME}-Q4_K_M-imat.gguf"
info = lc.quantize(f16, out, "Q4_K_M", imatrix=imat, threads=THREADS)
results["Q4_K_M+imat"] = {"file": out, "file_mib": out.stat().st_size / 2**20, **info}
print(f"imatrix: {imat.name} ({imat.stat().st_size / 1024:.0f} KiB)")

# %% [markdown]
# ## 4. A greedy completion from each file

# %%
for label, r in results.items():
    res = lc.run(
        [
            lc.tool("llama-completion"),
            "-m",
            str(r["file"]),
            "-p",
            "The three primary colors are",
            "-n",
            "20",
            "--temp",
            "0",
            "-t",
            str(THREADS),
            "-no-cnv",
            "--no-display-prompt",
        ]
    )
    print(f"  {label:12s} -> {res.stdout.strip()!r}")

# %% [markdown]
# ## 5. Speed (llama-bench) and quality (llama-perplexity on WikiText-2 test)
# pp = prompt processing (prefill) tokens/s, tg = text generation (decode) tokens/s.

# %%
wiki = write_wikitext_raw(OUT / "wiki.test.raw", split="test")
for label, r in results.items():
    r.update(lc.bench(r["file"], n_prompt=256, n_gen=64, threads=THREADS, reps=5))
    r["ppl"], r["ppl_err"] = lc.perplexity(r["file"], wiki, ctx=512, chunks=16, threads=THREADS)

print("\n| file | MiB | pp256 t/s | tg64 t/s | PPL (16 x 512 tokens) |")
print("|---|---:|---:|---:|---:|")
for label, r in results.items():
    print(
        f"| {label} | {r['file_mib']:.1f} | {r['pp_tps']} | {r['tg_tps']} | "
        f"{r['ppl']:.3f} +/- {r['ppl_err']:.3f} |"
    )
(OUT / "day104_llama_cpp.json").write_text(
    json.dumps({k: {**v, "file": str(v["file"])} for k, v in results.items()}, indent=2)
)
