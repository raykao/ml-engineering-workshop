# %% [markdown]
# # Day 108 (part 2) - ONNX Runtime GenAI: export to ONNX INT4 and generate on CPU
#
# The model builder in `onnxruntime-genai` turns a Hugging Face checkpoint into an ONNX graph
# with fused attention, a KV cache and INT4 weight-only quantization (MatMulNBits), plus a
# `genai_config.json` that the runtime reads. Then a few lines of Python generate text.
#
# onnxruntime-genai isn't in the course's pyproject (it's only needed today), so run it as an
# overlay:
#   uv run --with onnxruntime-genai python labs/week_22/day_108_onnx_genai.py   (~1-2 minutes)
# MODEL_DIR=~/ml-lab/models/triage-merged substitutes your merged Month 5 model.

# %%
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import onnxruntime_genai as og
from huggingface_hub import snapshot_download

HERE = Path(__file__).resolve().parent
OUT = HERE / "output" / "ort"
MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
SRC = Path(os.environ.get("MODEL_DIR") or snapshot_download(MODEL_ID)).expanduser()
DST = OUT / f"{SRC.name if os.environ.get('MODEL_DIR') else 'smollm2-135m'}-int4-cpu"
PROMPT = "Write a Python function that returns the n-th Fibonacci number, with a docstring."
MAX_NEW = 96

# %% [markdown]
# ## 1. Build: HF checkpoint -> ONNX INT4 for the CPU execution provider
# `-i` takes a local folder (or a float GGUF); `-m <hub id>` also works but asks for a HF token.

# %%
if not (DST / "genai_config.json").exists():
    t0 = time.perf_counter()
    cmd = [sys.executable, "-m", "onnxruntime_genai.models.builder", "-i", str(SRC),
           "-o", str(DST), "-p", "int4", "-e", "cpu", "-c", str(OUT / "cache")]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"built {DST.name} in {time.perf_counter() - t0:.1f} s")
size = sum(f.stat().st_size for f in DST.iterdir())
print(f"{DST.name}: {size / 2**20:.1f} MiB on disk")
cfg = json.loads((DST / "genai_config.json").read_text())
print("genai_config model.type:", cfg["model"]["type"], "| context_length:",
      cfg["model"]["context_length"])  # fmt: skip

# %% [markdown]
# ## 2. Generate greedily, timing prefill and decode separately

# %%
model = og.Model(str(DST))
tok = og.Tokenizer(model)
messages = json.dumps([{"role": "user", "content": PROMPT}])
text = tok.apply_chat_template(messages, add_generation_prompt=True)
ids = tok.encode(text)

params = og.GeneratorParams(model)
params.set_search_options(do_sample=False, max_length=len(ids) + MAX_NEW)
gen = og.Generator(model, params)
t0 = time.perf_counter()
gen.append_tokens(ids)  # prefill
out: list[int] = []
first = None
while not gen.is_done() and len(out) < MAX_NEW:
    gen.generate_next_token()
    out.append(int(gen.get_next_tokens()[0]))
    if first is None:
        first = time.perf_counter() - t0
total = time.perf_counter() - t0
decode_tps = (len(out) - 1) / (total - first) if len(out) > 1 else 0.0
print(f"prompt {len(ids)} tokens | {len(out)} new tokens | first token {first * 1000:.0f} ms | "
      f"decode {decode_tps:.1f} tok/s")  # fmt: skip
print(tok.decode(out)[:400])

report = {"model_dir": str(DST), "size_mib": round(size / 2**20, 1), "prompt_tokens": len(ids),
          "new_tokens": len(out), "ttft_ms": round(first * 1000), "decode_tok_s": round(decode_tps, 1),
          "text": tok.decode(out)}  # fmt: skip
(OUT / "day108_onnx_genai.json").write_text(json.dumps(report, indent=2))
