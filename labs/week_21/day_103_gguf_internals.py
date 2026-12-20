# %% [markdown]
# # Day 103 - GGUF internals: read a real file byte by byte
#
# We download a community GGUF of SmolLM2-135M-Instruct (bartowski's Q4_K_M, quantized
# with an importance matrix), parse it with a 150-line pure-Python reader
# (`gguf_tools.py`), check every field against the official `gguf` package, and
# dequantize a Q4_K super-block by hand.
#
# Run: uv run python labs/week_21/day_103_gguf_internals.py   (~10 s after a 105 MB download)

# %%
from __future__ import annotations

from pathlib import Path

import gguf
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from labs.week_21.gguf_tools import (
    GGML_TYPES,
    bits_per_weight,
    dequantize_q4_k,
    read_gguf,
    read_tensor_bytes,
    type_summary,
)

path = hf_hub_download("bartowski/SmolLM2-135M-Instruct-GGUF", "SmolLM2-135M-Instruct-Q4_K_M.gguf")
print(f"{Path(path).name}: {Path(path).stat().st_size:,} bytes")

# %% [markdown]
# ## 1. The first 24 bytes: magic, version, tensor count, metadata count

# %%
head = Path(path).read_bytes()[:24]
print(" ".join(f"{b:02x}" for b in head))
print(
    f"magic={head[:4]!r} version={int.from_bytes(head[4:8], 'little')} "
    f"n_tensors={int.from_bytes(head[8:16], 'little')} n_kv={int.from_bytes(head[16:24], 'little')}"
)

# %% [markdown]
# ## 2. Metadata: everything llama.cpp needs to rebuild the model without config.json

# %%
g = read_gguf(path, skip_arrays_longer_than=16)
for key, value in g.metadata.items():
    if key == "tokenizer.chat_template":
        value = value[:60].replace("\n", "\\n") + "..."
    print(f"  {key:42s} {value!r}")

# %% [markdown]
# ## 3. Tensor infos, alignment and the data section

# %%
print(
    f"\nalignment={g.alignment}  data section starts at byte {g.data_offset:,} "
    f"({g.data_offset / Path(path).stat().st_size:.1%} of the file is header+metadata)"
)
print(
    f"\n{'tensor':28s} {'ggml shape (ne0, ne1)':>22s} {'type':>5s} {'offset':>12s} {'bytes':>10s}"
)
for t in g.tensors:
    if t.name.startswith("blk.0.") or not t.name.startswith("blk."):
        print(f"{t.name:28s} {t.shape!s:>22s} {t.type_name:>5s} {t.offset:>12,} {t.n_bytes:>10,}")
assert all(t.offset % g.alignment == 0 for t in g.tensors)

print(f"\n{'type':6s} {'tensors':>8s} {'params':>12s} {'MiB':>8s} {'bits/weight':>12s}")
for name, count, params, nbytes in type_summary(g):
    print(f"{name:6s} {count:8d} {params:12,} {nbytes / 2**20:8.2f} {8 * nbytes / params:12.2f}")
print(f"whole file: {bits_per_weight(g):.2f} bits per weight")

# %% [markdown]
# ## 4. Why is a "Q4_K_M" file mostly Q5_0?
# k-quant super-blocks hold 256 weights *along a row* (ne0). SmolLM2-135M's hidden size is 576,
# which is not a multiple of 256, so every tensor whose rows are 576 long falls back to a
# 32-weight legacy type. Only ffn_down (rows of 1536 = 6 x 256) can use Q4_K/Q6_K.

# %%
fallback = [t for t in g.tensors if len(t.shape) == 2 and t.shape[0] % 256]
kquant = [t for t in g.tensors if GGML_TYPES[t.ggml_type][1] == 256]
print(
    f"2-D tensors with ne0 % 256 != 0: {len(fallback)} (types: "
    f"{sorted({t.type_name for t in fallback})})"
)
print(
    f"tensors stored as k-quants: {len(kquant)}, all of them: {sorted({t.name.split('.')[-2] for t in kquant})}"
)

# %% [markdown]
# ## 5. Dequantize a Q4_K tensor by hand and compare
# (a) against the official `gguf` package, (b) against the original BF16 weights.

# %%
t = next(t for t in g.tensors if t.type_name == "Q4_K")
raw = read_tensor_bytes(path, g, t)
mine = dequantize_q4_k(raw).reshape(t.shape[1], t.shape[0])  # numpy order: [ne1, ne0]
ref_pkg = gguf.quants.dequantize(raw.reshape(t.shape[1], -1), gguf.GGMLQuantizationType.Q4_K)
print(
    f"{t.name}: {raw.size:,} bytes -> {mine.shape}, max |mine - gguf package| = "
    f"{np.abs(mine - ref_pkg).max()}"
)

block = raw[:144]
print(
    f"first super-block: d={block[0:2].view(np.float16)[0]:.6f} "
    f"dmin={block[2:4].view(np.float16)[0]:.6f} scales(12B)={block[4:16].tolist()}"
)

layer = int(t.name.split(".")[1])
st_path = hf_hub_download("HuggingFaceTB/SmolLM2-135M-Instruct", "model.safetensors")
with safe_open(st_path, framework="pt") as f:
    w = f.get_tensor(f"model.layers.{layer}.mlp.down_proj.weight").to(torch.float32).numpy()
rel = np.linalg.norm(mine - w) / np.linalg.norm(w)
print(
    f"HF weight {w.shape} vs dequantized Q4_K: relative error {rel:.4f}, "
    f"SQNR {20 * np.log10(1 / rel):.1f} dB"
)
