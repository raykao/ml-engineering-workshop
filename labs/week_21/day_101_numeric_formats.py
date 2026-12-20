# %% [markdown]
# # Day 101 — Numeric formats and quantization math
#
# Reference solution for the Day 101 lab:
#
#     uv run python labs/week_21/day_101_numeric_formats.py
#
# 1. Look at the bits of FP32, FP16, BF16 and FP8 (E4M3, E5M2) values.
# 2. Quantize by hand: scale, zero-point, symmetric vs asymmetric.
# 3. Quantize a real SmolLM2-135M weight matrix per-tensor, per-channel and per-group, in INT8,
#    INT4 and FP8, and compare the errors.
# 4. Pack two INT4 codes into one byte, the way real kernels store them.

# %%
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from labs.week_21.numerics import (
    bits_per_weight,
    compute_qparams,
    dequantize,
    fake_quantize,
    float_bits,
    format_summary,
    quant_error,
    quantize,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"

# %% [markdown]
# ## Step 1 — Bit layouts and ranges

# %%
print(f"{'format':9} {'layout':32} {'max':>12} {'min normal':>12} {'eps':>10}")
for fmt in ["fp32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2"]:
    s = format_summary(fmt)
    print(f"{fmt:9} {s['layout']:32} {s['max']:12.4g} {s['min_normal']:12.4g} {s['eps']:10.3g}")

print()
for value in [0.1, 3.14159, 300.0, 70000.0]:
    for fmt in ["fp32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2"]:
        b = float_bits(value, fmt)
        print(
            f"{value:>9} {fmt:9} {b['sign']} {b['exponent']:>8} {b['mantissa']:<23} "
            f"-> stored {b['stored']:.6g}"
        )
    print()

# %% [markdown]
# ## Step 2 — Quantization by hand

# %%
x = np.array([-1.0, 0.0, 0.5, 3.0])
for symmetric in (False, True):
    scale, zp = compute_qparams(x, bits=8, symmetric=symmetric)
    q = quantize(x, scale, zp, 8, symmetric)
    x_hat = dequantize(q, scale, zp)
    kind = "symmetric " if symmetric else "asymmetric"
    print(
        f"{kind}: scale={float(scale):.5f} zero_point={int(zp):3d} q={q.tolist()} "
        f"x_hat={[round(float(v), 4) for v in x_hat]}"
    )

# %% [markdown]
# ## Step 3 — A real weight matrix: granularity and format
#
# We read one tensor straight from the safetensors file (no model needed).

# %%
path = hf_hub_download(MODEL_ID, "model.safetensors")
name = "model.layers.0.mlp.down_proj.weight"
with safe_open(path, framework="pt") as f:  # stored as BF16, which NumPy has no dtype for
    w = f.get_tensor(name).to(torch.float32).numpy()  # [out_features=576, in_features=1536]
print(f"{name}: shape={w.shape} absmax={np.abs(w).max():.3f} std={w.std():.4f}")

row_absmax = np.abs(w).max(axis=1)
print(
    f"per-row absmax: median={np.median(row_absmax):.3f} max={row_absmax.max():.3f} "
    f"(ratio {row_absmax.max() / np.median(row_absmax):.1f}x)"
)

rows = []
for bits in (8, 4):
    for gran, gs in [("tensor", None), ("channel", None), ("group", 128), ("group", 32)]:
        w_hat = fake_quantize(w, bits, symmetric=True, granularity=gran, group_size=gs)
        e = quant_error(w, w_hat)
        label = f"INT{bits} {gran}" + (f" g{gs}" if gs else "")
        bpw = bits_per_weight(bits, gs if gran == "group" else None, True, w.shape[1])
        if gran == "tensor":
            bpw = float(bits)
        rows.append((label, bpw, e))

# FP8 E4M3 with one per-tensor scale (how FP8 weights are usually stored)
s = np.abs(w).max() / 448.0
w_fp8 = (torch.from_numpy(w / s).to(torch.float8_e4m3fn).to(torch.float32).numpy()) * s
rows.append(("FP8 E4M3 tensor", 8.0, quant_error(w, w_fp8)))

print(f"\n{'scheme':22} {'bits/weight':>11} {'rel error':>10} {'SQNR dB':>8}")
for label, bpw, e in rows:
    print(f"{label:22} {bpw:11.2f} {e['rel_error']:10.4f} {e['sqnr_db']:8.1f}")

# %% [markdown]
# ## Step 4 — Pack two INT4 codes per byte
#
# Symmetric INT4 codes live in [-7, 7]. Store them offset by +8 as unsigned nibbles [1, 15].

# %%
codes = np.array([-7, 3, 0, 7, -1, 5], dtype=np.int8)
nibbles = (codes + 8).astype(np.uint8)
packed = (nibbles[0::2] | (nibbles[1::2] << 4)).astype(np.uint8)
unpacked = np.empty_like(nibbles)
unpacked[0::2], unpacked[1::2] = packed & 0x0F, packed >> 4
assert np.array_equal(unpacked.astype(np.int8) - 8, codes)
print(f"codes={codes.tolist()} -> packed bytes={[f'0x{b:02x}' for b in packed]} (3 bytes, not 6)")

# %% [markdown]
# ## Plot — weight distribution and the INT4 grid

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].hist(w.ravel(), bins=200, log=True)
axes[0].set_title(f"{name}\n(log-scale counts: a narrow bulk plus rare outliers)")
row = int(np.argmax(row_absmax))
w_row = w[row]
w4 = fake_quantize(w, 4, True, "channel")[row]
axes[1].scatter(w_row[:400], w4[:400], s=4)
axes[1].set_xlabel("original weight")
axes[1].set_ylabel("INT4 per-channel dequantized")
axes[1].set_title(f"row {row}: only 15 levels are available")
fig.tight_layout()
fig.savefig(OUT / "day101_weights.png", dpi=120)
print(f"saved {OUT / 'day101_weights.png'}")
