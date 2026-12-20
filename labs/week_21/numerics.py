"""Numeric formats and affine quantization from first principles (Day 101).

Two halves:

1. Bit layouts. ``float_bits`` asks PyTorch to store a value in FP32, FP16, BF16, FP8 E4M3 or
   FP8 E5M2 and splits the raw bits into sign, exponent and mantissa. ``decode_float`` does the
   inverse by hand, so you can check you understand the encoding.
2. Affine (scale + zero-point) integer quantization in NumPy: symmetric and asymmetric, at
   per-tensor, per-channel (per output row) and per-group granularity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class FloatFormat:
    name: str
    bits: int
    exponent_bits: int
    mantissa_bits: int
    bias: int
    dtype: torch.dtype
    int_view: torch.dtype


FORMATS: dict[str, FloatFormat] = {
    "fp32": FloatFormat("fp32", 32, 8, 23, 127, torch.float32, torch.int32),
    "fp16": FloatFormat("fp16", 16, 5, 10, 15, torch.float16, torch.int16),
    "bf16": FloatFormat("bf16", 16, 8, 7, 127, torch.bfloat16, torch.int16),
    "fp8_e4m3": FloatFormat("fp8_e4m3", 8, 4, 3, 7, torch.float8_e4m3fn, torch.uint8),
    "fp8_e5m2": FloatFormat("fp8_e5m2", 8, 5, 2, 15, torch.float8_e5m2, torch.uint8),
}


def float_bits(value: float, fmt: str) -> dict:
    """Store ``value`` in format ``fmt`` and return its raw bit fields and the stored value."""
    f = FORMATS[fmt]
    t = torch.tensor([value], dtype=torch.float32).to(f.dtype)
    raw = int(t.view(f.int_view).item()) & ((1 << f.bits) - 1)
    bitstring = format(raw, f"0{f.bits}b")
    return {
        "format": fmt,
        "stored": float(t.to(torch.float32).item()),
        "raw": raw,
        "bits": bitstring,
        "sign": bitstring[0],
        "exponent": bitstring[1 : 1 + f.exponent_bits],
        "mantissa": bitstring[1 + f.exponent_bits :],
    }


def decode_float(raw: int, fmt: str) -> float:
    """Decode raw bits by hand: (-1)^s * 2^(e - bias) * (1 + m / 2^M), with subnormals and specials.

    FP8 E4M3 here is the ``fn`` ("finite") variant used by NVIDIA and PyTorch: it has no
    infinities, and only S.1111.111 is NaN, which buys one extra binade of range (max 448).
    """
    f = FORMATS[fmt]
    sign = -1.0 if (raw >> (f.bits - 1)) & 1 else 1.0
    exp = (raw >> f.mantissa_bits) & ((1 << f.exponent_bits) - 1)
    man = raw & ((1 << f.mantissa_bits) - 1)
    exp_all_ones = exp == (1 << f.exponent_bits) - 1
    if fmt == "fp8_e4m3":
        if exp_all_ones and man == (1 << f.mantissa_bits) - 1:
            return float("nan")
    elif exp_all_ones:
        return sign * float("inf") if man == 0 else float("nan")
    if exp == 0:  # subnormal: no implicit leading 1, exponent fixed at 1 - bias
        return sign * (man / (1 << f.mantissa_bits)) * 2.0 ** (1 - f.bias)
    return sign * (1 + man / (1 << f.mantissa_bits)) * 2.0 ** (exp - f.bias)


def format_summary(fmt: str) -> dict:
    """Range and precision of a float format (largest finite, smallest normal, machine epsilon)."""
    f = FORMATS[fmt]
    info = torch.finfo(f.dtype)
    return {
        "format": fmt,
        "bits": f.bits,
        "layout": f"1 sign / {f.exponent_bits} exponent / {f.mantissa_bits} mantissa",
        "max": float(info.max),
        "min_normal": float(info.smallest_normal),
        "eps": float(info.eps),
    }


# ---------------------------------------------------------------------------------------------
# Affine integer quantization: x ≈ scale * (q - zero_point)
# ---------------------------------------------------------------------------------------------


def int_range(bits: int, symmetric: bool) -> tuple[int, int]:
    """Integer code range. Symmetric uses a signed range without the most negative code
    (e.g. INT8 -> [-127, 127]) so that +x and -x round to codes of equal magnitude."""
    if symmetric:
        return -(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1
    return 0, 2**bits - 1


def compute_qparams(
    x: np.ndarray, bits: int, symmetric: bool, axis: int | tuple[int, ...] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Scale and zero-point from the min/max of ``x`` reduced over ``axis`` (None = whole tensor)."""
    qmin, qmax = int_range(bits, symmetric)
    if symmetric:
        absmax = np.max(np.abs(x), axis=axis, keepdims=axis is not None)
        scale = absmax / qmax
        zero_point = np.zeros_like(scale)
    else:
        # Asymmetric ranges must include 0 so that exact zeros (padding, ReLU outputs) stay exact.
        xmin = np.minimum(np.min(x, axis=axis, keepdims=axis is not None), 0.0)
        xmax = np.maximum(np.max(x, axis=axis, keepdims=axis is not None), 0.0)
        scale = (xmax - xmin) / (qmax - qmin)
        zero_point = np.round(qmin - xmin / np.where(scale == 0, 1.0, scale))
    scale = np.where(scale == 0, 1.0, scale)  # an all-zero slice: any scale works
    return np.asarray(scale, dtype=np.float64), np.asarray(zero_point, dtype=np.float64)


def quantize(x: np.ndarray, scale, zero_point, bits: int, symmetric: bool) -> np.ndarray:
    """q = clamp(round(x / scale) + zero_point, qmin, qmax)."""
    qmin, qmax = int_range(bits, symmetric)
    return np.clip(np.round(x / scale) + zero_point, qmin, qmax).astype(np.int32)


def dequantize(q: np.ndarray, scale, zero_point) -> np.ndarray:
    """x_hat = scale * (q - zero_point)."""
    return (scale * (q.astype(np.float64) - zero_point)).astype(np.float32)


def fake_quantize(
    w: np.ndarray,
    bits: int,
    symmetric: bool = True,
    granularity: str = "tensor",
    group_size: int | None = None,
) -> np.ndarray:
    """Quantize then dequantize a 2-D weight matrix [out_features, in_features].

    granularity:
      - "tensor":  one scale for the whole matrix
      - "channel": one scale per output row (per output channel)
      - "group":   one scale per ``group_size`` consecutive input weights within each row
    """
    if w.ndim != 2:
        raise ValueError("expected a 2-D weight matrix [out, in]")
    if granularity == "tensor":
        s, z = compute_qparams(w, bits, symmetric, axis=None)
        return dequantize(quantize(w, s, z, bits, symmetric), s, z)
    if granularity == "channel":
        s, z = compute_qparams(w, bits, symmetric, axis=1)
        return dequantize(quantize(w, s, z, bits, symmetric), s, z)
    if granularity == "group":
        if not group_size or w.shape[1] % group_size:
            raise ValueError(f"in_features={w.shape[1]} must be divisible by group_size")
        g = w.reshape(w.shape[0], w.shape[1] // group_size, group_size)
        s, z = compute_qparams(g, bits, symmetric, axis=2)
        return dequantize(quantize(g, s, z, bits, symmetric), s, z).reshape(w.shape)
    raise ValueError(f"unknown granularity {granularity!r}")


def bits_per_weight(bits: int, group_size: int | None, symmetric: bool, n_in: int) -> float:
    """Storage cost per weight including FP16 scales (and zero-points) amortized over a group."""
    per_group = group_size or n_in
    overhead = 16 if symmetric else 16 + bits  # FP16 scale (+ an integer zero-point)
    return bits + overhead / per_group


def quant_error(w: np.ndarray, w_hat: np.ndarray) -> dict:
    """Mean squared error, relative Frobenius error and SQNR (signal-to-quantization-noise, dB)."""
    err = w.astype(np.float64) - w_hat.astype(np.float64)
    mse = float(np.mean(err**2))
    signal = float(np.mean(w.astype(np.float64) ** 2))
    return {
        "mse": mse,
        "rel_error": float(np.linalg.norm(err) / np.linalg.norm(w)),
        "sqnr_db": float(10 * np.log10(signal / mse)) if mse > 0 else float("inf"),
    }
