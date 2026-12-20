"""Round-to-nearest (RTN) weight-only post-training quantization of a PyTorch LLM (Day 102).

This is "fake" (simulated) quantization: weights are quantized to INT-b codes and immediately
dequantized back to FP32, so the model runs with exactly the values a real INT-b kernel would
see, but without the memory or speed benefit. It is the standard way to measure the *quality*
cost of a quantization scheme before investing in kernels.
"""

from __future__ import annotations

import torch
from torch import nn


@torch.no_grad()
def fake_quantize_weight(
    w: torch.Tensor, bits: int, group_size: int | None = None, symmetric: bool = True
) -> torch.Tensor:
    """Quantize-dequantize a Linear weight [out, in] with one scale per (row, group)."""
    out_f, in_f = w.shape
    gs = group_size or in_f
    if in_f % gs:
        raise ValueError(f"in_features={in_f} is not divisible by group_size={gs}")
    g = w.float().reshape(out_f, in_f // gs, gs)
    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        scale = g.abs().amax(dim=-1, keepdim=True) / qmax
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        q = torch.clamp(torch.round(g / scale), -qmax, qmax)
        w_hat = q * scale
    else:
        qmax = 2**bits - 1
        lo = g.amin(dim=-1, keepdim=True).clamp(max=0)
        hi = g.amax(dim=-1, keepdim=True).clamp(min=0)
        scale = (hi - lo) / qmax
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        zp = torch.round(-lo / scale)
        q = torch.clamp(torch.round(g / scale) + zp, 0, qmax)
        w_hat = (q - zp) * scale
    return w_hat.reshape(out_f, in_f).to(w.dtype)


@torch.no_grad()
def quantize_linear_layers(
    model: nn.Module,
    bits: int,
    group_size: int | None = None,
    symmetric: bool = True,
    skip: tuple[str, ...] = ("lm_head",),
) -> dict:
    """Replace every nn.Linear weight (except names containing ``skip``) by its RTN version.

    Embeddings and the output head are left alone by default: they are commonly kept at higher
    precision, and in SmolLM2 the head is tied to (shares memory with) the embedding matrix.
    """
    n_layers = n_params = 0
    storage_bits = 0.0  # INT-b codes plus one FP16 scale (and zero-point if asymmetric) per group
    sq_err = sq_norm = 0.0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and not any(s in name for s in skip):
            w = module.weight
            w_hat = fake_quantize_weight(w, bits, group_size, symmetric)
            sq_err += float(((w.float() - w_hat.float()) ** 2).sum())
            sq_norm += float((w.float() ** 2).sum())
            w.copy_(w_hat)
            n_layers += 1
            n_params += w.numel()
            n_groups = w.numel() / (group_size or w.shape[1])
            storage_bits += w.numel() * bits + n_groups * (16 if symmetric else 32)
    return {
        "layers": n_layers,
        "params": n_params,
        "rel_error": (sq_err / sq_norm) ** 0.5,
        "bits_per_weight": storage_bits / n_params if n_params else 0.0,
    }
