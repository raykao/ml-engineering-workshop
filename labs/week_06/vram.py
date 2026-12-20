"""Training and inference memory arithmetic (Day 28; reused for FSDP on Day 39).

All sizes are decimal gigabytes (1 GB = 1e9 bytes) unless a name says GiB, because that is how
accelerator vendors quote memory. Estimates are *lower bounds*: allocator fragmentation, the CUDA
context (~0.5-1 GB) and temporary buffers come on top.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

BYTES_PER_ELEMENT = {"fp32": 4, "tf32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": 0.5}

# Accelerator memory in GB as listed in Azure's VM-size documentation (per GPU).
GPU_MEMORY_GB = {
    "NVIDIA T4": 16,
    "NVIDIA V100 (NCv3)": 16,
    "NVIDIA A100 40GB (ND A100 v4)": 40,
    "NVIDIA A100 80GB (NC A100 v4, NDm A100 v4)": 80,
    "NVIDIA H100 80GB (ND H100 v5)": 80,
    "NVIDIA H100 NVL 94GB (NCads H100 v5)": 94,
    "NVIDIA H200 141GB (ND H200 v5)": 141,
    "AMD MI300X 192GB (ND MI300X v5)": 192,
}

# Bytes per parameter for each precision recipe, before optimizer state.
_RECIPES = {
    # everything fp32: 4 (weights) + 4 (grads)
    "fp32": {"weights": 4, "grads": 4},
    # fp16/bf16 weights and grads plus an fp32 master copy of the weights (Megatron/DeepSpeed style)
    "mixed": {"weights": 2, "grads": 2, "master": 4},
    # everything in bf16, no master copy (cheap, but small updates can be lost to rounding)
    "bf16": {"weights": 2, "grads": 2},
}
_OPTIMIZER_STATE_BYTES = {
    "adam": {"fp32": 8, "mixed": 8, "bf16": 4},  # two moments, fp32 except in pure bf16
    "sgd_momentum": {"fp32": 4, "mixed": 4, "bf16": 2},
    "sgd": {"fp32": 0, "mixed": 0, "bf16": 0},
}


@dataclass(frozen=True)
class TrainingMemory:
    """Memory in GB for one replica of a model."""

    weights: float
    master_weights: float
    gradients: float
    optimizer_state: float
    activations: float

    @property
    def model_states(self) -> float:
        return self.weights + self.master_weights + self.gradients + self.optimizer_state

    @property
    def total(self) -> float:
        return self.model_states + self.activations


def training_memory(
    n_params: float, recipe: str = "mixed", optimizer: str = "adam", activations_gb: float = 0.0
) -> TrainingMemory:
    """Memory for weights + gradients + optimizer state (+ a caller-supplied activation figure)."""
    if recipe not in _RECIPES or optimizer not in _OPTIMIZER_STATE_BYTES:
        raise ValueError(
            f"recipe must be one of {list(_RECIPES)}, optimizer one of {list(_OPTIMIZER_STATE_BYTES)}"
        )
    r = _RECIPES[recipe]
    gb = n_params / 1e9
    return TrainingMemory(
        weights=gb * r["weights"],
        master_weights=gb * r.get("master", 0),
        gradients=gb * r["grads"],
        optimizer_state=gb * _OPTIMIZER_STATE_BYTES[optimizer][recipe],
        activations=activations_gb,
    )


def bytes_per_param(recipe: str = "mixed", optimizer: str = "adam") -> float:
    """Bytes of model state (weights, master copy, gradients, optimizer) per parameter."""
    return training_memory(1e9, recipe, optimizer).model_states


def inference_memory_gb(n_params: float, dtype: str = "bf16", overhead: float = 0.0) -> float:
    """Weights only (Month 5 adds the KV cache). ``overhead`` is a fractional safety margin."""
    return n_params * BYTES_PER_ELEMENT[dtype] / 1e9 * (1 + overhead)


def transformer_activation_gb(
    batch: int, seq: int, hidden: int, layers: int, heads: int, recompute: bool = False
) -> float:
    """Approximate activation memory for a 16-bit transformer, no recomputation.

    Per layer: ``s * b * h * (34 + 5 * a * s / h)`` bytes (Korthikanti et al. 2022). With full
    activation recomputation only each layer's input (``2 * s * b * h`` bytes) is kept.
    """
    if recompute:
        return layers * 2 * seq * batch * hidden / 1e9
    per_layer = seq * batch * hidden * (34 + 5 * heads * seq / hidden)
    return layers * per_layer / 1e9


def sharded_per_gpu(mem: TrainingMemory, n_gpus: int, stage: int = 3) -> float:
    """Per-GPU GB under ZeRO/FSDP-style sharding of model states (Day 39).

    stage 1 shards the optimizer state, including the fp32 master copy of the weights (as in the ZeRO
    paper, where the 12 bytes of "optimizer state" are master weights plus both Adam moments); stage 2
    also the gradients; stage 3 (FSDP full shard) also the low-precision weights. Activations are not
    sharded by data parallelism: every GPU runs its own batch.
    """
    opt = (mem.optimizer_state + mem.master_weights) / n_gpus if stage >= 1 else (
        mem.optimizer_state + mem.master_weights)
    grads = mem.gradients / n_gpus if stage >= 2 else mem.gradients
    w = mem.weights / n_gpus if stage >= 3 else mem.weights
    return w + grads + opt + mem.activations


def fits(total_gb: float, gpu: str, headroom: float = 0.9) -> bool:
    """Does ``total_gb`` fit in ``headroom`` x the GPU's memory?"""
    return total_gb <= GPU_MEMORY_GB[gpu] * headroom


def measure_state_bytes_per_param(
    model: nn.Module, optimizer_cls: type[torch.optim.Optimizer], n_in: int
) -> dict[str, float]:
    """Run one fp32 step and count the bytes actually held for weights, grads and optimizer state."""
    opt = optimizer_cls(model.parameters(), lr=1e-3)
    model(torch.randn(8, n_in)).sum().backward()
    opt.step()
    n = sum(p.numel() for p in model.parameters())
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    grads = sum(p.grad.numel() * p.grad.element_size() for p in model.parameters())
    state = sum(
        t.numel() * t.element_size()
        for per_param in opt.state.values()
        for t in per_param.values()
        if torch.is_tensor(t) and t.ndim > 0  # skip the scalar step counter
    )
    return {
        "params": n,
        "weights": weights / n,
        "grads": grads / n,
        "optimizer_state": state / n,
        "total": (weights + grads + state) / n,
    }
