"""Back-of-the-envelope capacity and cost maths for LLM serving (Days 112 and 115).

Every function here is a first-order model: it tells you which resource runs out first
(memory capacity, memory bandwidth or compute) and roughly what a token costs. Real engines land
below these numbers; measure, then use the model to explain what you measured.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

GIB = 1024**3


@dataclass(frozen=True)
class ModelShape:
    name: str
    params: float  # total parameters
    layers: int
    kv_heads: int
    head_dim: int

    def kv_bytes_per_token(self, bytes_per_elem: float = 2.0) -> float:
        """K and V, for every layer, for every KV head: 2 * L * H_kv * d_head * bytes."""
        return 2 * self.layers * self.kv_heads * self.head_dim * bytes_per_elem


@dataclass(frozen=True)
class Accelerator:
    name: str
    memory_gib: float
    bandwidth_gbs: float  # GB/s (10^9 bytes per second), as on spec sheets
    dense_tflops_16: float  # dense FP16/BF16 tensor TFLOPS (no sparsity)


# Shapes from each model's config.json (num_hidden_layers, num_key_value_heads, head_dim).
SMOLLM2_135M = ModelShape("SmolLM2-135M", 134.5e6, 30, 3, 64)
LLAMA31_8B = ModelShape("Llama-3.1-8B", 8.03e9, 32, 8, 128)
LLAMA31_70B = ModelShape("Llama-3.1-70B", 70.6e9, 80, 8, 128)

# Vendor spec-sheet figures (memory, peak memory bandwidth, dense FP16/BF16 tensor TFLOPS).
GPUS = {
    "T4": Accelerator("NVIDIA T4", 16, 320, 65),
    "A10": Accelerator("NVIDIA A10", 24, 600, 125),
    "A100-80GB-PCIe": Accelerator("NVIDIA A100 80GB PCIe", 80, 1935, 312),
    "H100-NVL": Accelerator("NVIDIA H100 NVL", 94, 3900, 835),
    "H100-SXM": Accelerator("NVIDIA H100 SXM", 80, 3350, 989),
    "H200": Accelerator("NVIDIA H200", 141, 4800, 989),
    "MI300X": Accelerator("AMD Instinct MI300X", 192, 5300, 1307),
}


def weight_bytes(params: float, bits_per_weight: float) -> float:
    return params * bits_per_weight / 8


def kv_cache_tokens(
    acc_memory_bytes: float,
    weights: float,
    kv_per_token: float,
    utilisation: float = 0.9,
    activation_reserve: float = 0.0,
) -> int:
    """Tokens of KV cache that fit after weights (vLLM's --gpu-memory-utilization idea)."""
    free = acc_memory_bytes * utilisation - weights - activation_reserve
    if free <= 0:
        return 0
    return int(free // kv_per_token)


def max_concurrent_sequences(kv_tokens: int, context_len: int) -> int:
    return kv_tokens // context_len if context_len > 0 else 0


def decode_step_seconds(
    acc: Accelerator,
    weights: float,
    batch: int,
    context_len: int,
    kv_per_token: float,
    params: float,
    efficiency: float = 1.0,
) -> float:
    """Roofline time for one decode step of `batch` sequences.

    Memory: read every weight once plus each sequence's KV cache. Compute: ~2 FLOPs per
    parameter per token. The step takes whichever is slower; `efficiency` < 1 derates both.
    """
    mem_s = (weights + batch * context_len * kv_per_token) / (acc.bandwidth_gbs * 1e9)
    flop_s = 2 * params * batch / (acc.dense_tflops_16 * 1e12)
    return max(mem_s, flop_s) / efficiency


def decode_tokens_per_second(
    acc: Accelerator,
    weights: float,
    batch: int,
    context_len: int,
    kv_per_token: float,
    params: float,
    efficiency: float = 1.0,
) -> float:
    step = decode_step_seconds(acc, weights, batch, context_len, kv_per_token, params, efficiency)
    return batch / step


def critical_batch(acc: Accelerator, weights: float, params: float) -> float:
    """Batch size where weight-read time equals compute time (ignoring KV reads)."""
    return weights / (acc.bandwidth_gbs * 1e9) / (2 * params / (acc.dense_tflops_16 * 1e12))


def cost_per_million_tokens(price_per_hour: float, tokens_per_second: float) -> float:
    if tokens_per_second <= 0:
        return math.inf
    return price_per_hour / (tokens_per_second * 3600) * 1e6


def tokens_per_second_per_dollar(price_per_hour: float, tokens_per_second: float) -> float:
    """Tokens per second you buy with one dollar per hour of spend."""
    return tokens_per_second / price_per_hour


def replicas_needed(peak_rps: float, per_replica_rps: float, headroom: float = 0.7) -> int:
    """Replicas so that each runs at no more than `headroom` of its measured capacity."""
    if per_replica_rps <= 0 or not 0 < headroom <= 1:
        raise ValueError("per_replica_rps must be > 0 and 0 < headroom <= 1")
    return max(1, math.ceil(peak_rps / (per_replica_rps * headroom)))


def cold_start_seconds(
    model_bytes: float,
    pull_gbps: float,
    load_gbps: float,
    container_start_s: float = 5.0,
    warmup_s: float = 0.0,
    cached: bool = False,
) -> dict:
    """Scale-from-zero budget: start the container, fetch the weights, load them, warm up.

    pull_gbps is network gigabits per second; load_gbps is disk/PCIe gigabytes per second.
    """
    pull = 0.0 if cached else model_bytes * 8 / (pull_gbps * 1e9)
    load = model_bytes / (load_gbps * 1e9)
    return {
        "container_s": container_start_s,
        "pull_s": pull,
        "load_s": load,
        "warmup_s": warmup_s,
        "total_s": container_start_s + pull + load + warmup_s,
    }


def effective_bandwidth_gbs(model_bytes: float, decode_tokens_per_s: float) -> float:
    """Single-stream decode reads ~all weights per token, so bytes x tok/s ~ achieved bandwidth."""
    return model_bytes * decode_tokens_per_s / 1e9
