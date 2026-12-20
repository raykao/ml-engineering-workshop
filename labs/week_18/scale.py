"""Memory, compute and cost estimates for fine-tuning jobs (Day 89).

Rules of thumb, not a profiler: they get you within ~20-30% and, more importantly, tell you which
term dominates (weights, optimizer state, activations or logits) and therefore which knob to turn.

Sources: ZeRO paper (Rajbhandari et al. 2020) for the 16 bytes/parameter of mixed-precision Adam;
Korthikanti et al. 2022 for the 34*s*b*h bytes of activations per transformer layer; Kaplan et
al. 2020 for 6*N*T training FLOPs (floating-point operations).
"""

from __future__ import annotations

from dataclasses import dataclass

GB = 1e9


@dataclass(frozen=True)
class ModelShape:
    name: str
    params: float          # total parameters
    layers: int
    hidden: int
    vocab: int
    lora_params: float = 0.0   # trainable adapter parameters (r=16, all linear layers)
    tied_embeddings: bool = True

    @property
    def embedding_params(self) -> float:
        return self.vocab * self.hidden * (1 if self.tied_embeddings else 2)


# Approximate published shapes (config.json on the Hugging Face Hub).
SMOLLM2_135M = ModelShape("SmolLM2-135M", 134.5e6, 30, 576, 49_152, 2.44e6)  # LoRA r=8
QWEN3_1_7B = ModelShape("Qwen3-1.7B", 1.72e9, 28, 2048, 151_936, 17.4e6)
QWEN3_8B = ModelShape("Qwen3-8B", 8.19e9, 36, 4096, 151_936, 43.6e6, tied_embeddings=False)
LLAMA_70B = ModelShape("Llama-3.1-70B", 70.6e9, 80, 8192, 128_256, 207e6, tied_embeddings=False)

# Bytes per parameter for the model states (weights, gradients, optimizer) by method.
# full: bf16 weights 2 + bf16 grads 2 + fp32 master weights 4 + Adam m and v 4+4 = 16.
BYTES_PER_PARAM = {"full": (2, 2, 12), "lora": (2, 0, 0), "qlora": (0.53, 0, 0)}
ADAPTER_BYTES = 16          # trainable adapter params pay the full mixed-precision Adam price


def model_state_bytes(m: ModelShape, method: str = "full", zero_stage: int = 0,
                      n_gpus: int = 1) -> dict[str, float]:
    """Per-GPU bytes for weights, gradients and optimizer states.

    ZeRO stage 1 shards optimizer states across n_gpus, stage 2 also gradients, stage 3 also the
    weights. FSDP FULL_SHARD ~ ZeRO-3; FSDP SHARD_GRAD_OP ~ ZeRO-2. NF4 (QLoRA) costs ~0.5 bytes
    per weight plus ~0.03 for quantization constants with double quantization.
    """
    w, g, o = BYTES_PER_PARAM[method]
    weights, grads, optim = m.params * w, m.params * g, m.params * o
    if method == "qlora":
        weights += m.embedding_params * (2 - w)
    if method in ("lora", "qlora"):
        weights += m.lora_params * 2
        grads += m.lora_params * 2
        optim += m.lora_params * 12
    shard = lambda x, stage: x / n_gpus if zero_stage >= stage else x
    return {"weights": shard(weights, 3), "grads": shard(grads, 2), "optimizer": shard(optim, 1)}


def activation_bytes(m: ModelShape, seq_len: int, micro_batch: int,
                     checkpointing: bool = False) -> dict[str, float]:
    """Activation memory per GPU for one micro-batch (bf16, FlashAttention-style attention).

    Without checkpointing every layer keeps ~34*s*b*h bytes for the backward pass. With full
    activation checkpointing only each layer's input (2*s*b*h bytes) is kept and one layer is
    recomputed at a time. The fp32 logits (s*b*vocab*4 bytes, plus the same again for their
    gradient) are often the single largest tensor for big-vocabulary models.
    """
    sbh = seq_len * micro_batch * m.hidden
    layers = m.layers * 2 * sbh + 34 * sbh if checkpointing else m.layers * 34 * sbh
    logits = seq_len * micro_batch * m.vocab * 4 * 2
    return {"activations": layers, "logits": logits}


def training_memory_gb(m: ModelShape, method: str = "full", seq_len: int = 1024,
                       micro_batch: int = 1, checkpointing: bool = True, zero_stage: int = 0,
                       n_gpus: int = 1, overhead: float = 1.1) -> dict[str, float]:
    """Everything together, in GB, with a 10% allowance for CUDA context and fragmentation."""
    parts = {**model_state_bytes(m, method, zero_stage, n_gpus),
             **activation_bytes(m, seq_len, micro_batch, checkpointing)}
    out = {k: v / GB for k, v in parts.items()}
    out["total"] = sum(out.values()) * overhead
    return out


def training_flops(m: ModelShape, tokens: float, method: str = "full",
                   checkpointing: bool = True) -> float:
    """~6*N*T for full fine-tuning: 2NT forward + 4NT backward (activation + weight gradients).

    LoRA skips the weight gradients of the frozen base (~2NT), so ~4NT. Activation checkpointing
    recomputes the forward pass: add 2NT.
    """
    per_token = 6 if method == "full" else 4
    if checkpointing:
        per_token += 2
    return per_token * m.params * tokens


PEAK_BF16_TFLOPS = {"T4": 65, "L4": 121, "A10G": 125, "A100": 312, "H100": 989}  # dense, no sparsity


def training_hours(flops: float, gpu: str, n_gpus: int = 1, mfu: float = 0.35) -> float:
    """Wall-clock hours at a given model FLOPs utilisation (MFU); 30-45% is typical when tuned."""
    return flops / (PEAK_BF16_TFLOPS[gpu] * 1e12 * mfu * n_gpus) / 3600


def cost_usd(hours: float, price_per_gpu_hour: float, n_gpus: int = 1,
             overhead_factor: float = 1.5) -> float:
    """Cost including setup, evaluation, checkpointing and the run you will have to redo."""
    return hours * price_per_gpu_hour * n_gpus * overhead_factor
