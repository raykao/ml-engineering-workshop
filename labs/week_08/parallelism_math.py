"""Day 39: back-of-envelope memory and communication math for scaling training.

    uv run python labs/week_08/parallelism_math.py

Builds on ``labs/week_06/vram.py`` (Day 28). Everything here is arithmetic, not a measurement, and
every figure is a lower bound: activations, fragmentation and the CUDA context come on top.
"""

from __future__ import annotations

import pandas as pd

from labs.week_06.vram import fits, sharded_per_gpu, training_memory

GPU = "NVIDIA H100 80GB (ND H100 v5)"
STAGES = {0: "DDP (replicate everything)", 1: "ZeRO-1 (shard optimizer)", 2: "ZeRO-2 (+ gradients)",
          3: "ZeRO-3 / FSDP (+ weights)"}


def ring_allreduce_gb(n_params: float, bytes_per_grad: int, n_gpus: int) -> float:
    """Bytes each GPU sends per step in a ring all-reduce of the gradients: 2 * (N-1)/N * size."""
    return 2 * (n_gpus - 1) / n_gpus * n_params * bytes_per_grad / 1e9


def memory_table(sizes_b: tuple[float, ...] = (1, 7, 13, 70), n_gpus: int = 8) -> pd.DataFrame:
    """Per-GPU model-state GB (mixed-precision Adam, activations excluded) for each sharding stage."""
    rows = []
    for b in sizes_b:
        mem = training_memory(b * 1e9, "mixed", "adam")
        row = {"params": f"{b:g}B", "unsharded GB": round(mem.model_states, 1)}
        for stage, name in STAGES.items():
            gb = sharded_per_gpu(mem, n_gpus, stage)
            row[f"{name.split(' ')[0]}"] = f"{gb:.0f}{'' if fits(gb, GPU) else ' X'}"
        rows.append(row)
    return pd.DataFrame(rows)


def tensor_pipeline_per_gpu_gb(n_params: float, tensor_parallel: int, pipeline_parallel: int,
                               data_parallel: int = 1, zero_stage: int = 0) -> float:
    """Model-state GB per GPU: tensor and pipeline parallelism each cut the parameters per GPU by their
    degree; data parallelism (with ZeRO) then shards what is left across the data-parallel group."""
    per_model_gpu = n_params / (tensor_parallel * pipeline_parallel)
    return sharded_per_gpu(training_memory(per_model_gpu, "mixed", "adam"), data_parallel, zero_stage)


def main() -> None:
    print(f"Per-GPU model-state memory (GB), mixed-precision Adam, 8 GPUs; X = does not fit in one {GPU}\n")
    print(memory_table().to_string(index=False))

    print("\nGradient traffic per step, per GPU (ring all-reduce, bf16 gradients), 1B parameters:")
    for n in (2, 8, 64):
        print(f"  {n:>3} GPUs: {ring_allreduce_gb(1e9, 2, n):.2f} GB")

    print("\n70B model on 64 GPUs (80 GB each), model-state GB per GPU:")
    for tp, pp, dp, stage in ((1, 1, 64, 1), (1, 1, 64, 3), (8, 1, 8, 1), (8, 4, 2, 1)):
        gb = tensor_pipeline_per_gpu_gb(70e9, tp, pp, dp, stage)
        print(f"  tensor={tp} pipeline={pp} data={dp} zero={stage}: {gb:6.1f} GB  "
              f"{'fits' if fits(gb, GPU) else 'does not fit'}")


if __name__ == "__main__":
    main()
