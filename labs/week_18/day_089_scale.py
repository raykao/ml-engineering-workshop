# %% [markdown]
# # Day 89 — Fine-tuning at scale: multi-GPU, DeepSpeed/FSDP, managed jobs, cost estimation
#
# Reference solution for the Day 89 lab (CPU only; no GPU steps are executed):
#
#     uv run python labs/week_18/day_089_scale.py
#
# 1. Memory estimates for full fine-tuning, LoRA and QLoRA (quantized LoRA) from 135M to 70B
#    parameters, and how ZeRO (Zero Redundancy Optimizer) stages / FSDP (Fully Sharded Data
#    Parallel) divide them across GPUs.
# 2. Compute, wall-clock and cost estimates for a realistic triage fine-tune on rented GPUs.
# 3. A real 2-process FSDP2 training run on CPU with torchrun (the same code path as multi-GPU).
# 4. Dry-run validation of the accelerate FSDP2 and DeepSpeed ZeRO-3 configs in configs/.
#
# Runtime: ~1 min on the shared reference host.

# %%
import subprocess
import sys
from pathlib import Path

import pandas as pd

from labs.week_18.scale import (
    LLAMA_70B,
    QWEN3_1_7B,
    QWEN3_8B,
    SMOLLM2_135M,
    cost_usd,
    training_flops,
    training_hours,
    training_memory_gb,
)

HERE = Path(__file__).resolve().parent
pd.set_option("display.width", 120)

# %% [markdown]
# ## 1. Where does the memory go?
#
# One GPU, sequence length 1,024, micro-batch 4, activation checkpointing on.

# %%
rows = []
for m in (SMOLLM2_135M, QWEN3_1_7B, QWEN3_8B, LLAMA_70B):
    for method in ("full", "lora", "qlora"):
        gb = training_memory_gb(m, method, seq_len=1024, micro_batch=4, checkpointing=True)
        rows.append({"model": m.name, "method": method, **{k: round(v, 1) for k, v in gb.items()}})
mem = pd.DataFrame(rows)
print(mem.to_string(index=False))

# %% [markdown]
# Activation checkpointing and the logits term, for Qwen3-8B with LoRA:

# %%
for ckpt in (False, True):
    for mb in (1, 4):
        gb = training_memory_gb(QWEN3_8B, "lora", seq_len=1024, micro_batch=mb, checkpointing=ckpt)
        print(f"checkpointing={ckpt!s:5s} micro_batch={mb}: activations={gb['activations']:5.1f} GB"
              f"  logits={gb['logits']:4.1f} GB  total={gb['total']:5.1f} GB")

# %% [markdown]
# Full fine-tuning of a 70B model across 8 GPUs: what each ZeRO stage leaves on one GPU.

# %%
for stage in (0, 1, 2, 3):
    gb = training_memory_gb(LLAMA_70B, "full", seq_len=4096, micro_batch=1, checkpointing=True,
                            zero_stage=stage, n_gpus=8)
    print(f"ZeRO-{stage}: weights={gb['weights']:6.1f}  grads={gb['grads']:6.1f}  "
          f"optimizer={gb['optimizer']:6.1f}  per-GPU total={gb['total']:6.1f} GB")

# %% [markdown]
# ## 2. Compute, time and money
#
# Scenario: 20,000 triage issues x ~250 tokens x 3 epochs = 15M training tokens.
# Prices are December 2026 on-demand list prices per GPU-hour (check before you spend):
# RunPod Community Cloud, Hugging Face Jobs and Azure NC A100 v4. Costs include a 1.5x
# overhead for setup, evaluation, checkpointing and the run you will have to redo.

# %%
TOKENS = 20_000 * 250 * 3
GPU_GB = {"T4": 16, "L4": 24, "A100": 80, "H100": 80}
# (number of GPUs, $ per hour for the whole machine, where) - real offerings, not arbitrary counts.
OFFERS = {
    "T4": [(1, 0.40, "HF Jobs t4-small"), (2, 0.0, "Kaggle T4 x2 (free weekly quota)")],
    "L4": [(1, 0.80, "HF Jobs l4x1"), (4, 3.80, "HF Jobs l4x4")],
    "A100": [(1, 3.673, "Azure NC24ads A100 v4"), (4, 4 * 3.673, "Azure NC96ads A100 v4")],
    "H100": [(n, 2.69 * n, f"RunPod Community {n}x") for n in (1, 2, 4, 8)],
}


def smallest_fit(m, method, gpu):
    """Cheapest real offering whose per-GPU memory fits (ZeRO-3 / FSDP full sharding if >1 GPU)."""
    for n, price, where in OFFERS[gpu]:
        gb = training_memory_gb(m, method, seq_len=512, micro_batch=8, checkpointing=True,
                                zero_stage=0 if n == 1 else 3, n_gpus=n)["total"]
        if gb <= GPU_GB[gpu] * 0.9:        # keep 10% headroom: allocator, spikes, eval batches
            return n, price, where, gb
    return None, None, None, gb


plan = []
for m, method in ((QWEN3_1_7B, "qlora"), (QWEN3_8B, "qlora"), (QWEN3_8B, "lora"), (QWEN3_8B, "full")):
    flops = training_flops(m, TOKENS, method, checkpointing=True)
    for gpu in ("T4", "L4", "A100", "H100"):
        n_gpus, price, where, per_gpu = smallest_fit(m, method, gpu)
        row = {"model": m.name, "method": method, "gpu": gpu, "GB/GPU": round(per_gpu, 1)}
        if n_gpus is None:
            plan.append({**row, "gpus": "-", "hours": "-", "cost $": "-", "where": "no offering fits"})
            continue
        hours = training_hours(flops, gpu, n_gpus=n_gpus, mfu=0.30 if gpu in ("T4", "L4") else 0.35)
        plan.append({**row, "gpus": n_gpus, "hours": round(hours, 2),
                     "cost $": round(cost_usd(hours, price, n_gpus=1), 2), "where": where})
print(f"training tokens: {TOKENS:,}")
print(pd.DataFrame(plan).to_string(index=False))

# %% [markdown]
# ## 3. A real sharded run: FSDP2 on two CPU processes

# %%
cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2",
       str(HERE / "fsdp_cpu_demo.py")]
out = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=True)
print("\n".join(sorted(line for line in out.stdout.splitlines() if line.startswith("rank"))))

# %% [markdown]
# ## 4. Validate the accelerate configs without GPUs
#
# ``accelerate launch`` parses the YAML, checks it and turns it into environment variables for
# each process. We call the same validation step and print what an FSDP launch would set.

# %%
from accelerate.commands.launch import _validate_launch_command, launch_command_parser
from accelerate.utils import prepare_multi_gpu_env

parser = launch_command_parser()
for cfg in ("accelerate_fsdp2.yaml", "accelerate_deepspeed_zero3.yaml"):
    args = parser.parse_args(["--config_file", str(HERE / "configs" / cfg), "train.py"])
    args, _, _ = _validate_launch_command(args)
    kind = "FSDP" if args.use_fsdp else "DeepSpeed" if args.use_deepspeed else "other"
    print(f"{cfg}: valid; {kind}, {args.num_processes} processes, mixed precision "
          f"{args.mixed_precision}")
    if args.use_fsdp:
        env = prepare_multi_gpu_env(args)
        print("  ", {k: v for k, v in env.items() if k in (
            "FSDP_VERSION", "FSDP_SHARDING_STRATEGY", "FSDP_AUTO_WRAP_POLICY",
            "FSDP_ACTIVATION_CHECKPOINTING", "FSDP_STATE_DICT_TYPE")})
