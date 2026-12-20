# %% [markdown]
# # Day 28 — Hardware for training: CPU vs GPU, CUDA, VRAM math, mixed precision, cloud GPUs
#
#     uv run python labs/week_06/day_028_hardware_and_vram.py
#
# Runs on CPU in about a minute (low-precision matmul is slow on CPUs without bf16 hardware). The GPU branches are guarded and print what they would do.

# %%
import os
import time

import torch
from torch import nn

from labs.week_05.compare import set_threads
from labs.week_06.vram import (
    GPU_MEMORY_GB,
    bytes_per_param,
    fits,
    inference_memory_gb,
    measure_state_bytes_per_param,
    sharded_per_gpu,
    training_memory,
    transformer_activation_gb,
)

set_threads(4)

# %% [markdown]
# ## Step 1 — What hardware do I have?

# %%
print(f"CPU cores visible: {os.cpu_count()}; torch threads: {torch.get_num_threads()}")
print(f"CUDA available: {torch.cuda.is_available()}  |  MPS available: {torch.backends.mps.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU 0: {p.name}, {p.total_memory / 1e9:.1f} GB, compute capability {p.major}.{p.minor}")
else:
    print("no accelerator: every number below is a CPU number")

# %% [markdown]
# ## Step 2 — Number formats: range versus precision

# %%
print(f"\n{'dtype':<10}{'bits':>5}{'largest value':>16}{'smallest normal':>18}{'epsilon':>12}")
for dt in (torch.float32, torch.float16, torch.bfloat16):
    fi = torch.finfo(dt)
    print(f"{str(dt).split('.')[-1]:<10}{fi.bits:>5}{fi.max:>16.4g}{fi.smallest_normal:>18.3g}{fi.eps:>12.3g}")
big = torch.tensor(70000.0)
print(f"\n70000 in fp16 -> {big.half().item()} (overflow);  in bf16 -> {big.bfloat16().item():.0f} (range ok, 3 digits)")
print(f"1 + 1/1024 in fp16 = {(torch.tensor(1.0).half() + torch.tensor(1 / 1024).half()).item():.6f};"
      f"  in bf16 = {(torch.tensor(1.0).bfloat16() + torch.tensor(1 / 1024).bfloat16()).item():.6f}")

# %% [markdown]
# ## Step 3 — Matrix multiply: the operation hardware is built for

# %%
def bench(fn, repeat=3):
    fn()
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    return (time.perf_counter() - start) / repeat


n = 512
flops = 2 * n**3
print(f"\n{n}x{n} matmul on CPU ({flops / 1e9:.1f} GFLOP per call):")
for dtype in (torch.float32, torch.bfloat16, torch.float16):
    a, b = torch.randn(n, n, dtype=dtype), torch.randn(n, n, dtype=dtype)
    secs = bench(lambda a=a, b=b: a @ b)
    print(f"  {str(dtype).split('.')[-1]:<9} {secs * 1e3:7.1f} ms  {flops / secs / 1e9:7.1f} GFLOP/s")
print("(a data-centre GPU sustains tens to hundreds of TFLOP/s, i.e. this call in microseconds)")

if torch.cuda.is_available():
    a = torch.randn(n, n, device="cuda")
    torch.cuda.synchronize()  # kernels launch asynchronously: synchronize before and after timing
    start = time.perf_counter()
    for _ in range(20):
        a @ a
    torch.cuda.synchronize()
    print(f"GPU fp32: {(time.perf_counter() - start) / 20 * 1e3:.2f} ms")
else:
    print("Not executed in the reference run: GPU timing needs a CUDA device.")

# %% [markdown]
# ## Step 4 — Mixed precision with torch.autocast (bfloat16 on CPU)

# %%
torch.manual_seed(0)
mlp = nn.Sequential(nn.Linear(512, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 1))
x = torch.randn(128, 512)
with torch.no_grad():
    ref = mlp(x)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        low = mlp(x)
print(f"\nautocast output dtype: {low.dtype}; parameters stay {next(mlp.parameters()).dtype}")
print(f"max |fp32 - bf16 autocast| = {(ref - low.float()).abs().max():.4f}  (outputs have std {ref.std():.3f})")
t32 = bench(lambda: mlp(x), repeat=3)


def autocast_forward():
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        return mlp(x)


tbf = bench(autocast_forward, repeat=3)
print(f"forward pass: fp32 {t32 * 1e3:.0f} ms, bf16 autocast {tbf * 1e3:.0f} ms "
      f"-> {'speed-up' if tbf < t32 else 'slower'} x{t32 / tbf:.2f} on this CPU")
print("(CPUs with native bf16 / AMX units speed up; this one may not. Memory savings are real either way.)")

# %% [markdown]
# ## Step 5 — Measure bytes per parameter, then compare with the rule of thumb

# %%
net = nn.Sequential(nn.Linear(512, 2048), nn.ReLU(), nn.Linear(2048, 512))
for name, cls in (("SGD", torch.optim.SGD), ("Adam", torch.optim.Adam)):
    m = measure_state_bytes_per_param(nn.Sequential(*[nn.Linear(512, 2048), nn.ReLU(), nn.Linear(2048, 512)]), cls, 512)
    print(f"{name:<5} fp32 measured: weights {m['weights']:.0f} + grads {m['grads']:.0f} + "
          f"optimizer state {m['optimizer_state']:.0f} = {m['total']:.0f} bytes/param ({m['params']:,} params)")
print(f"\ncalculator: fp32 Adam = {bytes_per_param('fp32', 'adam'):.0f} B/param; "
      f"mixed-precision Adam = {bytes_per_param('mixed', 'adam'):.0f}; pure-bf16 Adam = "
      f"{bytes_per_param('bf16', 'adam'):.0f}")

# %% [markdown]
# ## Step 6 — VRAM math for real model sizes

# %%
sizes = {"CI MLP (1.4K)": 1.4e3, "GPT-2 small (124M)": 124e6, "1.3B": 1.3e9, "7B": 7e9, "70B": 70e9}
print(f"\n{'model':<22}{'weights bf16':>14}{'train states':>14}{'+acts':>8}{'total':>9}   smallest GPU that fits")
for name, n_params in sizes.items():
    acts = 8.0 if n_params >= 1e9 else 1.0
    mem = training_memory(n_params, "mixed", "adam", activations_gb=acts)
    ok = [g.split(" (")[0] for g in GPU_MEMORY_GB if fits(mem.total, g)]
    print(f"{name:<22}{inference_memory_gb(n_params):>12.2f}GB{mem.model_states:>12.2f}GB{acts:>6.0f}GB{mem.total:>7.1f}GB   "
          f"{ok[0] if ok else 'no single GPU'}")

mem7 = training_memory(7e9, "mixed", "adam", activations_gb=8.0)
print(f"\n7B full fine-tune on 8 GPUs, FSDP full shard: {sharded_per_gpu(mem7, 8, stage=3):.1f} GB per GPU "
      f"(vs {mem7.total:.0f} GB unsharded)")
acts = transformer_activation_gb(batch=8, seq=2048, hidden=4096, layers=32, heads=32)
acts_rc = transformer_activation_gb(batch=8, seq=2048, hidden=4096, layers=32, heads=32, recompute=True)
print(f"7B-shaped transformer activations, batch 8 x 2048 tokens: {acts:.0f} GB; with recomputation {acts_rc:.1f} GB")
