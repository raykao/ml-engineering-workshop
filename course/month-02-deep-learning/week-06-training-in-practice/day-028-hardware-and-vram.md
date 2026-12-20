# Day 28 — Hardware for training: CPU vs GPU, CUDA, VRAM (video memory) math, mixed precision (FP16/BF16), cloud GPU options

> **Month 2 · Week 6 · Session 28 of 120** · ~2 hours
> **Prerequisites:** Day 23 (devices, tensors), Day 24 (the training loop, Adam), Day 27 (checkpoints and preemption)
> **You will leave with:** the arithmetic to predict whether a model trains on a given GPU before you rent it, an understanding of what FP16, BF16 and autocast really do (and when they *don't* help), and a map of the Azure and other GPU options with the questions to ask before you pay for any of them

> **This host has no GPU.** Everything in the lab runs on CPU. Steps that need a GPU are marked *Not executed in the reference run*, with a pointer to the documentation for the expected behaviour. The memory *arithmetic* is hardware-independent, and the lab verifies it against real measurements.

## Learning objectives

- **Explain** why GPUs train neural networks faster than CPUs, in terms of parallelism and memory bandwidth.
- **Describe** the CUDA software stack: driver, toolkit, PyTorch wheels, and how to write device-agnostic code.
- **Calculate** the training memory of a model: weights, gradients, optimizer state and activations, and state the 16-bytes-per-parameter rule of thumb with its derivation.
- **Compare** FP32, FP16 and BF16 by range and precision, and explain loss scaling and why BF16 usually doesn't need it.
- **Use** `torch.autocast`, and explain why it can be slower on hardware without low-precision support.
- **Select** a cloud GPU option for a given model size and budget, and name the quota and availability risks.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 27 |
| 0:10–0:50 | Learn | CPU vs GPU; CUDA; the memory budget; number formats; mixed precision; cloud options |
| 0:50–1:45 | Build | Inspect your hardware; number-format limits; autocast on CPU; measure bytes per parameter; the memory calculator |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. List the six items in a full-state checkpoint.
2. Why write a checkpoint to a temp file and then rename it?
3. A preemptible job loses on average half a checkpoint interval of work. If checkpoints are 10 minutes apart, how much work do you lose per preemption on average?
4. What does `weights_only=True` protect you from?

<details>
<summary>Answers</summary>

1. Weights, optimizer state, scheduler state, step/epoch counter and history, RNG state, and the gradient scaler (for mixed precision).
2. So a crash mid-write can't leave a truncated file under the real name; the rename is atomic.
3. About 5 minutes.
4. Arbitrary code execution when unpickling an untrusted file.

</details>

## Learn (40 min)

### 1. Why GPUs

A neural network's work is dominated by large matrix multiplications, thousands of independent multiply-adds that can all run at once.

| | CPU | GPU |
| --- | --- | --- |
| Cores | Tens, each fast and clever (out-of-order, branch prediction, big caches) | Thousands of simple ones, organised into groups that run the same instruction on different data |
| Strength | Latency: one complicated task quickly | Throughput: the same simple operation on millions of numbers |
| Memory | Large (hundreds of GB), bandwidth about tens of GB/s | Smaller (16–192 GB), bandwidth hundreds of GB/s to several TB/s |

Training is usually limited either by arithmetic (**compute-bound**: big matrix multiplications) or by moving numbers (**memory-bound**: elementwise operations, normalization, small matrices). A GPU wins on both, but only if the data is already in its memory. Copying tensors between CPU and GPU over PCIe is slow compared with computation, so training code keeps everything on the device and transfers only the batch.

> **Infra analogy.** A CPU is a handful of senior engineers; a GPU is a stadium of interns who can each do one simple thing, all at the same instant. Great for stamping out ten thousand identical forms, useless for a single judgement call. And as with any batch-processing cluster, the interns' desks (VRAM) hold the work in progress, so *the size of the desk, not the number of interns, decides what jobs fit*.

On the lab host (an AMD Ryzen 7 PRO 5850U laptop CPU, 16 logical cores) a 512×512 FP32 matrix multiply ran at about 34 GFLOP/s (billion floating-point operations per second). A current data-centre GPU sustains tens to hundreds of **trillion** FLOP/s in low precision, three to four orders of magnitude more.

### 2. The CUDA software stack

**CUDA** (Compute Unified Device Architecture) is NVIDIA's platform for running general-purpose code on its GPUs. AMD's equivalent is **ROCm**, and PyTorch supports both (the `torch.cuda` API is used for either). Three layers matter:

1. The **driver** (kernel module, installed on the host). The only part that has to match your hardware.
2. The **CUDA runtime and libraries** (cuBLAS, cuDNN): the PyTorch pip wheels for CUDA bundle their own, so you normally need *only the driver* on the host. This is why a container with a PyTorch CUDA image works on any host with a recent enough driver, which is the NVIDIA Container Toolkit's job: expose the device and driver into the container.
3. **PyTorch**, which launches **kernels** (functions that run on the GPU) *asynchronously*: Python returns immediately and the GPU works in the background.

That last point has a practical consequence for benchmarking: you must call `torch.cuda.synchronize()` before stopping a timer, or you measure only the launch time.

Device-agnostic code, which you should write by default:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"   # also "mps" on Apple silicon
model = model.to(device)
for xb, yb in loader:
    xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
    ...
```

With a `DataLoader(pin_memory=True)` the batch sits in page-locked host memory, so the copy can overlap with computation (`non_blocking=True`). The optimizer must be created *after* `model.to(device)`.

> **Not executed in the reference run:** all GPU code paths (`torch.cuda.*`, `nvidia-smi`, `pin_memory`) require an NVIDIA GPU. Expected behaviour per the [PyTorch CUDA semantics notes](https://docs.pytorch.org/docs/stable/notes/cuda.html).

### 3. The memory budget

When training, GPU memory holds four things:

1. **Weights**: `params × bytes per weight`.
2. **Gradients**: one per weight, usually the same dtype as the weights.
3. **Optimizer state**: SGD has none (or one buffer with momentum); **Adam keeps two** fp32 numbers per parameter (the first and second moment, Day 24).
4. **Activations**: everything saved in the forward pass for use in backward. These scale with batch size × sequence length × depth, and for transformers can dwarf the other three.

#### The 16-bytes-per-parameter rule

For Adam, the first three add up to **16 bytes per parameter**, in both common recipes:

| Recipe | Weights | Gradients | FP32 master copy | Adam moments (m, v) | Total |
| --- | --- | --- | --- | --- | --- |
| Plain FP32 | 4 | 4 | n/a | 4 + 4 | **16** |
| Mixed precision (BF16/FP16 compute) | 2 | 2 | 4 | 4 + 4 | **16** |
| Pure BF16 (no master copy) | 2 | 2 | n/a | 2 + 2 | 8 |

In mixed precision, the forward and backward passes use 2-byte numbers (fast, and halving the activation memory), but the *update* is applied to a 4-byte master copy of the weights, because adding a tiny update to a low-precision number rounds to nothing. So mixed precision does not shrink the model-state memory, but it does speed up the arithmetic and halves the activations. "Mixed precision saves memory" is true mostly for activations and for inference.

A 7-billion-parameter model therefore needs about **112 GB** of model state to train with Adam, before any activations (`7e9 × 16 bytes`), and one H100 has 80 GB. Inference needs only the weights: 14 GB in BF16.

#### Activations

For a transformer layer in 16-bit, Korthikanti et al. (2022) give about `s·b·h·(34 + 5·a·s/h)` bytes, where `s` is the sequence length, `b` the batch size, `h` the hidden size and `a` the number of attention heads. Multiply by the layer count. For a 7B-shaped model (hidden 4096, 32 layers, 32 heads) with a batch of 8 sequences of 2,048 tokens, that is about **245 GB**, more than twice the model state. **Activation checkpointing** (also called *recomputation*) keeps only each layer's input and recomputes the rest during backward, trading about 30% more compute for memory: the same example drops to about **4.3 GB** under the fully recomputed assumption.

### 4. Number formats: FP32, FP16, BF16

| Format | Bits | Sign / exponent / fraction | Largest value | Smallest normal | Machine epsilon |
| --- | --- | --- | --- | --- | --- |
| FP32 | 32 | 1 / 8 / 23 | 3.403e38 | 1.18e-38 | 1.19e-7 |
| FP16 | 16 | 1 / 5 / 10 | 6.55e4 | 6.1e-5 | 9.77e-4 |
| BF16 (*brain floating point*) | 16 | 1 / 8 / 7 | 3.39e38 | 1.18e-38 | 7.81e-3 |

The trade-off: the *exponent* sets the range, the *fraction* sets the precision.

- **FP16** has more precision but a tiny range: values above 65,504 overflow to `inf`, and gradients below about 6e-5 lose precision or flush to zero (underflow). It needs **loss scaling**: multiply the loss by a large factor (for example 65,536) before backward so small gradients survive, and unscale before the update. `torch.amp.GradScaler` automates it and skips a step if it finds `inf`/`NaN`.
- **BF16** keeps FP32's exponent (same range) and gives up precision. It rarely overflows or underflows, so it needs no loss scaling, and is the default for modern training on hardware that supports it (NVIDIA Ampere and newer, AMD MI series, Google TPUs).

### 5. `torch.autocast`

`torch.autocast` is a context manager that runs *selected* operations in the lower precision and leaves the others in FP32: matrix multiplications and convolutions go to BF16/FP16; numerically sensitive operations (softmax, losses, normalization reductions) stay FP32. Your parameters remain FP32, which is why there's no separate master copy to manage in the standard recipe.

```python
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss = loss_fn(model(x), y)
loss.backward()           # outside the context
opt.step()
```

For FP16 add a `GradScaler`: `scaler.scale(loss).backward(); scaler.step(opt); scaler.update()`.

Lower precision speeds things up only if the **hardware has units for it** (tensor cores on NVIDIA GPUs from Volta/Turing, newer for BF16). Otherwise it can be slower, since it adds conversions. You'll see that for yourself below.

### 6. Cloud GPU options

The names below were verified against the Microsoft Learn size documentation for the Azure VM families at the time of writing. Availability, regions and quota change constantly, so treat the pages linked here as the source of truth.

| Azure family / size | GPUs | Typical use |
| --- | --- | --- |
| **NCasT4_v3** | 1–4 × NVIDIA T4 (16 GB) | Inexpensive inference, small fine-tunes, learning |
| **NCv3** | 1–4 × V100 (16 GB) | Older generation; default quota is 0, request an increase |
| **NC A100 v4** | 1–4 × A100 80 GB (PCIe) | Single-node training of mid-size models |
| **NCads H100 v5** | 1–2 × H100 NVL (94 GB) | Single-node training and inference; also a confidential-computing variant (NCCads H100 v5, 1 × H100) |
| **ND A100 v4 / NDm A100 v4** | 8 × A100 (40 GB / 80 GB) with 1.6 Tb/s InfiniBand | Multi-GPU and multi-node training |
| **ND H100 v5** | 8 × H100 (80 GB), 3.2 Tb/s InfiniBand, NVLink | Large-scale training (Day 39) |
| **ND H200 v5** (`Standard_ND96isr_H200_v5`) | 8 × H200 (141 GB) | Large models; more memory per GPU |
| **ND MI300X v5** | 8 × AMD MI300X (192 GB) | Large memory; uses ROCm/RCCL |

NC sizes are for single-node workloads; ND sizes are built for distributed training, with high-bandwidth GPU interconnects. Other clouds offer analogues (AWS `g4dn`/`g5` and `p4d`/`p5` instances; Google Cloud `A2`/`A3` machine types), and there are non-hyperscaler GPU clouds. For *learning*, free notebook services (Google Colab, Kaggle) provide a GPU for short sessions. GitHub's own **larger runners** include GPU-powered options (an NVIDIA Tesla T4 with 16 GB of GPU memory) for organizations on the Team or Enterprise Cloud plans: handy for running a GPU smoke test in CI.

Questions to ask before you rent one:

1. **Does it fit?** Do the memory math (below) first, with a margin.
2. **Is there quota?** Many GPU families have a default quota of zero in a new subscription, and a request can take days.
3. **Is the capacity there?** Popular SKUs sell out in a region. Have a second region or SKU.
4. **Spot or on-demand?** Spot is much cheaper, but only if you checkpoint and resume (Day 27).
5. **Interconnect?** For multi-GPU training, bandwidth between GPUs can dominate (Day 39).
6. **Idle cost?** A stopped VM still costs for its disks, and a running one costs even when idle. Auto-shutdown is not optional.

> **In production.** GPU spend is the dominant line item in most ML platforms. The unglamorous controls (quotas by project, auto-shutdown, a tag on every resource, a weekly report of utilisation) save more than any model optimisation. If `nvidia-smi` shows 15% utilisation on a rented 8-GPU node, your problem is the data loader or the batch size, not the hardware.

Links: [NC family](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nc-family), [ND family](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nd-family) and [ND H200 v5 series](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nd-h200-v5-series).

## Build (45 min)

Reference: [day_028_hardware_and_vram.py](../../../labs/week_06/day_028_hardware_and_vram.py) and [vram.py](../../../labs/week_06/vram.py).

```bash
uv run python labs/week_06/day_028_hardware_and_vram.py
```

The script runs in well under a minute. Timings below are from the reference run on the AMD CPU; they fluctuate by tens of percent from run to run.

### Step 1 — What do I have? (5 min)

```text
CPU cores visible: 16; torch threads: 4
CUDA available: False  |  MPS available: False
no accelerator: every number below is a CPU number
```

The course caps PyTorch at 4 threads so that parallel work on a shared host doesn't oversubscribe the cores.

### Step 2 — The limits of each number format (5 min)

```text
dtype      bits   largest value   smallest normal     epsilon
float32      32       3.403e+38          1.18e-38    1.19e-07
float16      16        6.55e+04           6.1e-05    0.000977
bfloat16     16        3.39e+38          1.18e-38     0.00781

70000 in fp16 -> inf (overflow);  in bf16 -> 70144 (range ok, 3 digits)
1 + 1/1024 in fp16 = 1.000977;  in bf16 = 1.000000
```

**What just happened?** 70,000 doesn't exist in FP16 (the maximum is 65,504), so it overflows to `inf`. In BF16 it is representable but rounded to 70,144, because with 7 fraction bits you only get about three significant digits. And `1 + 1/1024` survives in FP16 (10 fraction bits) but rounds to exactly 1.0 in BF16. That last line is the reason updates to weights need an FP32 master copy: a small update to a BF16 weight can vanish completely.

### Step 3 — Low precision on a CPU without the hardware (10 min)

```text
512x512 matmul on CPU (0.3 GFLOP per call):
  float32       7.9 ms     34.2 GFLOP/s
  bfloat16    424.9 ms      0.6 GFLOP/s
  float16     472.9 ms      0.6 GFLOP/s
```

Low precision was about **50 times slower**. This CPU has no native BF16 or FP16 matrix units, so PyTorch falls back to slow conversion paths. The same inversion can happen on an old GPU without tensor cores. Newer CPUs (Intel with AMX, some ARM chips) do have BF16 support, so the result depends on the machine. This is the single best argument for *measuring on your target hardware* instead of trusting a rule.

> **Not executed in the reference run:** GPU timing, which needs a CUDA device. On a GPU with tensor cores the same experiment shows BF16/FP16 matmuls running several times faster than FP32 (see the [automatic mixed precision documentation](https://docs.pytorch.org/docs/stable/amp.html)).

### Step 4 — Autocast on CPU (10 min)

The script runs a 512→1024→1024→1 MLP in FP32 and under `torch.autocast("cpu", dtype=torch.bfloat16)`:

```text
autocast output dtype: torch.bfloat16; parameters stay torch.float32
max |fp32 - bf16 autocast| = 0.0008  (outputs have std 0.062)
forward pass: fp32 11 ms, bf16 autocast 46 ms -> slower x0.23 on this CPU
```

Three observations:

1. The *output* is BF16 while the *parameters* are still FP32. Autocast casts on the fly, so there is nothing to convert back and no master copy to manage.
2. The numerical difference is 0.0008 on outputs with a standard deviation of 0.062: about 1% relative error, as expected from BF16's 3 significant digits.
3. It's **slower** here for the reason in Step 3. The memory savings (activations in 2 bytes) would be real, but the speed isn't.

### Step 5 — Measure the bytes per parameter (10 min)

The script runs a real optimizer step on a 2,099,712-parameter MLP and sums the bytes actually held:

```text
SGD   fp32 measured: weights 4 + grads 4 + optimizer state 0 = 8 bytes/param (2,099,712 params)
Adam  fp32 measured: weights 4 + grads 4 + optimizer state 8 = 16 bytes/param (2,099,712 params)

calculator: fp32 Adam = 16 B/param; mixed-precision Adam = 16; pure-bf16 Adam = 8
```

The measurement confirms the rule: Adam adds exactly 8 bytes per parameter (two FP32 moments). The test `test_measured_adam_state_matches_the_calculator` checks this on every run.

### Step 6 — The memory calculator (5 min)

```text
model                   weights bf16  train states   +acts    total   smallest GPU that fits
CI MLP (1.4K)                 0.00GB        0.00GB     1GB    1.0GB   NVIDIA T4
GPT-2 small (124M)            0.25GB        1.98GB     1GB    3.0GB   NVIDIA T4
1.3B                          2.60GB       20.80GB     8GB   28.8GB   NVIDIA A100 40GB
7B                           14.00GB      112.00GB     8GB  120.0GB   NVIDIA H200 141GB
70B                         140.00GB     1120.00GB     8GB 1128.0GB   no single GPU

7B full fine-tune on 8 GPUs, FSDP full shard: 22.0 GB per GPU (vs 120 GB unsharded)
7B-shaped transformer activations, batch 8 x 2048 tokens: 245 GB; with recomputation 4.3 GB
```

"Smallest GPU that fits" uses 90% of the GPU's memory as the usable budget. The activation column is an *assumed* figure (1 GB and 8 GB), not a calculation. The last two lines show the two levers beyond a bigger GPU: **sharding** the model state across GPUs (Day 39 explains how FSDP achieves the 22 GB) and **recomputation** to cut activations. Notice that the activation estimate for a realistic batch (245 GB) is 30× the 8 GB assumed in the table, so for a real 7B run, the table's "fits on an H200" would be wrong without recomputation. *Activations are the number to measure, not assume.*

> **Not executed in the reference run:** `torch.cuda.max_memory_allocated()` and `torch.cuda.memory_summary()`, the right tools to measure peak memory on a real GPU. Expected behaviour per the [CUDA memory management docs](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management).

## Reflect (15 min)

### Check your understanding

1. State the 16-bytes-per-parameter rule and derive it for plain FP32 and for mixed precision.
2. Why doesn't mixed precision shrink the model-state memory, and where does it help?
3. You have a 13B-parameter model and a single 80 GB GPU. Can you (a) run inference in BF16, (b) fine-tune all weights with Adam? Show the arithmetic.
4. Why does FP16 need loss scaling and BF16 usually not?
5. Autocast made the forward pass slower on this machine. Name two conditions under which it speeds things up.
6. A teammate times a GPU kernel with `time.perf_counter()` around the call and reports a microsecond. What did they actually measure?
7. A quote for 8 × H100 is cheaper per hour than your estimate. The job fits in memory. What are three questions you ask before approving it?

<details>
<summary>Answers</summary>

1. Bytes of model state per parameter with Adam. FP32: 4 (weights) + 4 (gradients) + 8 (two moments) = 16. Mixed: 2 (BF16 weights) + 2 (gradients) + 4 (FP32 master) + 8 (moments) = 16.
2. Weights, gradients and optimizer state still total 16 bytes/param (the FP32 master copy replaces the savings). It helps activations (about half) and the arithmetic speed on hardware with low-precision units, and inference-only memory.
3. (a) 13e9 × 2 bytes = 26 GB: yes. (b) 13e9 × 16 = 208 GB of model state alone: no, even before activations; you need sharding across at least 3–4 such GPUs or a parameter-efficient method such as LoRA (Day 83).
4. FP16's small range (max 65,504, minimum normal 6e-5) means small gradients underflow and large activations overflow, so you scale the loss up and the gradients back down. BF16 has FP32's range.
5. Hardware with native low-precision units (tensor cores, AMX), and a workload large enough to be compute-bound rather than dominated by conversion and launch overhead.
6. Only the kernel *launch*; GPU execution is asynchronous. They need `torch.cuda.synchronize()` before reading the clock (or CUDA events).
7. Is it spot (and do we checkpoint and resume)? Is there quota and capacity in the region? What interconnect does the SKU have, and is it the same generation? (Plus: what's the idle and auto-shutdown policy?)

</details>

### Journal prompt

In `ml-lab/journal/day-028.md`: *"Take the largest model you could imagine fine-tuning in your own work. Do the memory arithmetic with the calculator, name the cheapest GPU option that fits (with a source link), and list the three controls you'd put in place before anyone is allowed to launch it."*

### Study with NotebookLM

Add to your Week 6 notebook: this session file, the PyTorch [automatic mixed precision](https://docs.pytorch.org/docs/stable/amp.html) page, the ZeRO paper (arXiv 1910.02054), and the three Microsoft Learn size pages linked above.

Prompts to run:

1. "Walk through the memory of training a 3B-parameter model with Adam in mixed precision, line by line, and then show what changes with activation checkpointing."
2. "Explain FP16, BF16 and TF32 as a table of exponent and mantissa bits, and give one numerical failure mode for each."
3. "Give me a 10-question checklist to run before requesting GPU quota in a new cloud subscription."

## Stretch goals (optional)

- Add a `--dtype` option to the Day 24 trainer using `torch.autocast`, and log whether training was FP32 or BF16 in MLflow.
- Extend `vram.py` with a **LoRA** (low-rank adaptation) estimate: only the adapter's gradients and optimizer state are needed. (Preview of Day 83.)
- If you have access to any GPU (Colab is fine): re-run Step 3 with `device="cuda"`, synchronize correctly, and compare the FP32/BF16 ratio.
- Plot the training-memory breakdown (weights, gradients, optimizer, activations) as a stacked bar for 124M, 1.3B and 7B models.

## Further reading

- P. Micikevicius et al., [Mixed Precision Training](https://arxiv.org/abs/1710.03740) (2017): loss scaling and FP32 master weights.
- S. Rajbhandari et al., [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) (2019): the 16-bytes-per-parameter accounting.
- V. Korthikanti et al., [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) (2022): the activation-memory formula.
- PyTorch docs, [Automatic mixed precision](https://docs.pytorch.org/docs/stable/amp.html) and [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html).
- Microsoft Learn, [GPU-accelerated VM sizes](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/overview#gpu-accelerated).
- Tim Dettmers, [Which GPU for deep learning?](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/): a practitioner's guide (written in 2023, so check current generations).

## New terms

CPU / GPU, compute-bound vs memory-bound, CUDA, ROCm, kernel, tensor core, VRAM, host-device transfer, pinned memory, model state, optimizer state, master weights, activations, activation checkpointing (recomputation), mixed precision, FP32 / FP16 / BF16, loss scaling, `GradScaler`, `torch.autocast`, spot / preemptible instance, quota, NCCL / RCCL, interconnect
