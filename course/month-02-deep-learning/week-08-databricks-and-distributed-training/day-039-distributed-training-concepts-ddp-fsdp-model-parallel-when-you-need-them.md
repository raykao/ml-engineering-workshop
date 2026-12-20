# Day 39 — Distributed training concepts: data parallel (DDP), sharded (FSDP), model parallel; when you need them

> **Month 2 · Week 8 · Session 39 of 120** · ~2 hours
> **Prerequisites:** Day 28 (hardware and VRAM math), Day 30 (Lightning), Day 38 (jobs on Databricks)
> **You will leave with:** a real two-process data-parallel training run on your CPU, with a numerical proof that DDP averages gradients; an FSDP2 demo that shows what "sharded" means at the tensor level; the memory and communication arithmetic that decides *which* parallelism scheme you need; and a rule for not reaching for distributed training too early

## Learning objectives

- **Explain** data parallelism, and **show** by experiment that DDP's gradient equals the single-process full-batch gradient.
- **Compute** per-GPU memory for DDP, ZeRO-1/2/3 (FSDP) and for tensor and pipeline parallelism from a parameter count.
- **Estimate** the communication cost of an all-reduce and say what limits scaling.
- **Choose** the least complicated scheme that fits the model and the time budget.
- **Describe** how to run these schemes on Databricks, and what you would have to verify there.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 38 |
| 0:10–0:40 | Learn | Why distribute; DDP; ZeRO and FSDP; tensor/pipeline parallelism; communication |
| 0:40–1:10 | Build | Run real DDP with `torchrun` and read the proofs |
| 1:10–1:30 | Build | FSDP2 demo and the memory calculator |
| 1:30–1:45 | Build | Databricks options (not executed here) |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Why can't you prove a model is self-contained by loading it in the process that trained it?
2. What is ratchet drift in a promotion gate?
3. Why does the OIDC subject include a GitHub environment?
4. With mixed-precision Adam, how many bytes of model state does each parameter cost (Day 28)?

<details>
<summary>Answers</summary>

1. That process has your repository on `sys.path`, so missing code would not be noticed. Load it where the repository is unimportable.
2. A tolerance against the *previous* champion lets many small regressions accumulate into a large one.
3. It pins trust to one repository and one environment (with approvals), so other branches, environments or forks cannot mint a matching token.
4. About 16: 2 (bf16 weights) + 2 (gradients) + 4 (fp32 master copy) + 8 (two fp32 Adam moments).

</details>

## Learn (30 min)

### 1. Do you need it at all?

Distributed training is *expensive complexity*: more failure modes, more cost, harder debugging, and often less than linear speedup. Exhaust the simple options first:

1. **Does the model fit on one GPU?** Use the Day 28 arithmetic. If it fits, you do not need *sharding*.
2. **Is it too slow on one GPU?** First check the input pipeline (is the GPU idle waiting for data?), mixed precision, a bigger batch and `torch.compile`. Only then add GPUs.
3. **Is the model too big for one GPU?** *Now* you need sharding or model parallelism.

There are two different reasons to distribute, and they need different tools:

| Problem | Symptom | Tool |
| --- | --- | --- |
| **Too slow** | The model fits; an epoch takes days | **Data parallelism** (DDP): more GPUs, each with a full copy |
| **Too big** | Out-of-memory (OOM) on any one GPU | **Sharding** (ZeRO/FSDP) and/or **model parallelism** (tensor, pipeline) |

> **Infra analogy.** Data parallelism is horizontal scaling of identical stateless replicas behind a load balancer, with one twist: the replicas must agree on a shared state after every request (the weight update), so they synchronize. Sharding is sharding a database: no node holds everything. Model parallelism is splitting a monolith into services. Where it breaks: the "replicas" must be in lockstep every step, so one slow node slows everyone; a straggler is a tail-latency problem on every iteration.

### 2. Data parallelism and DDP

In **data parallel** training, every worker (a *rank*) holds a full copy of the model. A global batch is split so each rank processes a different slice, computes gradients locally, and then the ranks **all-reduce** (sum and divide) their gradients so every rank holds the *same average*. Each rank then applies the same optimizer step, so the copies stay identical.

```text
global batch of 256 rows
   ├─ rank 0: rows 0,2,4…  → forward → backward → grad₀ ┐
   └─ rank 1: rows 1,3,5…  → forward → backward → grad₁ ┴─ all-reduce → (grad₀+grad₁)/2 on both
                                                              └─ identical optimizer step on both
```

Why the average is *the* gradient: for a mean loss over the batch, the gradient of the mean over 256 rows is the mean of the gradients over any equal split. (With unequal splits or a loss that is not a plain mean, you must weight; that is a common bug.) So DDP with a global batch of 256 over 2 ranks is mathematically the same computation as one process with a batch of 256. Not an approximation.

PyTorch's [`DistributedDataParallel`](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) wraps your model and hooks `backward()`: as gradients become ready, it all-reduces them in buckets, overlapping communication with the remaining backward computation. You also need:

- A **process group** (`torch.distributed`), with a **backend**: **NCCL** for GPUs, **gloo** for CPUs.
- A **launcher**: `torchrun` starts one process per rank and sets `RANK`, `LOCAL_RANK`, `WORLD_SIZE` and the rendezvous address.
- A `DistributedSampler`, so ranks see *different* data; call `sampler.set_epoch(epoch)` every epoch or every epoch has the same shuffle.
- Rank-aware side effects: only rank 0 logs to MLflow and saves checkpoints.
- A seed scheme: the same on every rank for the model init (DDP also broadcasts rank 0's weights at construction), different data order via the sampler.

> **Gotchas.** Effective batch size is `per_rank_batch × world_size`; when you add GPUs, retune the learning rate (a common rule is to scale it with the batch, with warmup). BatchNorm statistics are per-rank unless you use `SyncBatchNorm`. A rank that raises an exception while others wait in an all-reduce makes the job *hang*, not fail; use timeouts.

### 3. When it doesn't fit: ZeRO and FSDP

DDP replicates the **model states** (weights, gradients, optimizer state) on every GPU, so adding GPUs does not reduce memory per GPU. The insight of **ZeRO** (Zero Redundancy Optimizer; [Rajbhandari et al., 2019](https://arxiv.org/abs/1910.02054)) is that the replicas are redundant: you can *shard* the states across the data-parallel ranks and gather what you need just in time.

| Stage | What is sharded across the N ranks | Per-GPU model state (mixed-precision Adam) |
| --- | --- | --- |
| DDP | nothing | 16 B/param |
| **ZeRO-1** | optimizer state (fp32 master copy and both Adam moments, 12 B) | 2 + 2 + 12/N |
| **ZeRO-2** | + gradients | 2 + (2 + 12)/N |
| **ZeRO-3** (**FSDP** "full shard") | + the weights | 16/N |

**FSDP** (Fully Sharded Data Parallel) is PyTorch's implementation of ZeRO-3. Each parameter is split across ranks; just before a layer runs, ranks **all-gather** its full weights, compute, then free the gathered copy and (in backward) **reduce-scatter** the gradients so each rank keeps only its shard. The price is more communication: weights are gathered in forward *and* backward. In current PyTorch the recommended API is **FSDP2**, `torch.distributed.fsdp.fully_shard`, which represents sharded parameters as `DTensor`s ([FSDP tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)). You apply `fully_shard` to each block (so only one block is materialized at a time) and then to the root module.

Two things sharding does **not** shard: **activations** (each GPU runs its own batch, so activation memory is per-GPU; the fix is activation checkpointing or smaller micro-batches) and the temporary all-gathered layer.

### 4. Model parallelism

When even sharded states do not fit, or a single layer is too big to gather, split the *model itself*:

- **Tensor parallelism (TP).** Split each weight matrix across GPUs; every GPU computes part of every layer and they exchange partial results at each layer (an all-reduce per block). It needs very fast links, so it is used *within* a node (NVLink). Megatron-LM ([Shoeybi et al.](https://arxiv.org/abs/1909.08053)) is the reference.
- **Pipeline parallelism (PP).** Put different *layers* on different GPUs, like stages in an assembly line, and split each batch into micro-batches so all stages stay busy. The idle time at the start and end is the *pipeline bubble*. It sends only activations between stages, so it tolerates slower links and is used *across* nodes ([GPipe](https://arxiv.org/abs/1811.06965)).
- **3D parallelism** combines TP within a node, PP across nodes and data parallelism (with ZeRO) over the remaining GPUs.

In practice, you will almost never write these by hand: you configure a framework (PyTorch's `torch.distributed` APIs, DeepSpeed, Megatron-Core, Hugging Face Accelerate or Lightning's strategies) and your job is to know which mode you are in and what it costs.

> **Rule of thumb for choosing.** Fits on one GPU → plain training, add DDP only for speed. Doesn't fit, but fits when sharded over one node → FSDP/ZeRO-3 across the node's GPUs. Doesn't fit even then, or needs thousands of GPUs → add tensor and pipeline parallelism. Complexity and communication rise at each step; stop at the first one that works.

### 5. Communication: what limits scaling

All-reduce is the dominant cost of data parallelism. In a **ring all-reduce**, each of N GPUs sends and receives `2 × (N − 1)/N × size` bytes, which approaches `2 × size` as N grows. So the traffic *per GPU* is almost independent of the number of GPUs: bandwidth, not GPU count, sets the floor. For 1B parameters with bf16 gradients (2 GB), that is 2.00 GB per step per GPU with 2 GPUs, 3.50 GB with 8 and 3.94 GB with 64. On a node with NVLink, that is milliseconds; across nodes on ordinary Ethernet, it can dominate the step, which is why large clusters have InfiniBand-class networks.

The consequence for scaling: if computing a step takes `T_compute` and communication cannot be hidden, you get less than linear speedup. Small models (little compute per parameter) suffer most, as you are about to measure.

## Build (45 min)

### Step 1 — Real DDP on two CPU processes

You do not need GPUs to *understand* DDP: `torchrun` can start two processes on your CPU that communicate through the **gloo** backend. The code path is the same as on GPUs, with `nccl` instead of `gloo`. [`ddp_train.py`](../../../labs/week_08/ddp_train.py) does two things with the CI-failure MLP: it verifies the gradient maths on one step, and it trains.

```bash
uv run torchrun --nproc_per_node=2 --master_port 18211 labs/week_08/ddp_train.py
```

(Use a free port; in this workshop the allotted range is 18200–18299.) Output from the reference run, minus launcher warnings:

```json
{
  "world_size": 2,
  "backend": "gloo",
  "gradient_check": {
    "per_rank_vs_each_other": 0.10819841921329498,
    "ddp_vs_mean_of_rank_grads": 0.0,
    "ddp_vs_single_process_full_batch": 1.4901161193847656e-08
  },
  "training": {
    "val_auc": 0.6952845845788669,
    "seconds": 3.4,
    "weights_identical_across_ranks": true,
    "steps_per_epoch": 53,
    "per_rank_batch": 128
  }
}
```

**What just happened?**

1. `per_rank_vs_each_other = 0.108`: the two ranks computed genuinely *different* gradients (different halves of the batch). If this were 0, the experiment would prove nothing.
2. `ddp_vs_mean_of_rank_grads = 0.0`: DDP's gradient is *exactly* the mean of the two local gradients (computed independently by hand with `all_gather`).
3. `ddp_vs_single_process_full_batch = 1.5e-08`: and that mean matches the gradient of one process on the full 256-row batch, to float32 rounding error (about 1e-8, from summation order). That is the claim of Section 2, measured.
4. After 8 epochs with `DistributedSampler` (global batch 256, 128 per rank, 53 steps per epoch), `weights_identical_across_ranks` is `true`: the replicas stayed in lockstep, so rank 0's checkpoint *is* the model.
5. Validation AUC 0.695 is in the same range as the single-process MLP of Day 24: the distributed run did not change the model's quality, only how it was computed.

### Step 2 — No speedup on a tiny model

Run the same file without `torchrun`; it falls back to one process (world size 1, batch 256):

```bash
uv run python labs/week_08/ddp_train.py
```

Result: `val_auc 0.6969`, 2.8 seconds (earlier runs: 2.3 s), versus 2.4–3.4 seconds for two ranks. **Two processes were not faster.** A 12,545-parameter model does microseconds of arithmetic per step; process launch, the all-reduce through gloo and Python overhead dominate, and the two ranks share the same CPU cores (`torchrun` sets one thread per process by default). The timings are noisy on a shared machine.

This is the single most important thing in the session. Data parallelism speeds up training only when the compute per step is large relative to the communication per step. Scaling a tiny model across GPUs makes it *slower and more expensive*. Measure before you buy GPUs.

### Step 3 — What "sharded" looks like (FSDP2)

[`fsdp_demo.py`](../../../labs/week_08/fsdp_demo.py) applies `fully_shard` to each linear layer and then to the whole model, in two CPU processes:

```bash
uv run torchrun --nproc_per_node=2 --master_port 18212 labs/week_08/fsdp_demo.py
```

```text
world size             : 2
parameter type         : DTensor (placements (Shard(dim=0),))
params in the model    : 12,545
params held by rank 0  : 6,305 (50.3%)
params held by rank 1  : 6,240
loss sharded vs plain  : 0.684723 vs 0.684723
grad of first weight   : max|sharded - plain| = 0.00e+00
```

**What just happened?** Every parameter became a `DTensor` sharded along dimension 0: rank 0 holds 6,305 of the 12,545 values and rank 1 holds the other 6,240 (the split is not exactly half because tensors are chunked along their first dimension). Memory per rank is about half. Yet the forward loss and the gradient of the first weight match a plain, unsharded copy of the same model, because FSDP gathers each layer's weights just in time for compute and re-shards them afterward. Sharding changes *where numbers live*, not *what is computed*.

Two lessons from writing the demo: (1) reading a full parameter back with `DTensor.full_tensor()` is a **collective**: every rank must call it, or the job hangs. That is the same lockstep rule as DDP. (2) FSDP2 prints a warning when a module's `forward` returns a *view* (our `MLP` squeezes its output), which is harmless here but is the kind of detail that appears when you wrap real models.

### Step 4 — The memory calculator

[`parallelism_math.py`](../../../labs/week_08/parallelism_math.py) extends Day 28's `vram.py` with the sharding formulas above. It is arithmetic, not a measurement, and everything it prints is a *lower bound* because activations, fragmentation and the CUDA context come on top.

```bash
uv run python labs/week_08/parallelism_math.py
```

```text
Per-GPU model-state memory (GB), mixed-precision Adam, 8 GPUs; X = does not fit in one NVIDIA H100 80GB (ND H100 v5)

params  unsharded GB    DDP ZeRO-1 ZeRO-2 ZeRO-3
    1B          16.0     16      6      4      2
    7B         112.0  112 X     38     26     14
   13B         208.0  208 X     72     49     26
   70B        1120.0 1120 X  385 X  262 X  140 X

Gradient traffic per step, per GPU (ring all-reduce, bf16 gradients), 1B parameters:
    2 GPUs: 2.00 GB
    8 GPUs: 3.50 GB
   64 GPUs: 3.94 GB

70B model on 64 GPUs (80 GB each), model-state GB per GPU:
  tensor=1 pipeline=1 data=64 zero=1:  293.1 GB  does not fit
  tensor=1 pipeline=1 data=64 zero=3:   17.5 GB  fits
  tensor=8 pipeline=1 data=8 zero=1:   48.1 GB  fits
  tensor=8 pipeline=4 data=2 zero=1:   21.9 GB  fits
```

(`X` means the model state alone exceeds about 90% of an 80 GB GPU.) **Read it:**

- A 7B model trained with mixed-precision Adam needs **112 GB of state**: it does not fit one 80 GB GPU, and DDP does not help (each GPU needs all of it). ZeRO-1 on 8 GPUs gets it to 38 GB; ZeRO-3 to 14 GB, leaving room for activations. That is why "fine-tune a 7B model" usually means FSDP or LoRA (Day 83).
- A 70B model does not fit on 8 GPUs with *any* ZeRO stage (140 GB per GPU even at stage 3). It needs more GPUs, or tensor/pipeline parallelism, or a smaller training recipe (adapters and quantization).
- On 64 GPUs, ZeRO-1 alone still needs 293 GB per GPU for a 70B model; ZeRO-3 over all 64 needs 17.5 GB. Combining tensor parallelism within a node and ZeRO-1 across nodes gets to 48 GB. There are *several* configurations that fit, and which is best depends on interconnect, because ZeRO-3 gathers weights constantly and tensor parallelism communicates every layer.
- The ring all-reduce traffic is nearly flat from 8 to 64 GPUs (3.5 → 3.94 GB) as the formula says.

> **In production.** Real memory use is higher than this table by the activations (which scale with batch size, sequence length and depth, and are cut by activation checkpointing), temporary buffers, and fragmentation. Treat these numbers as "if it doesn't fit here, it won't fit" and then measure on real hardware.

### Step 5 — On Databricks

> **Not executed in the reference run:** requires GPU compute on a Databricks workspace (the host has no GPU and no workspace; Free Edition has no GPUs). Expected behaviour per the Databricks docs linked below. Check them: this area is in *Beta* and the API names have changed recently.

Databricks documents three routes for the training from this session:

1. **Serverless GPU compute with the `@distributed` decorator.** Attach a notebook to a GPU accelerator (multi-GPU training needs an 8×H100 or 8×B300 accelerator), decorate your training function, and call it with `.distributed()`. Databricks serializes the function, runs a copy on each GPU, fills in `LOCAL_RANK` and the other rank variables, creates an MLflow run for the call, and returns the results. It supports PyTorch DDP, FSDP and DeepSpeed. Your function is the same as the one in `ddp_train.py`, with `nccl` and a CUDA device instead of gloo. At the time of writing the decorator comes from `databricks.air`; earlier GPU environment versions used `serverless_gpu` (check the [migration note](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/distributed-training)):

   ```python
   from databricks.air import distributed

   @distributed()   # all GPUs on the node; num_accelerators=2 uses fewer
   def train():
       import os, torch, torch.distributed as dist
       local_rank = int(os.environ["LOCAL_RANK"])
       torch.cuda.set_device(local_rank)
       dist.init_process_group("nccl")
       ...  # build the model on cuda:local_rank, wrap in DDP or fully_shard, train
       dist.destroy_process_group()

   train.distributed()
   ```
2. **`TorchDistributor` on a classic GPU cluster.** Spark's `pyspark.ml.torch.distributor.TorchDistributor(num_processes=…, local_mode=…, use_gpu=True).run(train_fn)` launches your PyTorch function across a cluster's workers (its signature was verified against pyspark 4.3.0). It needs a classic cluster with GPU workers and the ML runtime.
3. **Run `torchrun` yourself** from a terminal or job on a multi-GPU classic node, exactly as in Step 1.

Things to check when you do run it: that the per-rank `val_auc` agrees, that only rank 0 logs and registers the model (Day 38's code does the registration; guard it with `if rank == 0`), and that you can read each rank's logs.

Azure users: [Azure Databricks](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/ai-runtime/distributed-training) documents the same API; GPU VM families such as the ND H100 v5 (8×H100 with InfiniBand) are Day 28's catalogue. Quota is the usual blocker.

## Reflect (15 min)

### Check your understanding

1. In what sense is DDP "the same computation" as single-process training with the global batch?
2. A 3B-parameter model trains fine on one 80 GB GPU. A colleague proposes FSDP on four GPUs "to be safe". What do you say?
3. A 13B model needs 208 GB of state with mixed-precision Adam. You have 8 × 80 GB GPUs. Does it fit with ZeRO-3? With ZeRO-1? What else counts?
4. Why does ring all-reduce traffic per GPU barely grow as you add GPUs, and what does that imply?
5. Our two-process CPU run was no faster than one. Name two reasons, and say what would change on real GPUs with a large model.
6. What goes wrong if you forget `sampler.set_epoch(epoch)`? If you log to MLflow from every rank?
7. When do you reach for tensor parallelism rather than FSDP?

<details>
<summary>Answers</summary>

1. For a mean loss, the mean of the per-rank gradients equals the gradient on the whole batch. The experiment measured this: a difference of 1.5e-08, float rounding.
2. 3B × 16 bytes is 48 GB of state, which fits (with room for activations if you use mixed precision and checkpointing). FSDP adds communication and complexity for no gain. Use DDP if you want speed, or one GPU if speed is fine.
3. ZeRO-3 on 8 GPUs: 26 GB per GPU of state, which fits, with room for activations. ZeRO-1: 72 GB per GPU, which is under 80 GB but leaves almost nothing for activations, so it will not train in practice. Activations, buffers and fragmentation all count, and they are not sharded by data parallelism.
4. Each GPU sends and receives `2(N−1)/N` times the gradient size, which tends to 2×. The implication is that bandwidth and latency of the interconnect set the floor, and more GPUs do not shrink the per-GPU communication; only fewer parameters or faster links do.
5. The model is tiny (microseconds of compute per step), and communication plus process overhead dominates; also the ranks share the same CPU cores. On GPUs with a large model, compute per step is long, the all-reduce is overlapped with backward, and the speedup approaches the GPU count.
6. Every epoch sees the same shuffle on each rank, which weakens training randomness. Logging from every rank gives duplicate runs or corrupted metrics; guard with `rank == 0`.
7. When a model state does not fit even sharded, a single layer is too large to gather, or ZeRO-3's constant weight all-gathers are too slow on your interconnect. Tensor parallelism is used inside a node with fast links, typically combined with pipeline and data parallelism.

</details>

### Journal prompt

In `ml-lab/journal/day-039.md`: *"Take the largest training job you could imagine your team running. Do the memory arithmetic: parameters, bytes per parameter, GPUs. Does it fit on one GPU? Which scheme would you pick, and why not the next one up? What would you measure before spending money?"*

### Study with NotebookLM

Add to your Week 8 notebook: this session, the [ZeRO paper](https://arxiv.org/abs/1910.02054), the [PyTorch FSDP tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html), the [DDP notes](https://docs.pytorch.org/docs/stable/notes/ddp.html) and the Databricks [distributed training page](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/distributed-training).

Prompts to run:

1. "Explain the ZeRO stages with a worked memory example for a 7B model on 8 GPUs, then show where activations fit in."
2. "Compare DDP, FSDP, tensor parallelism and pipeline parallelism in a table: what is split, what is communicated, which interconnect they need."
3. "Quiz me on distributed training: ten scenario questions where I must choose the least complicated scheme that works."

## Stretch goals (optional)

- Run DDP with 4 processes (`--nproc_per_node=4`). Does the gradient check still hold? What happens to the time?
- Make the model 100× bigger (hidden size 2048, more layers) and compare world size 1 vs 2 again. Where does the crossover happen on your machine?
- Add activation numbers to `parallelism_math.py` using Day 28's `transformer_activation_gb` and re-answer "does 13B fit with ZeRO-1?".
- Convert the DDP script to Lightning's `strategy="ddp"` (Day 30) and compare the lines of code.
- Read how PyTorch's `DistributedSampler` pads the dataset so every rank gets the same number of batches, and write a test.

## Further reading

- S. Rajbhandari et al., [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054).
- PyTorch, [Distributed Data Parallel notes](https://docs.pytorch.org/docs/stable/notes/ddp.html) and the [FSDP tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html).
- M. Shoeybi et al., [Megatron-LM](https://arxiv.org/abs/1909.08053); Y. Huang et al., [GPipe](https://arxiv.org/abs/1811.06965).
- Databricks, [Distributed training in notebooks](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/distributed-training).
- Hugging Face, [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): a long, practical guide to all of the above.
- Tomorrow: [Day 40](day-040-month-2-capstone-databricks-deep-model.md), the Month 2 capstone.

## New terms

**data parallelism**, **rank**, **world size**, **process group**, **all-reduce**, **ring all-reduce**, **NCCL**, **gloo**, **`torchrun`**, **`DistributedSampler`**, **model state**, **ZeRO**, **FSDP / FSDP2 (`fully_shard`)**, **`DTensor`**, **reduce-scatter**, **all-gather**, **tensor parallelism**, **pipeline parallelism**, **pipeline bubble**, **3D parallelism**, **straggler**, **`TorchDistributor`**
