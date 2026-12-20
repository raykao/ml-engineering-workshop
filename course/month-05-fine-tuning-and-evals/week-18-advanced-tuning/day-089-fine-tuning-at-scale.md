# Day 89 — Fine-tuning at scale: multi-GPU, DeepSpeed/FSDP, managed jobs, cost estimation

> **Month 5 · Week 18 · Session 89 of 120** · ~2 hours
> **Prerequisites:** Day 83 (LoRA and QLoRA memory maths); Day 84 (the TRL recipe and cloud GPU prices); Month 2 (backpropagation, optimizers, mixed precision)
> **You will leave with:** a tested calculator that predicts memory, time and cost for a fine-tuning job, a real sharded training run on two CPU processes, and validated accelerate configs and a managed-job spec ready for a GPU

## Learning objectives

- **Explain** where training memory goes (weights, gradients, optimizer states, activations, logits) and estimate each term for a given model.
- **Compare** data parallelism, ZeRO (Zero Redundancy Optimizer) stages 1–3 and FSDP (Fully Sharded Data Parallel), and pick one for a given model and GPU budget.
- **Estimate** training FLOPs (floating-point operations), wall-clock time and cost from the token count, and sanity-check a vendor quote.
- **Configure** `accelerate` for FSDP2 and DeepSpeed, and validate the configs without a GPU.
- **Choose** between a rented VM, Azure Machine Learning, Databricks and Hugging Face Jobs for a fine-tuning run.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 88 |
| 0:10–0:50 | Learn | Memory anatomy; parallelism strategies; FLOPs and cost; managed jobs |
| 0:50–1:45 | Build | Memory and cost calculator → FSDP2 on two CPU processes → validate configs → read the job spec |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. What makes constrained decoding produce valid JSON (JavaScript Object Notation) every time, and what can it still get wrong?
2. Why does a linear probe on frozen features train in seconds, when a LoRA (Low-Rank Adaptation) fine-tune takes minutes?
3. From Day 83: how many bytes does one parameter cost in NF4 (4-bit NormalFloat) with double quantization?

<details>
<summary>Answers</summary>

1. At each slot the decoder may only choose among allowed continuations, so the output always parses and matches the schema. It can still choose the *wrong* allowed value: validity isn't accuracy.
2. The probe needs one forward pass per example and then fits a small logistic regression; nothing flows back through the transformer. LoRA needs a forward and a backward pass through all 30 layers on every step.
3. About 0.5 bytes for the 4-bit value plus about 0.03 bytes of quantization constants, so roughly 0.53 bytes.

</details>

## Learn (40 min)

### 1. Where the memory goes

Everything in Week 17 fitted on one CPU because SmolLM2-135M is tiny. At 8 billion parameters, memory is the first wall you hit, so start by understanding what fills it. A training step keeps five kinds of tensor in GPU memory:

| Term | Full fine-tuning (bytes) | Why |
| --- | --- | --- |
| Weights | 2 per parameter | bf16 (bfloat16) copy used in the forward and backward passes |
| Gradients | 2 per parameter | one per weight, in bf16 |
| Optimizer states | 12 per parameter | an fp32 (32-bit floating point) **master copy** of the weights, plus Adam's two moment estimates |
| Activations | ~34 × s × b × h per layer | intermediate results kept for the backward pass |
| Logits | s × b × V × 4 × 2 | fp32 scores over the vocabulary, and their gradient |

So mixed-precision Adam costs **16 bytes per parameter** before you've processed a single token. That number comes from the ZeRO paper and is worth memorising. In the activation and logit formulas, $s$ is the sequence length, $b$ the micro-batch size, $h$ the hidden size and $V$ the vocabulary size.

Two things on that list surprise people:

- **Activations scale with tokens, not parameters.** Double the sequence length or micro-batch and they double. **Activation checkpointing** (Day 84) keeps only each layer's input (2 × s × b × h bytes) and recomputes the rest during the backward pass. That costs about one extra forward pass, roughly 20–30% more compute.
- **The logits can be the biggest single tensor.** Qwen3 has a vocabulary of 151,936 tokens. At sequence length 1,024 and micro-batch 4, the fp32 logits and their gradient take 5 GB, more than all the checkpointed activations together. Kernels that compute the loss in chunks without materialising all the logits exist for exactly this reason.

LoRA changes the picture completely. The base model is frozen, so it needs no gradients and no optimizer state: just 2 bytes per parameter in bf16. Only the small adapter pays the full 16 bytes. QLoRA (quantized LoRA) goes further and stores the frozen linear layers in NF4 at about 0.53 bytes per parameter. The embeddings and output head usually stay in bf16, which matters for models with a large vocabulary.

> **In production:** when a job fails with CUDA (Compute Unified Device Architecture) out-of-memory, this table tells you which knob to turn. If weights and optimizer state dominate, change the method (LoRA, QLoRA) or shard them (ZeRO, FSDP). If activations dominate, turn on checkpointing or reduce the micro-batch and add **gradient accumulation**. If the logits dominate, shorten sequences or use a chunked loss.

### 2. Spreading a job across GPUs

**Data parallelism** (PyTorch's **DDP**, Distributed Data Parallel) is the simplest approach. Every GPU holds a full copy of the model and processes a different slice of each batch. After the backward pass, an **all-reduce** averages the gradients so every replica takes the same optimizer step. It makes training faster, but it saves no memory: each GPU still needs all 16 bytes per parameter.

**ZeRO**, from Microsoft's DeepSpeed, removes that redundancy in three stages. Each GPU keeps only a $1/N$ shard of:

| Stage | Sharded across N GPUs | Per-GPU model state (full fine-tuning) |
| --- | --- | --- |
| ZeRO-1 | optimizer states | 2 + 2 + 12/N bytes per parameter |
| ZeRO-2 | + gradients | 2 + (2 + 12)/N |
| ZeRO-3 | + weights | 16/N |

ZeRO-3 needs extra communication. Before each layer runs, the GPUs **all-gather** that layer's full weights, use them, and free them again. After the backward pass, a **reduce-scatter** leaves each GPU with only its shard of the gradients. **FSDP** is PyTorch's native implementation of the same idea. `FULL_SHARD` (in FSDP2, `reshard_after_forward=True`) corresponds to ZeRO-3, and `SHARD_GRAD_OP` corresponds to ZeRO-2. FSDP2, the `fully_shard` API, represents each parameter as a sharded `DTensor`, and it's what new code should use.

An infrastructure analogy: ZeRO-3 is RAID 0 striping for model states. Each disk (GPU) holds one stripe, and a read (a layer's forward pass) fetches the stripe from every disk. The analogy breaks in one important way: training reads *every* stripe on *every* step, twice. That's why the interconnect matters so much. NVLink inside a node gives hundreds of GB/s, PCIe much less, and InfiniBand connects nodes. ZeRO-3 over a slow network can be slower than ZeRO-2.

Two more strategies exist for models too large even for that:

- **Tensor parallelism** splits individual matrix multiplications across GPUs (Megatron-LM).
- **Pipeline parallelism** puts different layers on different GPUs.

Both need fast links and code changes. For fine-tuning models up to roughly 70B parameters with LoRA, FSDP or ZeRO is usually enough.

| | DeepSpeed (ZeRO) | PyTorch FSDP2 |
| --- | --- | --- |
| Where it comes from | Microsoft, separate `deepspeed` package | built into PyTorch |
| Configuration | JSON config (or accelerate YAML) | Python API or accelerate YAML |
| Offloading to CPU or NVMe (Non-Volatile Memory Express) | mature (ZeRO-Offload, ZeRO-Infinity) | parameter offload to CPU |
| QLoRA | supported (ZeRO-3 with 4-bit storage needs care) | supported via `bnb_4bit_quant_storage` |
| Hugging Face integration | Trainer, accelerate | Trainer, accelerate |

**accelerate** is the switch between them. The training script stays the same (TRL's trainers already use accelerate), and a YAML file chooses DDP, FSDP or DeepSpeed, the number of processes and the precision. You then run `accelerate launch --config_file fsdp2.yaml train.py`. Under FSDP, turn on activation checkpointing in the FSDP config (`fsdp_activation_checkpointing: true`), not with the Trainer flag.

### 3. FLOPs, time and money

The rule of thumb from scaling-law work (Kaplan et al. 2020): training costs about **6 FLOPs per parameter per token**. That's 2 for the forward pass and 4 for the backward pass, which computes gradients for both the activations and the weights:

$$\text{FLOPs} \approx 6 \, N \, T$$

In words: total compute is six times the parameter count times the number of training tokens. LoRA skips the weight gradients of the frozen base, so it's closer to $4NT$. Activation checkpointing adds a recomputed forward pass, $+2NT$.

To turn FLOPs into hours, divide by what the GPU actually delivers. That's the peak bf16 throughput (989 TFLOP/s dense on an H100, 312 on an A100, 65 on a T4) times the **MFU (model FLOPs utilization)**. A well-tuned run reaches 30–45% MFU; a first attempt is often 15–25%.

$$\text{hours} = \frac{\text{FLOPs}}{\text{peak} \times \text{MFU} \times \text{GPUs} \times 3600}$$

Worked example: QLoRA on Qwen3-8B, with 20,000 triage issues × 250 tokens × 3 epochs = 15 million tokens. With checkpointing, that's $6 \times 8.19\times10^{9} \times 1.5\times10^{7} = 7.4\times10^{17}$ FLOPs. One H100 at 35% MFU delivers $3.46\times10^{14}$ FLOP/s, so the run takes about 2,100 seconds, 0.59 hours. At $2.69/hour, that's $1.59; with a 1.5× overhead for setup, evaluation and the run you'll redo, it's $2.39. The calculator in today's lab prints exactly these numbers. Notice how little the GPU time costs compared with the engineer's time. For fine-tuning, the expensive mistakes are wrong data and missing evals, not GPU rental.

> **In production:** always estimate before you launch, then compare with the first 50 steps of the real run. If tokens per second is 3× below your estimate, something is wrong: data loading, padding waste, checkpointing you forgot to turn off, or a slow interconnect.

### 4. Managed jobs: who runs the GPUs

You can rent a VM and SSH in (Day 84's RunPod and Azure options). Managed job services add queuing, scale-to-zero, logging, lineage and identity. Names change often in this space; these are current as of December 2026:

- **Azure Machine Learning command jobs.** A YAML spec names the code, the command, an environment (a Docker image) and a compute cluster that can scale to zero. For multi-node PyTorch, add `distribution: {type: pytorch, process_count_per_instance: N}`, and Azure ML starts one process per GPU. DeepSpeed is supported as a first-class launcher. Jobs are tracked in MLflow automatically.
- **Databricks AI Runtime.** This is serverless GPU compute (A10 and H100) for training and fine-tuning, with a `@distributed` decorator for DDP, FSDP or DeepSpeed in notebooks and CLI (command-line interface) jobs. The older **Foundation Model Fine-tuning** API was deprecated, and new installs were blocked from 14 August 2026; Databricks points users to AI Runtime instead.
- **Hugging Face Jobs.** `hf jobs run` (Docker-like) or `hf jobs uv run script.py` with `--flavor a10g-small`, `l4x4`, `a100-large`, `h200` and so on. Billing is per second from your Hugging Face credit balance; for example, `t4-small` costs $0.40/hour, `a100-large` $2.50/hour and `h200` $5.00/hour.
- **Others.** AWS SageMaker training jobs and Google Vertex AI custom training fill the same role on those clouds.

Pick the one where your data and identity already live. Data egress, network isolation and who can approve a run usually matter more than a few cents per GPU-hour.

## Build (55 min)

The reference solution is [`labs/week_18/day_089_scale.py`](../../../labs/week_18/day_089_scale.py). The calculator is [`labs/week_18/scale.py`](../../../labs/week_18/scale.py), tested in [`labs/week_18/test_scale.py`](../../../labs/week_18/test_scale.py). The sharded run is [`labs/week_18/fsdp_cpu_demo.py`](../../../labs/week_18/fsdp_cpu_demo.py), and the configs are in [`labs/week_18/configs/`](../../../labs/week_18/configs/).

```bash
uv run python labs/week_18/day_089_scale.py      # ~30 s
uv run pytest labs/week_18/test_scale.py
```

### Step 1 — Write the memory model (15 min)

In `scale.py`, write `model_state_bytes(model, method, zero_stage, n_gpus)`. It returns per-GPU bytes for weights, gradients and optimizer states using the table in Learn section 1, then divides by `n_gpus` from the ZeRO stage that shards each term. Add `activation_bytes` (34 × s × b × h per layer, or 2 × s × b × h per layer plus one recomputed layer with checkpointing, plus the logits) and `training_memory_gb`, which adds a 10% allowance for the CUDA context and fragmentation.

Check the LoRA parameter counts against Day 83's formula: Qwen3-8B with $r = 16$ on all seven projections has 43,646,976 adapter parameters. `ModelShape` rounds this to 43.6M, and the test checks the rounded value against the formula to within 1%. Then print the table for one GPU at sequence length 1,024, micro-batch 4, with checkpointing:

```text
        model method  weights  grads  optimizer  activations  logits  total
   Qwen3-1.7B   full      3.4    3.4       20.6          0.8     5.0   36.6
   Qwen3-1.7B   lora      3.5    0.0        0.2          0.8     5.0   10.4
   Qwen3-1.7B  qlora      1.4    0.0        0.2          0.8     5.0    8.1
     Qwen3-8B   full     16.4   16.4       98.3          1.8     5.0  151.6
     Qwen3-8B   lora     16.5    0.1        0.5          1.8     5.0   26.2
     Qwen3-8B  qlora      6.3    0.1        0.5          1.8     5.0   15.0
Llama-3.1-70B   full    141.2  141.2      847.2          6.5     4.2 1254.3
Llama-3.1-70B   lora    141.6    0.4        2.5          6.5     4.2  170.7
Llama-3.1-70B  qlora     40.9    0.4        2.5          6.5     4.2   60.0
```

**What just happened?** Full fine-tuning of an 8B model needs about 150 GB, two 80 GB GPUs at the very least. LoRA cuts that to 26 GB (one A100 or H100), and QLoRA to 15 GB, which just about fits a 16 GB T4 or a 24 GB L4. For Qwen3-8B, QLoRA's weights come to 6.3 GB, not the 4.3 GB you'd get by multiplying everything by 0.53, because the 1.2 billion embedding and output-head parameters stay in bf16. Llama-3.1-70B with QLoRA fits on one 80 GB GPU, which is exactly the result the QLoRA paper became famous for.

As a cross-check, run `uv run accelerate estimate-memory Qwen/Qwen3-8B --library_name transformers --dtypes float32 float16 int4`. It loads only the config and reports 14.1 GB for float16 weights and "56.39 GB" for "Training using Adam". That's a simpler model: four copies of the weights in the same precision, with no fp32 master copy and no activations. Treat it as a lower bound.

### Step 2 — Activations, logits and ZeRO (10 min)

```text
checkpointing=False micro_batch=1: activations=  5.1 GB  logits= 1.2 GB  total= 25.8 GB
checkpointing=False micro_batch=4: activations= 20.5 GB  logits= 5.0 GB  total= 46.9 GB
checkpointing=True  micro_batch=1: activations=  0.4 GB  logits= 1.2 GB  total= 20.6 GB
checkpointing=True  micro_batch=4: activations=  1.8 GB  logits= 5.0 GB  total= 26.2 GB
ZeRO-0: weights= 141.2  grads= 141.2  optimizer= 847.2  per-GPU total=1254.3 GB
ZeRO-1: weights= 141.2  grads= 141.2  optimizer= 105.9  per-GPU total= 438.9 GB
ZeRO-2: weights= 141.2  grads=  17.6  optimizer= 105.9  per-GPU total= 303.0 GB
ZeRO-3: weights=  17.6  grads=  17.6  optimizer= 105.9  per-GPU total= 167.1 GB
```

**What just happened?** Without checkpointing, raising the micro-batch from 1 to 4 adds 15 GB of activations to the LoRA run. With checkpointing it adds 1.4 GB, but the logits still grow by 3.8 GB. Full fine-tuning of a 70B model across 8 GPUs still needs 167 GB per GPU even at ZeRO-3. Eight 80 GB GPUs aren't enough: you need 16 or more, or ZeRO-Offload to move optimizer state into CPU memory. This is why almost everyone fine-tunes 70B models with LoRA.

### Step 3 — Time and money (10 min)

Write `training_flops`, `training_hours` and `cost_usd` (with a 1.5× overhead). The lab finds the cheapest *real* offering that fits each job with 10% headroom: Hugging Face Jobs T4 and L4 flavours, Kaggle's free T4 × 2, Azure NC A100 v4 sizes, and RunPod H100 pods. It uses 30% MFU for T4 and L4 and 35% for A100 and H100. December 2026 list prices:

```text
     model method  gpu  GB/GPU gpus hours cost $                            where
Qwen3-1.7B  qlora   T4     8.1    1  2.21   1.32                 HF Jobs t4-small
Qwen3-1.7B  qlora H100     8.1    1  0.12    0.5              RunPod Community 1x
  Qwen3-8B  qlora   T4    11.2    2  5.25    0.0 Kaggle T4 x2 (free weekly quota)
  Qwen3-8B  qlora   L4    15.0    1  5.64   6.77                     HF Jobs l4x1
  Qwen3-8B  qlora A100    15.0    1  1.88  10.33            Azure NC24ads A100 v4
  Qwen3-8B  qlora H100    15.0    1  0.59   2.39              RunPod Community 1x
  Qwen3-8B   lora   T4    16.8    -     -      -                 no offering fits
  Qwen3-8B   lora   L4    12.1    4  1.41   8.04                     HF Jobs l4x4
  Qwen3-8B   full A100    43.5    4  0.62  13.77            Azure NC96ads A100 v4
  Qwen3-8B   full H100    43.5    4   0.2   3.18              RunPod Community 4x
```

(Some rows are omitted; the lab prints all 16.)

**What just happened?** The fastest GPU is also the cheapest here. An H100 costs 7× more per hour than a T4 but delivers 15× the peak bf16 throughput, so the QLoRA run costs $2.39 on an H100 and $10.33 on the Azure A100. Kaggle's free T4 pair can do the 8B QLoRA in about 5 hours, but only by sharding a QLoRA model across two GPUs (FSDP with `bnb_4bit_quant_storage`), which is fiddly. One caveat the table hides: T4s have no native bf16, so you'd train in fp16. Every number here is an estimate; Step 6's habit of comparing against the first 50 real steps is what keeps it honest.

### Step 4 — A real sharded run on two CPU processes (10 min)

`fsdp_cpu_demo.py` builds a small two-layer network, wraps each `Linear` layer and then the whole model with `fully_shard`, and trains for 20 steps. Each rank sees a different slice of the data. The gloo backend stands in for NCCL (NVIDIA Collective Communications Library), so the all-gather and reduce-scatter calls are the same ones a GPU job makes.

```bash
uv run torchrun --nproc_per_node 2 labs/week_18/fsdp_cpu_demo.py
```

```text
rank 0/2 step  0: holds 8834 of 17668 parameters, loss 1.4223
rank 0/2 step 19: holds 8834 of 17668 parameters, loss 0.0075
rank 1/2 step  0: holds 8834 of 17668 parameters, loss 1.4157
rank 1/2 step 19: holds 8834 of 17668 parameters, loss 0.0075
```

**What just happened?** Each process stores exactly half of every parameter, and the optimizer state for that half. The two ranks start with different losses because they see different data, but they end with the same loss, 0.0075. That's how you can tell the gradients are synchronised: both ranks hold shards of one model, not two diverging models. `torchrun` is the same launcher that `accelerate launch` and Azure ML's PyTorch distribution use under the hood.

### Step 5 — Validate the accelerate configs without a GPU (5 min)

Read [`accelerate_fsdp2.yaml`](../../../labs/week_18/configs/accelerate_fsdp2.yaml) and [`accelerate_deepspeed_zero3.yaml`](../../../labs/week_18/configs/accelerate_deepspeed_zero3.yaml). The lab passes each one through accelerate's own launch-time validation (`_validate_launch_command`) and prints the environment an FSDP launch would give each process:

```text
accelerate_fsdp2.yaml: valid; FSDP, 4 processes, mixed precision bf16
   {'FSDP_VERSION': '2', 'FSDP_SHARDING_STRATEGY': 'FULL_SHARD', 'FSDP_AUTO_WRAP_POLICY': 'TRANSFORMER_BASED_WRAP', 'FSDP_STATE_DICT_TYPE': 'SHARDED_STATE_DICT', 'FSDP_ACTIVATION_CHECKPOINTING': 'true'}
accelerate_deepspeed_zero3.yaml: valid; DeepSpeed, 4 processes, mixed precision bf16
```

> **Not executed in the reference run:** launching either config needs 4 NVIDIA GPUs, and the DeepSpeed one also needs the `deepspeed` package. Expected behaviour per the [accelerate FSDP guide](https://huggingface.co/docs/accelerate/usage_guides/fsdp) and [DeepSpeed guide](https://huggingface.co/docs/accelerate/usage_guides/deepspeed): one process per GPU, with each GPU holding a quarter of the model states.

### Step 6 — Read the managed-job spec (5 min)

[`azureml_finetune_job.yml`](../../../labs/week_18/configs/azureml_finetune_job.yml) is an Azure ML CLI v2 command job. It installs pinned libraries, exports the Day 81 splits with `load_clean_splits`, and runs the Day 84 QLoRA recipe on one A100 from a cluster that scales to zero. Its comments show how to switch to `accelerate launch` with the FSDP2 config, and how to add a `distribution:` block for multi-node jobs. The Hugging Face Jobs equivalent is a single command:

```bash
hf jobs uv run --flavor a100-large --secrets HF_TOKEN labs/week_17/day_084_cloud_qlora_recipe.py
```

> **Not executed in the reference run:** both need a cloud account with GPU quota or credits. Expected behaviour per the [Azure ML distributed training guide](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-train-distributed-gpu?view=azureml-api-2) and the [Hugging Face Jobs guide](https://huggingface.co/docs/huggingface_hub/main/guides/jobs). The Hugging Face command also needs the data files next to the script, which the Azure job's export step creates. Before you launch, compare the first 50 steps' tokens per second with Step 3's estimate.

## Reflect (15 min)

### Check your understanding

1. Your LoRA run on Qwen3-8B runs out of memory on a 24 GB L4 at micro-batch 4. Name three changes, in the order you'd try them.
2. Why does plain DDP across 4 GPUs not let you fully fine-tune a model that doesn't fit on one?
3. What does ZeRO-3 shard that ZeRO-2 doesn't, and what does it cost?
4. A vendor quotes 40 hours on one A100 to QLoRA-tune an 8B model on 15M tokens. Is that plausible?
5. Why can the H100 be the cheapest option despite the highest hourly price?

<details>
<summary>Answers</summary>

1. Turn on activation checkpointing if it's off. Then drop to micro-batch 1 or 2 and add gradient accumulation to keep the effective batch size. Then shorten the maximum sequence length or switch to QLoRA. The table shows activations and logits are what grow with micro-batch.
2. DDP replicates the whole model, its gradients and its optimizer states on every GPU. It speeds training up but saves no memory per GPU.
3. The weights themselves. Each layer's full weights must be all-gathered before it runs, in both the forward and backward passes, which adds communication. Over a slow interconnect, that can make ZeRO-3 slower than ZeRO-2.
4. The estimate is about 1.9 hours at 35% MFU, or about 4.4 hours at a poor 15%. 40 hours suggests roughly 1.6% MFU. Ask what's wrong: data loading, padding, a CPU bottleneck, or many more tokens than stated.
5. Cost is price × time. The H100's throughput advantage (about 3× an A100, 15× a T4 in peak bf16) is bigger than its price premium, so it finishes the same FLOPs for fewer dollars.

</details>

### Journal prompt

Think of a team at work that wants to fine-tune an 8B model. Write the one-paragraph estimate you'd send them: method, GPU, hours, dollars and the assumptions behind them. Add the one measurement in the first 10 minutes of the run that would tell you the estimate is wrong.

### Study with NotebookLM

Add to your **Week 18** notebook: this session file; the [ZeRO paper](https://arxiv.org/abs/1910.02054); the [PyTorch FSDP2 tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html); the [accelerate FSDP guide](https://huggingface.co/docs/accelerate/usage_guides/fsdp); the [Databricks AI Runtime overview](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/overview).

Prompts:

- "Explain ZeRO stages 1, 2 and 3 as if I were a storage engineer, then tell me where the analogy breaks."
- "Give me five fine-tuning scenarios (model size, GPU, method) and quiz me on whether each fits in memory."
- "What should I measure in the first 50 steps of a multi-GPU run to know whether communication is the bottleneck?"

## Stretch goals (optional)

1. **Calibrate the calculator.** On a free Colab or Kaggle T4, run the Day 84 cloud recipe and record `torch.cuda.max_memory_allocated()` and tokens per second. How far off were the memory estimate and the MFU assumption?
2. **Four processes.** Run `fsdp_cpu_demo.py` with `--nproc_per_node 4`. How many parameters does each rank hold, and does the final loss change?
3. **Sequence length sweep.** Plot Qwen3-8B LoRA memory against sequence lengths from 512 to 8,192, with and without checkpointing. Where does each cross 80 GB?

## Further reading

- Rajbhandari et al., [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) (2020).
- Korthikanti et al., [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) (2022): the activation memory formulas.
- PyTorch, [Getting started with Fully Sharded Data Parallel (FSDP2)](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html).
- Hugging Face, [accelerate FSDP guide](https://huggingface.co/docs/accelerate/usage_guides/fsdp) and [DeepSpeed guide](https://huggingface.co/docs/accelerate/usage_guides/deepspeed).
- Hugging Face, [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): a free book on training across many GPUs.
- Managed jobs: [Azure ML distributed GPU training](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-train-distributed-gpu?view=azureml-api-2), [Databricks AI Runtime](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/overview), [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/main/guides/jobs).

## New terms

master weights (fp32 master copy), activation memory, data parallelism (DDP, Distributed Data Parallel), all-reduce, ZeRO (Zero Redundancy Optimizer) stages 1–3, all-gather, reduce-scatter, FSDP2 (`fully_shard`), tensor parallelism, pipeline parallelism, ZeRO-Offload, accelerate config, model FLOPs utilization (MFU), managed training job, AI Runtime (Databricks), Hugging Face Jobs
