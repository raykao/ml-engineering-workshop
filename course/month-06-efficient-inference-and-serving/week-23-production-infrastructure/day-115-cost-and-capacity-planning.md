# Day 115 — Cost and capacity planning: tokens per second per dollar, GPU selection, batching economics + week review

> **Month 6 · Week 23 · Session 115 of 120** · ~2 hours · **Friday: week project**
> **Prerequisites:** Day 105 (your quantization matrix), Day 107 (KV-cache sizing), Day 110 (your serving benchmark and goodput), Day 111 (GPU node pools)
> **You will leave with:** a reusable capacity model calibrated on your own measurements, a GPU selection table for an 8B model with live Azure prices, a batching curve that shows where cost and latency trade, a priced replica plan for your Week 22 server, and a Week 23 self-assessment

## Learning objectives

- **Estimate** whether a model fits on a GPU, how much KV cache remains, and how many concurrent sequences that allows.
- **Predict** decode throughput from memory bandwidth and compute with a roofline model, and calibrate it against a measurement.
- **Compare** GPUs and formats on cost per million tokens and tokens per second per dollar, including where the cheapest option breaks a latency SLO.
- **Produce** a replica count and monthly cost from a measured goodput number and a peak load.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 114 |
| 0:10–0:30 | Learn | Three questions every capacity plan answers; the roofline for decode |
| 0:30–1:40 | Build — Week project | Run the model, read the tables, write your capacity plan |
| 1:40–2:00 | Reflect | Check your understanding + Week 23 self-assessment + journal |

## Warm-up (10 min)

1. Why can't a static scanner prove `training_args.bin` is safe, even though nothing in it is on a denylist?
2. What does an OpenSSF model signature catch that a digest of `model.safetensors` alone doesn't?
3. From Day 107: what's the KV-cache size per token formula?
4. From Day 113: why is GPU utilisation a poor scaling signal?

<details>
<summary>Answers</summary>

1. It imports 13 classes that aren't on any allowlist (Accelerate, DeepSpeed and TRL config classes); unpickling would run their constructors, and a scanner can't know what those do.
2. Changes to any other file (config, tokenizer, chat template) and extra files added to the directory.
3. 2 (K and V) × layers × KV heads × head dimension × bytes per element.
4. It reports that a kernel ran, not how full the batch or KV cache is; it reads near 100% at batch size 1 and at batch size 128.

</details>

## Learn (20 min)

Every capacity plan for LLM serving answers three questions in order. Get the first one wrong and the others don't matter.

### 1. Does it fit, and how much room is left?

GPU memory holds the weights, the KV cache, activations and the runtime's overhead. vLLM's `--gpu-memory-utilization` (default 0.9) takes a fraction of the GPU and gives whatever the weights leave to the KV cache:

```text
weights        = parameters × bits per weight / 8
KV per token   = 2 × layers × KV heads × head dim × bytes          (Llama-3.1-8B: 2 × 32 × 8 × 128 × 2 = 128 KiB)
KV tokens      = (GPU memory × 0.9 − weights) / KV per token
max sequences  = KV tokens / context length
```

For Llama-3.1-8B, a 4,096-token sequence needs 0.5 GiB of KV cache, so eight such sequences take 4 GiB: about as much as the whole model's INT4 weights (4.2 GiB). That's why quantizing weights (Week 21) also buys concurrency, and why KV-cache quantization (FP8 KV in vLLM) exists.

### 2. How fast does it decode?

Each decode step reads every weight once, plus each sequence's KV cache, and does about 2 FLOPs per parameter per sequence. The step takes whichever is slower (this is a **roofline** model):

```text
memory time  = (weights + batch × context × KV per token) / memory bandwidth
compute time = 2 × parameters × batch / peak FLOPS
step time    = max(memory time, compute time) / efficiency
throughput   = batch / step time          TPOT = step time
```

In words: at small batches you're paying to stream the weights through the chip once per step, so adding sequences is nearly free. The **critical batch**, where weight-reading time equals compute time, is where batching stops being free. For an 8B BF16 model on an H100 NVL it's about 214. In practice, the KV-cache reads (which grow with batch × context) or the KV-cache *capacity* stop you well before that.

The `efficiency` factor (0.6 in the lab) accounts for kernels, scheduling and sampling overhead: real engines reach roughly 50–70% of the roofline. **Calibrate it**: run your benchmark (Day 109) on the target GPU, compare with the model, and adjust.

### 3. What does a token cost?

```text
$ per million tokens   = price per hour / (tokens per second × 3,600) × 1,000,000
tokens/s per $         = tokens per second / price per hour
replicas               = ceil( peak requests/s / (goodput per replica × headroom) )
```

Use **goodput** (requests per second that met the SLO, Day 109), not raw throughput, as the per-replica capacity, and size for **peak**, not average, with headroom (70% is a common starting point) for bursts and failover.

> **In production.** Price per GPU-hour is only one input. Azure reservations (1 or 3 years) and savings plans cut on-demand prices substantially; spot VMs are cheaper still but can be evicted with 30 seconds' notice, which suits batch inference and overflow capacity, not your only interactive replica. And GPU *availability* (quota and regional capacity) often decides the SKU before price does: request quota early.

## Build (70 min) — Week project: a capacity plan for your model

### Step 1 — Run the model (2 min)

```bash
uv run python labs/week_23/day_115_capacity.py      # seconds; one HTTPS call to the Azure Retail Prices API
```

[`day_115_capacity.py`](../../../labs/week_23/day_115_capacity.py) uses the functions in [`capacity.py`](../../../labs/week_23/capacity.py) (tested in `test_capacity.py`), your Day 105 matrix and your Day 110 report. Prices come from the public, unauthenticated [Azure Retail Prices API](https://learn.microsoft.com/rest/api/cost-management/retail-prices/azure-retail-prices), falling back to a snapshot dated 2026-12-19 when offline.

### Step 2 — Read the prices (5 min)

```text
Prices (eastus2, Linux, $/h) from live Azure Retail Prices API:
  Standard_D4s_v5               0.192  spot    0.050
  Standard_D16s_v5              0.768  spot    0.198
  Standard_NC4as_T4_v3          0.526  spot    0.333
  Standard_NV36ads_A10_v5       3.200  spot    0.715
  Standard_NC24ads_A100_v4      3.673  spot    0.746
  Standard_NC40ads_H100_v5      6.980  spot    3.891
  Standard_ND96isr_H100_v5     98.320  spot   18.170
  Standard_ND96isr_H200_v5     84.800  spot   84.800
```

These are list prices for eastus2 on 20 December 2026. Three things to notice:

- **The A10 looks expensive** because `NV36ads_A10_v5` is a large VM (36 vCPUs, 440 GiB RAM) built for graphics workstations; you pay for the whole VM. Price the *VM*, not the GPU.
- **The 8-GPU VMs** (`ND96isr_*`) include InfiniBand and are priced for training and multi-GPU inference; per GPU, the H100 SXM comes out at $12.29/h against $6.98/h for one H100 NVL.
- **The H200 row is suspicious**: on-demand and spot are identical, and 8× H200 is listed below 8× H100. A retail API row like that is often a placeholder. Always sanity-check prices with the Azure pricing calculator or your account team before a decision.

### Step 3 — Calibrate on your own machine (10 min)

Single-stream decode reads (almost) every weight per token, so file size × tokens per second is the memory bandwidth you actually achieved. From your Day 105 matrix:

```text
variant            MiB  tg tok/s  effective GB/s
F16              258.3      76.9            20.8
Q8_0             138.1     115.9            16.8
Q6_K             132.0     110.4            15.3
Q5_K_M           106.9      85.6             9.6
Q4_K_M           100.6      95.8            10.1
Q4_K_M+imat      100.6     123.9            13.1
Q3_K_M            89.2     140.0            13.1
Q2_K+imat         84.1     116.0            10.2
```

**What just happened?** If decode were purely bandwidth-bound, effective GB/s would be the same on every row, and Q4 would run 2.6× faster than F16. Instead it's 1.2–1.6×. For a 135M model, per-token fixed costs (dequantisation arithmetic, the 49,152-entry output layer, thread synchronisation) are a large share of the time. The roofline model is a *ceiling*; this is exactly why the lab derates it with an efficiency factor, and why you calibrate on the real model and hardware. For 8B+ models on GPUs, decode is much closer to bandwidth-bound.

### Step 4 — Choose a GPU for Llama-3.1-8B (15 min)

Each GPU × format at batch 1 and at B = min(sequences that fit at 4,096 tokens, 64), average context 2,048 tokens, efficiency 0.6, priced per GPU (VM price ÷ GPUs per VM). Spec-sheet bandwidth and dense 16-bit TFLOPS: T4 320 GB/s / 65; A10 600 / 125; A100 80 GB PCIe 1,935 / 312; H100 NVL 3,900 / 835; H100 SXM 3,350 / 989; H200 4,800 / 989.

| GPU | Format | Weights GiB | Seqs @4k | tok/s @1 | tok/s @B | TPOT @B | $/M @B | tok/s per $ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T4 | 16-bit | 15.0 | does not fit | | | | | |
| T4 | FP8 (W8A16) | 7.5 | 13 | 23 | 217 | 60.0 ms | 0.674 | 412 |
| T4 | INT4 | 4.2 | 20 | 40 | 388 | 51.5 ms | 0.376 | 738 |
| A10 | BF16 | 15.0 | 13 | 22 | 239 | 54.3 ms | 3.713 | 75 |
| A10 | INT4 | 4.2 | 34 | 75 | 897 | 37.9 ms | 0.991 | 280 |
| A100 80GB | BF16 | 15.0 | 114 | 71 | 2,235 | 28.6 ms | 0.456 | 609 |
| A100 80GB | INT4 | 4.2 | 135 | 243 | 3,425 | 18.7 ms | 0.298 | 932 |
| H100 NVL | BF16 | 15.0 | 139 | 143 | 4,505 | 14.2 ms | 0.430 | 645 |
| H100 NVL | FP8 | 7.5 | 154 | 282 | 5,941 | 10.8 ms | 0.326 | 851 |
| H100 NVL | INT4 | 4.2 | 160 | 489 | 6,902 | 9.3 ms | 0.281 | 989 |
| H100 SXM (of 8) | BF16 | 15.0 | 114 | 123 | 3,870 | 16.5 ms | 0.882 | 315 |
| H200 (of 8) | BF16 | 15.0 | 223 | 176 | 5,545 | 11.5 ms | 0.531 | 523 |

(Selected rows; the full table, including FP8 on every GPU, is in the log and in `output/day115_capacity.json`.)

**What just happened?** Read it as an engineer, not a shopper:

- **Fit first.** An 8B model in 16-bit doesn't fit a 16 GB T4 at all. (The T4 also has no BF16 support; it would run FP16.)
- **"FP8" on older GPUs is weight-only.** T4, A10 and A100 have no FP8 tensor cores (those need compute capability 8.9, Ada or Hopper), so vLLM runs FP8 checkpoints there as W8A16 with Marlin kernels: memory halves, compute stays 16-bit. On H100 and H200, FP8 is real W8A8.
- **The cheapest per token isn't always usable.** The T4 with INT4 looks cheap ($0.376/M), but at its batch its TPOT is 51.5 ms: over a 50 ms SLO, and its batch-1 speed (40 tok/s) is a slow chatbot. The A10 is cheap per hour and expensive per token, because a 600 GB/s card can't batch its way out of a VM price built for graphics.
- **Big GPUs win on cost per token because they batch.** The H100 NVL costs 13× the T4 per hour, yet in INT4 it delivers 1.3× the tokens per dollar (989 vs 738) while serving 64 sequences at a 9.3 ms TPOT instead of 20 at 51.5 ms, and it can run BF16, which the T4 can't hold at all.
- **Quantization is a cost lever twice over:** fewer bytes per step (faster decode) and more room for KV cache (bigger batches). INT4 on the H100 NVL is 1.5× the tokens per dollar of BF16 on the same card (989 vs 645). Week 21's eval matrix tells you whether quality allows it.

### Step 5 — The batching curve (10 min)

One H100 NVL, Llama-3.1-8B BF16, average context 2,048, TPOT SLO 50 ms:

```text
batch   tok/s  TPOT ms  $/M tok    bound  SLO
    1     143      7.0   13.529   memory  yes
    2     282      7.1    6.876   memory  yes
    4     546      7.3    3.549   memory  yes
    8    1028      7.8    1.886   memory  yes
   16    1839      8.7    1.054   memory  yes
   32    3038     10.5    0.638   memory  yes
   64    4505     14.2    0.430   memory  yes
  128    5941     21.5    0.326   memory  yes
  256   KV cache full: the scheduler queues or preempts
```

**What just happened?** From batch 1 to 128, cost per token falls **41×** (from $13.53 to $0.326 per million) while each user's TPOT only triples (7 → 21.5 ms). That's the economics of continuous batching in one table: the GPU streams the weights once per step no matter how many sequences ride along. The curve flattens as KV-cache reads grow, and at 256 sequences the cache is full (only 139 sequences of 4,096 tokens fit), so the scheduler queues or preempts. Every row is still memory-bound; the weights-only critical batch (214) is never reached because KV traffic and KV capacity bite first. Long contexts move that wall closer; short ones push it out.

The practical lesson: **a lightly loaded GPU is the most expensive way to serve tokens.** Batch-1 serving on an H100 NVL ($13.53/M) costs more per token than batch-1 INT4 on a T4 ($3.64/M). Consolidating traffic onto fewer, fuller replicas (shared pools, multi-LoRA serving, the routing of Day 113) is usually the biggest cost lever after model size.

### Step 6 — Price your own server (10 min)

The script takes your best Day 110 goodput for llama-server with Q4_K_M and sizes a fleet for a peak of 20 requests per second:

```text
SmolLM2-135M Q4_K_M, Standard_D4s_v5: goodput 2.413 req/s at concurrency 4 (SLO {'slo_ttft': 1.0, 'slo_tpot': 0.1}) -> 12 replicas for 20.0 req/s at 70% headroom = $1,682/month on demand, spot $434/month
Output tokens cost $0.63/M at the measured 84.5 tok/s per replica.
```

The arithmetic: ceil(20 / (2.413 × 0.7)) = ceil(11.8) = 12 replicas × $0.192/h × 730 h = $1,682 per month.

Two honest caveats to write into your plan: the goodput was measured on *your* machine's 4 threads, not on a `D4s_v5` (re-measure on the target SKU before you commit money), and the cost per token is the replica's *full-load* figure; at average load you pay for idle headroom too.

### Step 7 — Write your capacity plan (20 min)

Create `ml-lab/reports/week-23-capacity-plan.md` for the model you'll ship in the capstone (your Month 5 fine-tune, or SmolLM2 if you haven't one):

```markdown
# Capacity plan: <model> (<date>)

## 1. Workload and SLO
Peak and average requests/s, input and output token distributions, TTFT and TPOT targets.

## 2. Candidate deployments
Two or three rows from your Step 4 table (or your own GPU/CPU SKUs), with fit, batch, TPOT and $/M.

## 3. Measured calibration
Your measured goodput (Day 110), and the efficiency factor it implies.

## 4. Recommendation
SKU, format, replicas (min/max), monthly cost on demand / reserved / spot mix, and the autoscaling signal (Day 113).

## 5. Risks
Quota, regional capacity, price assumptions (dated), quality impact of quantization (link your Day 105 matrix).
```

Change the inputs in `day_115_capacity.py` (`peak_rps`, `CTX`, `EFF`, `REGION`, the `SKUS` map) to match your case and rerun it.

> **Not executed in the reference run:** no GPU benchmarks; every GPU figure above is a model, not a measurement. Expected behaviour per [vLLM's benchmarking docs](https://docs.vllm.ai/en/latest/benchmarking/): `vllm bench serve` on the target GPU gives you measured TTFT, TPOT and goodput to replace the efficiency assumption.

## Reflect (20 min)

### Check your understanding

1. An 8B model in BF16 on a 24 GB A10 with `--gpu-memory-utilization 0.9`: roughly how many 4,096-token sequences fit in the KV cache? Show the arithmetic.
2. Why does throughput rise almost linearly with batch size at small batches, and what stops it?
3. Why does the A10 come out at $3.71 per million tokens in BF16 while the A100 is $0.46, though the A10 VM is cheaper per hour?
4. Your measured goodput is 3 req/s per replica, peak load is 50 req/s, headroom 70%. How many replicas?
5. What does "FP8" mean on an A100 in vLLM, and why does it still help?

<details>
<summary>Answers</summary>

1. 24 GiB × 0.9 = 21.6 GiB, minus 15 GiB of weights ≈ 6.6 GiB; at 0.5 GiB per 4,096-token sequence that's 13 sequences (the table's figure).
2. Each step streams the weights once regardless of batch, so extra sequences share that cost; throughput grows until KV-cache reads dominate memory traffic, KV capacity runs out, or (at very large batches) compute becomes the bottleneck.
3. The A10 VM costs $3.20/h but has 600 GB/s and room for only 13 sequences in BF16; the A100 costs $3.67/h with 1,935 GB/s and 64+ sequences. Cost per token is price ÷ throughput, and the A100's throughput is ~9× higher.
4. ceil(50 / (3 × 0.7)) = ceil(23.8) = 24 replicas.
5. Weight-only FP8 (W8A16): weights are stored in 8 bits and dequantised to 16-bit for the matrix multiply with Marlin kernels, because the A100 has no FP8 tensor cores. It halves weight memory and weight-read traffic, so decode is faster and more KV cache fits.

</details>

### Week 23 self-assessment

Tick each item you can do *without notes*. For anything you can't, revisit the session in brackets before Week 24. Week 24 is the capstone: you'll use every item on this list.

**GPUs on Kubernetes (Day 111)**

- [ ] Explain what the device plugin advertises and what the scheduler doesn't know about a GPU. (Day 111)
- [ ] Say what the NVIDIA GPU Operator installs, and what AKS's managed GPU option installs for you. (Day 111)
- [ ] Choose between MIG, time-slicing and whole GPUs for an inference workload, and explain the memory-isolation difference. (Day 111)
- [ ] Write a DRA `ResourceClaimTemplate` that selects a GPU by attribute, and explain DeviceClass vs ResourceClaim. (Day 111)
- [ ] Create an AKS GPU node pool with the right driver option, taint and labels. (Day 111)

**Model storage and distribution (Day 112)**

- [ ] Compare hub, object storage, shared file systems and OCI registries for model weights. (Day 112)
- [ ] Push a model as an OCI artifact, attach a referrer, and pull it back by digest. (Day 112)
- [ ] Explain which artifact shapes an image volume can mount, and why a ModelKit mounts empty. (Day 112)
- [ ] Estimate a cold start and name the cache that removes each term. (Day 112)

**Serving on Kubernetes (Day 113)**

- [ ] Write probes, termination and rollout settings for an LLM server, and justify each. (Day 113)
- [ ] Autoscale on queue depth with KEDA and compute the HPA's desired replicas by hand. (Day 113)
- [ ] Explain InferencePool, the Endpoint Picker and prefix-cache-aware routing. (Day 113)
- [ ] Describe what a KServe `LLMInferenceService` generates. (Day 113)

**Supply-chain security (Day 114)**

- [ ] Explain how a pickle executes code and how static scanners detect it; interpret disagreements between scanners. (Day 114)
- [ ] Sign and verify a model directory with OpenSSF model signing, keyless and with a key. (Day 114)
- [ ] Add build-provenance and custom attestations in GitHub Actions and verify them with `gh attestation verify`. (Day 114)
- [ ] Say what an AI gateway adds and name its main policies. (Day 114)

**Cost and capacity (Day 115)**

- [ ] Compute weights, KV cache per token and maximum sequences for a model on a GPU. (Day 115)
- [ ] Predict decode throughput with a roofline model and calibrate it against a measurement. (Day 115)
- [ ] Compare GPUs on $/M tokens and tokens/s per $, and spot when the cheapest option breaks the SLO. (Day 115)
- [ ] Turn a measured goodput into a replica count and a monthly cost. (Day 115)

### Journal prompt

In `ml-lab/journal/day-115.md`: write a one-paragraph retrospective on Week 23. Which result changed your mental model most: image volumes silently mounting nothing, KEDA scaling on a queue while CPU said nothing, three scanners disagreeing on a real file from the Hub, or a 41× cost difference between batch 1 and batch 128? Add three retrieval questions that cover the whole week.

### Study with NotebookLM

Add to your **Week 23** notebook: this session file and your capacity plan. Prompts:

- "Using my capacity plan, what would change if peak load tripled and the context length doubled?"
- "Quiz me on the roofline model for decode: give me a GPU spec and a model, and ask for batch-1 tokens/s and the critical batch."
- "Make a one-page Week 23 summary: GPUs on Kubernetes, model distribution, serving, supply chain, cost."

## Stretch goals (optional)

- Add KV-cache quantization (FP8 KV: 1 byte per element) to the model and recompute the H100 NVL batching curve. What happens to the KV-full wall?
- Model Llama-3.1-70B on 2× and 4× H100 with tensor parallelism (weights and KV split across GPUs, plus an all-reduce cost) and compare with one H200.
- Fetch prices for two more regions and for the AMD `ND96isr_MI300X_v5` (8× MI300X, 192 GB each), add MI300X to the table, and note what you'd need to verify about software support before choosing it.

## Further reading

- [Azure Retail Prices API](https://learn.microsoft.com/rest/api/cost-management/retail-prices/azure-retail-prices) and the [Azure pricing calculator](https://azure.microsoft.com/pricing/calculator/).
- [Azure GPU-accelerated VM sizes](https://learn.microsoft.com/azure/virtual-machines/sizes/overview#gpu-accelerated).
- [vLLM: optimization and tuning](https://docs.vllm.ai/en/latest/configuration/optimization.html).
- [Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (2023)](https://arxiv.org/abs/2309.06180).
- [Williams, Waterman and Patterson, "Roofline: an insightful visual performance model" (2009)](https://dl.acm.org/doi/10.1145/1498765.1498785).

## New terms

roofline model, memory-bound vs compute-bound (decode), critical batch size, effective bandwidth, efficiency factor (calibration), cost per million tokens, tokens per second per dollar, W8A16 (weight-only FP8), Marlin kernels, compute capability, capacity headroom, reserved instances and savings plans, spot VM eviction, GPU quota
