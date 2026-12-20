# Month 6 — Efficient inference and production LLM serving

> Days 101–120 · ~40 hours · laptop CPU (central processing unit) is enough for every executed lab; GPU (graphics processing unit) parts are taught in full and marked where they need a GPU

## Why this month matters

A trained model is a cost centre until it's served. Serving a large language model (LLM) is
where your infrastructure experience pays off most, and where it misleads you most: the workload
is stateful (the KV, key–value, cache), memory-bandwidth-bound, batched in ways web traffic never
is, and its correctness can't be checked by a health probe. Month 6 makes models small, fast and
cheap, then runs them like any other production service, on infrastructure you already know.

The running model is `HuggingFaceTB/SmolLM2-135M-Instruct` (with the 360M sibling as a
speculative-decoding target). Every lab uses the *base* model so it runs on its own; wherever a
session says "your model", substitute the merged LoRA (Low-Rank Adaptation) fine-tune you built
in Month 5. The month ends with the **final capstone**: an issue-triage model that goes from an
eval spec to a quantized, signed, monitored deployment with automatic rollback.

## Outcomes

By Day 120 you can:

1. Explain numeric formats (FP32 and FP16, 32- and 16-bit floating point; BF16, bfloat16; FP8,
   8-bit floating point; INT8 and INT4, 8- and 4-bit integers) at the bit level, and implement
   affine quantization (scale, zero-point; per-tensor, per-channel, per-group) yourself.
2. Choose between GPTQ (post-training quantization for generative pre-trained transformers),
   AWQ (Activation-aware Weight Quantization), bitsandbytes and llama.cpp k-quants, and measure what quantization
   costs with perplexity *and* task evals.
3. Read a GGUF file (llama.cpp's single-file model format), convert and quantize a Hugging Face model with llama.cpp, and choose a
   release from an eval matrix of size, quality and speed.
4. Serve models with `llama-server`, Ollama and vLLM, explain PagedAttention, continuous
   batching and speculative decoding, and benchmark TTFT (time to first token), TPOT (time per
   output token), throughput and goodput.
5. Run LLM serving on Kubernetes: GPUs (device plugin, GPU Operator, MIG, Multi-Instance GPU, time-slicing,
   DRA, Dynamic Resource Allocation), model
   images and OCI (Open Container Initiative) artifacts, KServe, the Gateway API Inference
   Extension, and autoscaling on queue depth.
6. Secure the model supply chain (safetensors, pickle scanning, OpenSSF model signing, artifact
   attestations) and plan capacity and cost per million tokens or requests.
7. Ship an end-to-end model product with evals first, gates at every stage, and a rollback you've
   rehearsed.

## Sessions

| Week | Day | Session |
| --- | --- | --- |
| **21 — Quantization and model formats** | 101 | [Numeric formats: FP32, FP16, BF16, FP8, INT8, INT4; quantization math (scale, zero-point)](week-21-quantization-and-formats/day-101-numeric-formats-and-quantization-math.md) |
| | 102 | [Post-training quantization: GPTQ, AWQ, bitsandbytes; measuring quality loss with evals](week-21-quantization-and-formats/day-102-post-training-quantization.md) |
| | 103 | [GGUF internals: metadata, tensor layout, k-quants (`Q4_K_M` and friends), importance matrices](week-21-quantization-and-formats/day-103-gguf-internals.md) |
| | 104 | [llama.cpp: build it, convert Hugging Face → GGUF, quantize, `llama-bench`, perplexity](week-21-quantization-and-formats/day-104-llama-cpp.md) |
| | 105 | [Week project: quantization eval matrix for your fine-tuned model](week-21-quantization-and-formats/day-105-quantization-eval-matrix.md) |
| **22 — LLM serving engines** | 106 | [`llama-server` and Ollama: OpenAI-compatible APIs, Modelfiles, CPU, Apple Silicon and edge](week-22-llm-serving-engines/day-106-llama-server-and-ollama.md) |
| | 107 | [vLLM: PagedAttention, continuous batching, multi-LoRA serving](week-22-llm-serving-engines/day-107-vllm.md) |
| | 108 | [The wider field: TensorRT-LLM, SGLang, ONNX Runtime GenAI; speculative decoding](week-22-llm-serving-engines/day-108-the-wider-field-and-speculative-decoding.md) |
| | 109 | [Benchmarking LLM serving: TTFT, TPOT, throughput, goodput](week-22-llm-serving-engines/day-109-benchmarking-llm-serving.md) |
| | 110 | [Week project: serve your model three ways and benchmark them](week-22-llm-serving-engines/day-110-serve-three-ways-and-benchmark.md) |
| **23 — Production infrastructure** | 111 | [GPUs on Kubernetes: NVIDIA GPU Operator, device plugin, MIG, time-slicing, AKS node pools](week-23-production-infrastructure/day-111-gpus-on-kubernetes.md) |
| | 112 | [Model storage and distribution: object storage, OCI artifacts for models, caching, cold starts](week-23-production-infrastructure/day-112-model-storage-and-distribution.md) |
| | 113 | [LLM serving on Kubernetes: KServe + vLLM, Gateway API Inference Extension, autoscaling on queue depth](week-23-production-infrastructure/day-113-llm-serving-on-kubernetes.md) |
| | 114 | [Model supply-chain security: model signing, pickle scanning, attestations, AI gateways](week-23-production-infrastructure/day-114-model-supply-chain-security.md) |
| | 115 | [Cost and capacity planning: tokens per second per dollar, GPU selection, batching economics + week review](week-23-production-infrastructure/day-115-cost-and-capacity-planning.md) |
| **24 — Final capstone** | 116 | [Capstone design: an end-to-end model product of your choice; evals first](week-24-final-capstone/day-116-capstone-design-evals-first.md) |
| | 117 | [Train or fine-tune, then evaluate](week-24-final-capstone/day-117-train-then-evaluate.md) |
| | 118 | [Quantize and export (GGUF and/or ONNX), package, sign](week-24-final-capstone/day-118-quantize-package-sign.md) |
| | 119 | [Deploy with CI/CD, monitoring, eval gates and rollback](week-24-final-capstone/day-119-deploy-gates-and-rollback.md) |
| | 120 | [**Demo day**, write-up, and your next-12-months learning plan](week-24-final-capstone/day-120-demo-day-and-learning-plan.md) |

### Week by week

- **Week 21 — Quantization and model formats.** Bits first: you implement symmetric and
  asymmetric quantization with per-channel and per-group scales and test them, then quantize
  SmolLM2's linear layers to INT8 and INT4 with round-to-nearest and measure the perplexity cost.
  GPTQ, AWQ, LLM.int8() and NF4 (4-bit NormalFloat) are taught in depth (they need GPUs). You take a real GGUF file apart
  with the `gguf` package, run llama.cpp's converter, quantizer, `llama-bench` and
  `llama-perplexity`, and finish with an eval matrix that picks a quantization by evidence.
- **Week 22 — LLM serving engines.** `llama-server` behind the `openai` client and Ollama with a
  Modelfile; vLLM's PagedAttention (with a block-allocator simulation you test), continuous
  batching and multi-LoRA serving; TensorRT-LLM, SGLang's RadixAttention and ONNX (Open Neural Network Exchange) Runtime GenAI;
  a speculative-decoding demo whose output provably equals the target model's. You write an
  async streaming benchmark client and use it to serve and compare one model three ways.
- **Week 23 — Production infrastructure.** GPUs on Kubernetes and AKS (Azure Kubernetes Service)
  GPU node pools, including MIG (Multi-Instance GPU), time-slicing and DRA (Dynamic Resource
  Allocation); models as OCI artifacts and image volumes, pushed with ORAS (OCI Registry As Storage) to a local registry;
  `llama-server` on a kind cluster with probes and autoscaling, next to the KServe and Gateway API
  Inference Extension manifests for GPU clusters; model signing, pickle scanning and attestations;
  and cost per million tokens from measured throughput and current prices.
- **Week 24 — Final capstone.** Evals first (spec, baselines, contamination check), a LoRA
  fine-tune gated on quality, capability regression and non-inferiority, a quantized GGUF chosen by
  a pre-registered packaging gate, a signed release published as a model image, a deployment
  whose post-deploy eval gate catches a healthy-but-wrong model and rolls it back, then demo
  day and a learning plan for the next twelve months.

## Prerequisites, accounts and costs

- **Prerequisites:** Months 1–5, especially Month 4 (the KV cache, attention) and Month 5 (LoRA
  fine-tuning and LLM evals). If you skipped Month 5, every lab still runs on the base model.
- **Local tools:** Docker, [kind](https://kind.sigs.k8s.io/docs/user/quick-start/) and `kubectl` (Weeks 23–24),
  `gh` (Day 114 and the capstone workflows). The labs download the prebuilt llama.cpp release,
  a matching llama.cpp source checkout (for the converter) and ORAS into `~/.cache`; nothing is
  compiled. Building llama.cpp from source with CMake is taught on Day 104 as the path for your
  own machine.
- **Disk and time:** about 6 GB in the reference run, across `~/.cache` (models, llama.cpp,
  ORAS) and the git-ignored `labs/week_2x/output/` folders (GGUF files, the capstone), plus
  container images.
  Every lab runs in under about five minutes on a laptop CPU.
- **Accounts:** a GitHub account (free) for the capstone's workflows, GitHub Container Registry
  and artifact attestations (free for public repositories). An Azure subscription is optional:
  the AKS and GPU steps are written out in full, but the reference run executed their CPU and
  kind equivalents.
- **Costs if you run the GPU parts:** on-demand prices in East US 2 retrieved in December 2026
  were about $0.53/h for an NVIDIA T4 VM (virtual machine) (Standard_NC4as_T4_v3), $3.67/h for one A100 80 GB
  (Standard_NC24ads_A100_v4) and $6.98/h for one H100 NVL (Standard_NC40ads_H100_v5), with spot
  prices 35–80 % lower. A focused afternoon of vLLM experiments on a T4 or A100 costs a few
  dollars to tens of dollars; delete node pools when you're done. Google Colab and Kaggle offer
  free T4 GPUs, enough for vLLM with a small model.

## Reference labs

Each session's Build section links to a reference solution in [labs/](../../labs/)
(`labs/week_21` to `labs/week_24`). Do the lab yourself in your own `ml-lab` repository first,
then compare. Sessions quote real output from the reference run on a laptop CPU; your timings
will differ.

```bash
uv sync                                                    # once
uv run python labs/week_21/day_104_llama_cpp.py            # run any lab as a script
uv run pytest labs/week_21 labs/week_22 labs/week_23 labs/week_24   # run this month's tests
```

Labs that start servers bind to `127.0.0.1` only and stop them on exit; labs that create a kind
cluster delete it at the end (set `KEEP=1` to keep it). The capstone's GitHub Actions workflows
are in [labs/week_24/workflows/](../../labs/week_24/workflows/), ready to copy into your
repository's `.github/workflows/`.

## Milestone and portfolio artifact

The course milestone for Month 6 is: *quantize (GGUF, INT4), serve with llama.cpp and vLLM on
GPU Kubernetes, benchmark, secure the model supply chain*. Your portfolio artifact is the
**final capstone** in `ml-lab`: an end-to-end model product with an eval spec written first,
gated training, a quantized and signed release, a deployment with monitoring, a post-deploy eval
gate and a rehearsed rollback, a write-up in which every claim points at evidence, and a recorded
five-minute demo.

## Suggested NotebookLM setup for this month

Create one NotebookLM notebook per week, plus a **Final capstone** notebook for Week 24. For
each, add:

- the five session files for that week,
- the "Further reading" links you actually read (the vLLM and PagedAttention papers, the
  llama.cpp READMEs, the Kubernetes and KServe docs),
- your journal entries and, for the capstone, your spec, model card and write-up.

Use the Audio Overview on your commute and a quiz before each Friday's session.
