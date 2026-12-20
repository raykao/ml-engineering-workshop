# Day 120 — **Demo day**, write-up, and your next-12-months learning plan

> **Month 6 · Week 24 · Session 120 of 120** · ~2 hours · **Final capstone, day 5 of 5**
> **Prerequisites:** Days 116–119 (a gated, signed, deployed capstone), Day 115 (cost and capacity planning)
> **You will leave with:** throughput and cost numbers for your release, a write-up generated from evidence and finished by you, a five-minute demo, a scored capstone rubric, a self-assessment of the whole course, and a concrete learning plan for the next twelve months

## Learning objectives

- **Measure** the release's throughput at more than one concurrency and turn it into a cost per request and a replica count.
- **Write** a capstone write-up in which every claim points at a file, and say plainly what the numbers don't show.
- **Demonstrate** the system end to end in five minutes, including a failure and its recovery.
- **Assess** the capstone against a rubric and the course against its milestones.
- **Plan** the next twelve months as a sequence of shipped projects, not a reading list.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Retrieval quiz across the six months |
| 0:10–0:30 | Learn | The course in one diagram; what a write-up is for; how to demo an ML (machine learning) system |
| 0:30–1:40 | Build | Throughput and cost, the write-up, the demo, publishing |
| 1:40–2:00 | Reflect | Rubric, self-assessment, retrospective, the next twelve months |

## Warm-up (10 min)

Answer from memory; the first six questions come from different months, the last from yesterday.

1. Month 1: why did the eval gate tolerate a small metric drop rather than require "no worse"?
2. Month 2: training a model in BF16 (bfloat16) instead of FP32 (32-bit float) halves the weight memory. Why doesn't it halve the total training memory?
3. Month 3: what's the difference between training–serving skew and data drift?
4. Month 4: the KV (key–value) cache grows with what, and why does it matter more for serving than for training?
5. Month 5: why does a LoRA (Low-Rank Adaptation) fine-tune need a capability regression check as well as a task eval?
6. Month 6: you have 80 GB of GPU (graphics processing unit) memory and want maximum throughput for a 7B model. Why might you still choose an 8-bit format over BF16?
7. Day 119: what was the exposure window in the bad-deploy drill, and what would shrink it?

<details>
<summary>Answers</summary>

1. Because metrics have sampling noise. A gate with no tolerance fails at random on retrains that are no worse; the tolerance should be about the size of the noise (measured with a paired bootstrap), so the gate catches real regressions and nothing else.
2. Training memory also holds gradients, optimiser state (two FP32 moments for Adam, plus an FP32 master copy of the weights in mixed precision) and activations. The weights are a minority of the total.
3. Skew is a difference between how features are computed in training and in serving (a bug in the pipeline); drift is a change in the real-world data over time. Skew shows up immediately after deploy; drift appears gradually.
4. With the number of tokens in context (prompt plus generated) times layers times KV heads times head size, per sequence. In serving, many sequences are in flight at once, so the KV cache, not the weights, decides how many requests fit in memory and therefore the throughput.
5. Fine-tuning updates the weights towards the task and can damage general abilities (catastrophic forgetting). A task eval only measures the task; perplexity on general text or a general benchmark checks that the rest still works.
6. Weights in FP8 or INT8 (8-bit float or integer) take 7 GB instead of 14 GB, leaving more memory for the KV cache, so more sequences fit in a batch. Decode is memory-bandwidth-bound, so reading half the bytes per token also speeds it up, and FP8 matmuls run faster on Hopper-class GPUs or newer. Check the quality cost with your eval.
7. 47.7 seconds from the bad rollout to a verified recovery, nearly all of it the two 80-item gates. A canary (only a small share of traffic sees the new version while it's gated), a gate that runs before traffic shifts, or a faster gate (fewer items, run in parallel) all shrink it.

</details>

## Learn (20 min)

### The course in one diagram

You've now built each box at least once:

```mermaid
flowchart LR
    spec["Eval spec<br/>(written first)"] --> data["Data + data card<br/>(contamination check)"]
    data --> train["Train / fine-tune<br/>(manifest, tracked)"]
    train --> gate1{"Offline gate<br/>quality · regression ·<br/>non-inferiority"}
    gate1 -->|pass| export["Export + quantize<br/>(GGUF / ONNX / safetensors)"]
    export --> gate2{"Packaging gate<br/>(through the runtime)"}
    gate2 -->|pass| release["Release dir<br/>card · report · manifest ·<br/>SHA256SUMS"]
    release --> sign["Sign + attest<br/>(keyless in CI)"]
    sign --> image["Model image<br/>(by digest, referrers)"]
    image --> verify{"Verify before deploy<br/>provenance · eval · signature"}
    verify --> deploy["Deploy: image volume<br/>+ server, probes"]
    deploy --> gate3{"Post-deploy gate<br/>(live endpoint)"}
    gate3 -->|fail| undo["rollout undo"]
    gate3 -->|pass| monitor["Metrics, alerts,<br/>canary eval"]
    monitor -.drift, new data.-> spec
```

Every month contributed a piece: reproducibility and gates (Month 1), training (Month 2), packaging, serving and drift (Month 3), the model's internals and the KV cache (Month 4), fine-tuning and LLM (large language model) evals (Month 5), and quantization, serving engines, infrastructure and supply chain (Month 6). The capstone's value isn't any single box; it's that the boxes are connected by files and checks, so nothing in the chain rests on "I think".

### What a write-up is for

A capstone write-up is the document a reviewer (a hiring manager, a staff engineer, you in a year) reads instead of running your code. It has five parts:

1. **Problem and success criteria**, stated as they were *before* training, with the reason for each threshold.
2. **Results** against baselines, with uncertainty, and the regression checks.
3. **Delivery**: how a model gets from a tag to production, what's verified on the way, and what happens when it's wrong, with measured times.
4. **Limitations**: what the numbers don't show. This is the section reviewers read most carefully, because it shows whether you understand your own evidence.
5. **Evidence**: a list of claims, each pointing at a file that proves it.

The reference generates parts 1–3 and 5 from the JSON (JavaScript Object Notation) reports Days 116–119 left behind ([`writeup.py`](../../../labs/week_24/writeup.py)); the generator fails if any evidence file is missing. Part 4 stays `TODO` for you, for the same reason as the model card's limitations: it's judgement.

### How to demo an ML system

A five-minute demo of a model is usually a disappointing thing: someone types an example, the model gets it right, the audience nods. It proves almost nothing, because one right answer is the least informative evidence you have. Demo the *system* instead:

| Minute | Show | Why |
| --- | --- | --- |
| 0–1 | The problem and the spec, including the baseline the model has to beat | The audience needs the bar before they see the jump |
| 1–2 | Results table with confidence intervals; one error and why it happened | Shows you know where it fails |
| 2–3 | The release: model card, signature verification failing after a one-byte edit | Trust, in thirty seconds |
| 3–4 | A bad release rolling out with green probes, the gate failing, the rollback | The moment people remember |
| 4–5 | Cost per million requests and what you'd do next | Ends on decisions, not on the model |

Record it as well as giving it live: `asciinema` for a terminal session, or a screen recording. A live demo that depends on a cluster and a model download will fail at the worst moment; a recording with the live version as a bonus won't.

## Build (70 min)

### Step 1 — Measure throughput and cost (10 min, runs ~1 minute)

```bash
uv run python labs/week_24/day_120_demo_day.py
```

[`day_120_demo_day.py`](../../../labs/week_24/day_120_demo_day.py) serves the release with `llama-server` (4 threads, 4 slots, roughly a 4-vCPU (virtual central processing unit, CPU) VM (virtual machine)), sends all 80 test items twice at concurrency 1 and 4, then prices the result:

```text
mean tokens per request: {'prompt_tokens': 68.4375, 'completion_tokens': 2.0}
concurrency 1:  11.9 classifications/s  p50   37 ms  p95  249 ms  errors 0
concurrency 4:  13.4 classifications/s  p50  270 ms  p95  657 ms  errors 0
Standard_D4as_v5 (4 vCPU, 16 GiB) at $0.172/h, planning at 9.4/s: $5.08 per million classifications
replicas for a 50 issues/s peak: 6
```

Three things to read from this:

- **Concurrency barely helps.** From 1 to 4 concurrent requests, throughput rises 13 % while p50 latency rises from 37 ms to 270 ms. On a GPU, batching is nearly free because decode is memory-bound (Day 115); on 4 CPU threads, prefill is compute-bound and the four slots just share the same cores. For this workload on CPU, run *one* slot per replica and scale out with replicas.
- **The latency spread is the prompt cache.** p50 is 37 ms because llama-server reuses the system prompt already in the slot's KV cache and only processes the issue text; the long tail is long issue bodies. A shared, stable prefix is worth keeping stable.
- **Cost is per request, not per token.** At 68 prompt tokens and 2 output tokens, "dollars per million output tokens" would be meaningless. $5.08 per million classifications on pay-as-you-go pricing (East US 2, retrieved 2026-12-20; the spot price was about $0.032/h, so about $0.94 if your queue tolerates evictions), planning at 70 % of measured capacity. For a 50 issues/s peak: ⌈50 ÷ 9.4⌉ = 6 replicas.

> **Watch out.** These are laptop numbers (a shared Ryzen 7 PRO 5850U), priced as if they were the VM's. A D4as_v5's 4 vCPUs are hyperthreads on 2 cores of an AMD EPYC 7763, and the result could be off by a factor of two in either direction. Before you put a number in a budget, run the same script on the target SKU (stock keeping unit) with the same model, which takes five minutes. Day 115's rule holds: measured throughput on the real hardware beats any spec-sheet estimate.

Compare with the alternatives you could have shipped. The keyword rules from production v0 cost nothing to run but scored 0.825. A hosted frontier model would probably score as well as the fine-tune, at a cost per call that depends on its token prices and that you'd re-check every quarter; work it out with the same 68 + 2 tokens per request. The fine-tune's case isn't that it's cheapest; it's that it's good enough, cheap, private, and under your control.

### Step 2 — Read and finish the write-up (25 min)

The script wrote `labs/week_24/output/capstone/WRITEUP.md` and ran the evidence check:

```text
## 3. Delivery

- Release `v1.0.0`: model image `sha256:93f390ba4926...`, signature and eval report attached as OCI referrers; signature verification fails after a one-byte edit (exit 1).
- Deployed by digest; first rollout 2.6 s; post-deploy gate accuracy 0.988, p95 213 ms.
- A wrong model (v1.1.0) rolled out with green probes in 3.0 s; the gate measured accuracy 0.000; `rollout undo` took 2.9 s; bad deploy to verified recovery 47.7 s.
...
## 5. Evidence checklist

- [x] Eval spec written before training
- [x] Baselines measured (constant, keyword rules, zero-shot)
- [x] Candidate passed quality + regression + non-inferiority gate
...
- [x] Bad release caught by the gate and rolled back
- [x] Throughput and cost measured

evidence: 10/10 present
```

Copy it into your `ml-lab` capstone directory as `WRITEUP.md` and write section 4, **Limitations and what I would do next**. Answer the three `TODO` prompts honestly; for the reference, good answers include:

- **The data.** The training set is template-generated, and both test sets were written by one person. A real deployment needs a few hundred real, labelled issues from the target repositories, and the first job after launch is to collect them (the labels humans correct are free training data).
- **The uncertainty.** With 80 items, the bootstrap intervals are 0.94–1.00 for the FP32 model and 0.96–1.00 for the release, so "0.975 vs 0.988" is not a difference, and the release decision on Day 118 was a tie-break.
- **The remaining errors.** Items 126 ("Support Markdown in issue templates", feature → docs) and 133 ("Totals in the CSV export differ from the dashboard", bug → docs) were both predicted `docs` (Day 117), and 133 flips with quantization noise. Both trace back to gaps in the generator's templates, and both are near-ties: a "needs human" outcome for low-margin answers would serve users better than a forced label.
- **What to monitor.** Format compliance and label mix in production (a shift in the share of `bug` predictions is the cheapest drift signal), canary accuracy, and prefill time per request.

Then add a short **architecture** paragraph with the diagram above (cut down to your system) and a **"Reproduce it"** section: the commands from a fresh clone, in order, with expected runtimes. Test it the way Month 1 did: from a fresh clone, by someone else if you can.

### Step 3 — Build and rehearse the demo (25 min)

Script the five minutes from the Learn table against your own artefacts. For the reference, the demo is three commands and two files:

```bash
# 1–2: the bar and the result
sed -n '/## 2. Results/,/## 3/p' labs/week_24/output/capstone/WRITEUP.md
# 2–3: trust in thirty seconds (edit a byte, verify, restore)
echo " " >> labs/week_24/output/capstone/release/MODEL_CARD.md
uvx --from model-signing==1.1.1 --with certifi --with pyopenssl model_signing verify key \
  labs/week_24/output/capstone/release --signature labs/week_24/output/capstone/release.sig \
  --public_key labs/week_24/output/capstone/keys/release-key.pub ; echo "exit $?"
sed -i '$ d' labs/week_24/output/capstone/release/MODEL_CARD.md
# 3–4: the bad release, the gate, the rollback (about two minutes; play the recording)
uv run python labs/week_24/day_119_deploy.py
```

Make sure the restore leaves the card byte-identical (run `sha256sum -c SHA256SUMS` in the release directory afterwards); if it doesn't, regenerate the release with `day_118_package.py` and re-sign. Record the Day 119 run once (`asciinema rec demo.cast`, or any screen recorder) and play the recording during the demo; it's two minutes of real output, which you can narrate over.

Rehearse twice, with a timer. If you go over five minutes, cut from the middle, never from the failure-and-rollback minute or the limitations.

### Step 4 — Publish (10 min)

Push your capstone to your `ml-lab` repository: code, spec, data card, model card template, workflows, `WRITEUP.md` and the recording. Do *not* commit the model, keys or `output/`. If you set up the release workflow, push a tag and link the GitHub release and the GHCR (GitHub Container Registry) package from the README. Pin the repository on your GitHub profile; it's the strongest single artifact of the course.

> **Not executed in the reference run:** requires a GitHub repository with Actions enabled. Pushing a `v*` tag runs `capstone-release.yml` (Day 118), and dispatching `capstone-deploy.yml` deploys to AKS (Azure Kubernetes Service; Day 119). The local equivalents of every step ran on Days 116–119.

### Acceptance criteria for today

- [ ] Throughput measured at two concurrencies, with a cost per request and a replica count, and a note on where the measurement was taken.
- [ ] `WRITEUP.md` with problem, results, delivery, honest limitations, architecture, "Reproduce it" and an evidence list that passes.
- [ ] A five-minute demo that includes a failure and its recovery, recorded.
- [ ] The capstone published in `ml-lab`, without models, keys or generated output.

## Reflect (20 min)

### Capstone rubric (self-assessment)

Score each row 0–2. **0** = missing. **1** = works, but by hand or on your machine only. **2** = automated, enforced by code or CI (continuous integration), and reproducible from a fresh clone. Sixteen or more is a strong final capstone; any 0 is your first task next week.

| # | Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- | --- |
| 1 | Evals first | Metrics chosen after training | Spec written first | Spec versioned before training, thresholds justified by error cost, contamination check |
| 2 | Baselines | None | One baseline | Trivial, production and zero-shot baselines with confidence intervals |
| 3 | Training | Notebook | Script with fixed seed | Training manifest; a retrain reproduces the metrics |
| 4 | Offline gate | Eyeballed | Thresholds in code | Quality, capability regression and non-inferiority (paired bootstrap), in CI on every PR (pull request) |
| 5 | Export and quantization | One file, untested | Several files, offline-tested | Each file evaluated through the runtime; release chosen by a pre-registered rule |
| 6 | Packaging | Loose model file | Model + card | Release directory with generated card, eval report, manifest, checksums |
| 7 | Supply chain | Unsigned | Signed with a key | Keyless signature, provenance and eval attestations; verified before deploy |
| 8 | Deployment | `kubectl apply` by hand | Workflow with tag | By digest, model as image, hardened pod, verified in the workflow |
| 9 | Eval gate and rollback | None | Gate run by hand | Post-deploy gate drives automatic rollback; bad-deploy drill done and timed |
| 10 | Monitoring and cost | None | Dashboards | Recording and alert rules tested with `promtool`, canary alert, measured cost per request |

The reference implementation scores 2 on rows 1–6, 9 and 10, and 1 on rows 7 and 8: the keyless signing, attestations and AKS deployment are written and lint-clean, but only their key-based and kind equivalents were executed. Your own capstone should score 2 on rows 7 and 8 once its workflows have run.

### Course self-assessment

Tick what you can do **without notes**. Each line is a milestone from the [syllabus](../../../SYLLABUS.md#milestones).

**Month 6**

- [ ] Explain FP16 (half precision), BF16, FP8 and INT4 (4-bit integer) at the bit level, and compute a scale and zero-point by hand.
- [ ] Explain GPTQ (post-training quantization for generative pre-trained transformers), AWQ (Activation-aware Weight Quantization), NF4 (4-bit NormalFloat) and k-quants, and say which runtime loads each.
- [ ] Convert, quantize, benchmark and evaluate a model with llama.cpp, and choose a release from an eval matrix.
- [ ] Explain PagedAttention, continuous batching, prefix caching and speculative decoding, and when each helps.
- [ ] Benchmark a server for TTFT (time to first token), TPOT (time per output token), throughput and goodput under an SLO (service level objective), at several concurrencies.
- [ ] Run LLM servers on Kubernetes with GPUs (device plugin, MIG (Multi-Instance GPU), time-slicing, DRA (Dynamic Resource Allocation)), model images, and the Gateway API Inference Extension.
- [ ] Sign and attest a model, and verify it before deploy.
- [ ] Estimate cost per million tokens or requests, and choose a GPU by memory capacity and bandwidth.

**The whole course**

- [ ] Month 1: train and gate classical models reproducibly with MLflow, DVC (Data Version Control) and CI.
- [ ] Month 2: write a PyTorch training loop, debug it, and run it on Databricks.
- [ ] Month 3: package, serve, monitor and gate a model on Kubernetes.
- [ ] Month 4: implement a transformer and explain every tensor shape; build RAG (retrieval-augmented generation) with evals.
- [ ] Month 5: fine-tune with LoRA and DPO (Direct Preference Optimization), and build an eval suite that gates releases.
- [ ] Month 6: ship a quantized, signed, monitored model with rollback.

### Check your understanding

1. Throughput rose 13 % from concurrency 1 to 4 on CPU. Would you expect the same on a GPU with vLLM? Why?
2. Your write-up says "0.988 accuracy". A reviewer asks if the release is better than the FP32 model. What do you answer, with which numbers?
3. Why demo a failure?
4. The $5.08 per million figure came from a laptop. Name two reasons it could be wrong for the VM, in opposite directions.

<details>
<summary>Answers</summary>

1. No. On a GPU, decode is memory-bandwidth-bound: each step reads all the weights, whether for one sequence or 32, so batching multiplies throughput almost for free until compute or KV-cache memory runs out (Days 107 and 115). Here, prefill dominates and is compute-bound on four CPU threads, so concurrent requests just share the same cores.
2. No evidence of a difference: they agree on 79 of 80 items, the one disagreement is a near-tie, and the 95 % intervals (0.94–1.00 and 0.96–1.00) overlap almost entirely. The release is *equivalent within the test set's resolution*, and it's 2.6 times smaller than F16.
3. Because "it works" on one example is the least informative evidence you have, and because what makes a system trustworthy is what happens when it's wrong. Showing the gate catching a bad release, and the time to recover, demonstrates the property your users rely on.
4. Lower on the VM: its 4 vCPUs are 4 hyperthreads on 2 physical cores, while the laptop ran 4 threads on separate cores. Higher on the VM: the server part has a much larger L3 cache and more memory bandwidth, and, unlike a shared laptop, nothing else competes for it. Both CPUs are AMD Zen 3, so the instruction set (AVX2, Advanced Vector Extensions 2; no AVX-512) is the same.

</details>

### Course retrospective (journal)

In `ml-lab/journal/day-120.md`, write for 15 minutes without editing:

- **The three ideas** from the six months you'd teach your platform team first, and why.
- **Where your infrastructure experience helped most**, and the place it misled you longest.
- **Your weakest rubric row and your weakest self-assessment line**, and what you'll do about each.
- **Re-rate your confidence (1–5)** in each month's theme, and compare with the ratings in your earlier monthly retrospectives.
- **What you'd tell yourself on Day 1.**

### Study with NotebookLM

Add your `WRITEUP.md`, your model card and your Day 120 journal to the **Final capstone** notebook. Prompts:

- "Act as a staff ML engineer reviewing this write-up for a promotion packet. What are the three strongest pieces of evidence and the three weakest claims?"
- "Generate a 20-question exam across all six months, weighted towards my weakest self-assessment lines."
- "From my journals, list the concepts I was confused about more than once, and tell me whether my capstone shows I've resolved them."

### What's next: your next-12-months learning plan

The course ends here; the practice doesn't. A good plan is a sequence of **shipped projects**, each with an evals-first spec and a write-up, one per quarter, plus a small amount of steady reading. Pick one theme per quarter from the menu below (or write your own) and put dates on it in `ml-lab/PLAN.md`.

| Quarter | Theme options | A project that proves it |
| --- | --- | --- |
| 1 (months 1–3) | **Real GPUs.** Run your capstone on an AKS GPU node pool with vLLM; repeat Day 110's benchmark; try FP8 and multi-LoRA | A benchmark write-up: llama.cpp on CPU vs vLLM on one GPU, cost per million requests for each |
| 2 (months 4–6) | **Systems depth.** GPU programming (Triton kernels or CUDA basics, NVIDIA's GPU programming platform), profiling with PyTorch Profiler and Nsight Systems | A fused kernel or an optimisation with a measured speed-up and a correctness test |
| | **or Evaluation science.** LLM-as-judge calibration, human labelling, eval sets from production traffic | An eval suite for a real internal use case, with inter-annotator agreement |
| 3 (months 7–9) | **Distributed training.** FSDP (Fully Sharded Data Parallel), tensor and pipeline parallelism, on a multi-GPU node | Fine-tune a 7–8B model with FSDP and QLoRA (LoRA on a 4-bit quantized base model), with the same gates as your capstone |
| | **or Agents and RAG in production.** Tool use, guardrails, tracing (OpenTelemetry GenAI conventions), evals for multi-step tasks | An internal assistant with traces, evals and a cost dashboard |
| 4 (months 10–12) | **Give back.** Contribute to an open-source project you used (llama.cpp, vLLM, KServe, the Gateway API Inference Extension, model-signing), or write and talk about your capstone | Merged pull requests, or a public talk or blog series |

Alongside the projects, keep a light reading habit (one paper or long-form post a week, summarised in your journal) and pick from:

- Chip Huyen, *AI Engineering* (O'Reilly, 2025), and *Designing Machine Learning Systems* (O'Reilly, 2022), for the product and systems view.
- Stanford [CS336: Language Modeling from Scratch](https://stanford-cs336.github.io/), for building every part of an LLM stack yourself.
- Google DeepMind, [How to Scale Your Model](https://jax-ml.github.io/scaling-book/), and Hugging Face, [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook), for parallelism and the roofline thinking from Day 115.
- The vLLM and llama.cpp release notes, every month: serving moves faster than any book.

Two rules make the plan survive contact with a job: **tie each quarter to something your team needs** (a GPU node pool to stand up, an eval to build, a model to ship), so the learning is also work; and **keep the daily rhythm** from Day 1, a little every day, with a journal, because that's what got you here.

> **In production.** Your next ML project at work won't look like the capstone: the data will be messier, the evaluation contested, and the model probably not yours to train. The habits transfer anyway. Write the eval spec first, measure the baselines, gate every change, version everything, verify before you deploy, and check the live system against the task, not just its health.

## Stretch goals (optional)

- Run `day_120_demo_day.py` on an actual Standard_D4as_v5 (or your target SKU) and replace the laptop numbers in the write-up; report the ratio.
- Add a "needs human" outcome: abstain when the top two label probabilities are within a margin, and measure the accuracy–coverage trade-off on the test set.
- Give your demo to your team, and write down every question they asked. Each one is a gap in your write-up.
- Turn the capstone into a template repository others at work can start from.

## Further reading

- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml): reread it now; most rules will look like things you've done.
- D. Sculley et al., [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) (NeurIPS 2015).
- E. Breck et al., [The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) (2017): score your capstone against it.
- Hamel Husain, [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/).

## New terms

demo day, write-up, evidence checklist, cost per request, learning plan
