# Day 107 — vLLM: PagedAttention, continuous batching, multi-LoRA serving

> **Month 6 · Week 22 · Session 107 of 120** · ~2 hours
> **Prerequisites:** Day 106 (llama-server slots and the OpenAI-compatible API), Day 104 (why decode is memory-bandwidth-bound), Month 4 (the key–value (KV) cache), Month 5 (LoRA adapters)
> **You will leave with:** a working mental model of how vLLM fits many more requests into the same GPU memory, a simulation you wrote and tested that shows it, and a `vllm serve` command for your base model plus your Month 5 adapter

## Learning objectives

- **Compute** the KV-cache size per token for any model from its config, and how many tokens fit in a given memory budget.
- **Explain** continuous (iteration-level) batching and why it replaced static batching for LLM serving.
- **Explain** PagedAttention: blocks, block tables, copy-on-write, prefix caching and preemption, using the operating-system paging analogy and where it breaks.
- **Simulate** contiguous vs paged KV allocation under the same memory budget and interpret batch size, utilization and preemptions.
- **Configure** vLLM's key flags, including multi-LoRA serving, for a given model and GPU.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from the previous session |
| 0:10–0:50 | Learn | Concept reading (this document) |
| 0:50–1:45 | Build | KV arithmetic, the paging simulation, copy-on-write, vLLM on CPU |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. On Day 106, `llama-server -c 4096 -np 4` gave each slot how much context, and what happened to a request that needed more?
2. What does the KV cache store, and why does it make decode cheaper than re-running the whole prompt for every token?
3. Why is batch-size-1 decode memory-bandwidth-bound, and what does batching do to that?
4. A LoRA adapter for a 135M model at rank 8 on `q_proj` and `v_proj` is a few hundred kilobytes. What does that suggest about serving many fine-tunes of one base model?

<details>
<summary>Answers</summary>

1. 1,024 tokens each (4,096 ÷ 4), reserved per slot up front. A request whose prompt plus output exceeded its slot's 1,024 tokens was truncated or rejected, even if the other three slots were idle.
2. For every past token and every layer, the attention key and value vectors. Without it, generating token $t$ means recomputing keys and values for all $t-1$ previous tokens; with it, each step computes them for one new token and reads the rest from memory.
3. Each decode step reads every weight once to produce one token, so the processor spends its time waiting on memory. Batching $B$ requests reuses each weight byte $B$ times per read, so throughput rises almost linearly with $B$ until compute (or KV-cache memory) runs out.
4. The base model's weights can be loaded once and shared, with adapters swapped per request. Serving 50 fine-tunes needs one copy of the base plus 50 tiny adapters, not 50 deployments.

</details>

## Learn (40 min)

### 1. Where serving memory goes

A GPU serving an LLM holds three things in memory:

- **Weights.** Fixed: parameters × bytes per parameter. Llama 3.1 8B in BF16 is about 16 GB.
- **KV cache.** Grows with every token of every running request, and shrinks when requests finish.
- **Activations and workspace.** Temporary buffers for the current step; small and roughly fixed for a given batch size.

The KV cache for one token is a key and a value vector per KV head, per layer:

$$\text{KV bytes per token} = 2 \times n_\text{layers} \times n_\text{kv heads} \times d_\text{head} \times \text{bytes per value}$$

Read it as: "two vectors (K and V), for every layer, for every KV head, each `head_dim` numbers long." Models with **grouped-query attention (GQA)** have fewer KV heads than query heads, which shrinks this directly: Llama 3.1 8B has 32 query heads but only 8 KV heads.

The lab computes this from each model's `config.json`:

| model | layers | KV heads | head_dim | KiB/token (BF16) | tokens in 1 GiB | in 40 GiB |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | 30 | 3 | 64 | 22.5 | 46,603 | 1,864,135 |
| SmolLM2-360M-Instruct | 32 | 5 | 64 | 40.0 | 26,214 | 1,048,576 |
| Llama-3.1-8B | 32 | 8 | 128 | 128.0 | 8,192 | 327,680 |
| Llama-3.1-70B | 80 | 8 | 128 | 320.0 | 3,276 | 131,072 |

An 8B model on an 80 GB GPU has roughly 55–60 GB left for KV cache after weights and workspace: about 450,000 tokens. That sounds like a lot until you divide it among requests. At 4,000 tokens each, it's about 110 concurrent requests. At 32,000 tokens each, it's 14. **For LLM serving, KV-cache memory is the capacity limit**, and how you manage it decides how many requests you can batch, which (because of Day 104's bandwidth argument) decides your throughput.

### 2. Batching before 2022, and continuous batching

**Static batching** collects $B$ requests, runs them together until *all* have finished, then takes the next batch. Requests finish at different times (one wants 10 tokens, another 500), so most of the batch sits idle while the longest request finishes, and new arrivals wait for the whole batch.

**Continuous batching** (also called iteration-level scheduling; Yu et al., *Orca*, OSDI 2022) makes the scheduling decision at every decode step instead. Finished requests leave the batch immediately; waiting requests join at the next step if there's room. The batch is a stream, not a convoy.

> **Analogy.** Static batching is a build agent that runs a fixed matrix of jobs and doesn't pick up new work until the slowest job finishes. Continuous batching is an autoscaled runner pool where each runner picks up the next job the moment it's free.

Continuous batching only helps if there's *memory* for the new request's KV cache. That's where 2022-era servers fell down.

### 3. The fragmentation problem

The final length of a request is unknown when it arrives: the model decides when to stop. Pre-2023 servers allocated each request a **contiguous** KV region big enough for the worst case: the maximum context length. That wastes memory three ways:

- **Reservation waste**: space reserved for tokens that haven't been generated yet (and may never be).
- **Internal fragmentation**: the request stops at 300 tokens of a 2,048-token reservation, and the rest was never used.
- **External fragmentation**: free memory exists, but not as one contiguous region large enough for the next request.

Kwon et al. found that existing systems used only 20.4–38.2% of their KV-cache memory to store actual token states. Their fix, **PagedAttention** (SOSP 2023), takes the idea straight from operating systems.

### 4. PagedAttention

Split the KV cache into fixed-size **blocks** of, say, 16 tokens. A request's cache is a list of blocks that need not be adjacent in memory, and a per-request **block table** maps logical block $i$ (tokens $16i$ to $16i+15$) to a physical block id. The attention kernel reads keys and values through the block table.

| Operating system | vLLM |
| --- | --- |
| Virtual page | Logical KV block |
| Physical frame | Physical KV block in GPU memory |
| Page table | Block table (per sequence) |
| Demand paging | Allocate a block only when the previous one is full |
| Copy-on-write after `fork()` | Shared prompt blocks for parallel samples |
| Swapping / OOM killer | Preemption (recompute or swap) |

What it buys:

- **Near-zero waste.** A request holds only the blocks it has filled, plus at most one partly filled block. Waste per request is under one block.
- **Sharing.** Several sequences can point at the same physical block. When you ask for $n$ samples of one prompt, all $n$ share the prompt's blocks; a block is copied only when one sequence writes into a shared, partly filled block (**copy-on-write**, tracked with reference counts).
- **Prefix caching.** Blocks are identified by a hash of their tokens and all preceding tokens. A new request whose prompt starts with the same system prompt, few-shot examples or chat history reuses the cached blocks and skips that part of the prefill. vLLM's docs describe the hash as covering the parent block's hash, the block's tokens and extras such as the LoRA id and a cache salt, with `sha256` as the default algorithm.
- **Preemption.** If a decode step needs a block and none is free, the scheduler evicts a running request (the newest, by default), frees its blocks and re-queues it. In vLLM's current engine (V1) the default is **recompute**: the request's KV cache is rebuilt by prefill when it's rescheduled.

Where the analogy breaks: an OS page fault is transparent to the program; a KV "page fault" is visible to the scheduler and costs a whole prefill if the request is preempted. And blocks are tiny (16 tokens × 22.5 KiB ≈ 360 KiB for SmolLM2) compared with the cost of an extra indirection on a GPU, so the attention kernel has to be written specifically for paged access.

The paper reports **2–4× higher throughput** than FasterTransformer and Orca at the same latency, with larger gains for longer sequences, larger models and parallel sampling. The idea has spread to every serious engine: llama-server's `--kv-unified` (Day 106) gives all slots one shared KV pool and pauses and recomputes a request when the pool runs out, instead of carving the context into fixed per-slot regions.

### 5. The scheduler: chunked prefill and the token budget

Every engine step processes a mix of **prefill** tokens (new prompts, compute-bound) and **decode** tokens (one per running request, bandwidth-bound). A single 30,000-token prompt prefilled in one step would stall every other request's next token for hundreds of milliseconds.

vLLM's V1 engine enables **chunked prefill** by default: each step has a budget of `max_num_batched_tokens`. The scheduler first adds one decode token for every running request, then fills the rest of the budget with prefill, splitting long prompts into chunks across several steps. A smaller budget protects inter-token latency; a larger one improves throughput and time to first token. vLLM's optimization guide recommends more than 8,192 for throughput, especially with small models on large GPUs.

### 6. Multi-LoRA serving

A LoRA adapter (Month 5) adds a low-rank update $BA$ to some weight matrices. You can merge it into the base weights (one model per fine-tune) or apply it at request time. Applying it at request time lets one deployment serve many adapters: requests for different adapters share the base model's weights *and the same batch*. Specialised kernels compute each request's $x\,B_iA_i$ for its own adapter $i$ in a batched operation (Punica's SGMV kernel; S-LoRA's work on serving thousands of adapters).

In vLLM:

```bash
vllm serve HuggingFaceTB/SmolLM2-135M-Instruct \
  --enable-lora --max-loras 4 --max-lora-rank 16 --max-cpu-loras 16 \
  --lora-modules triage=/models/adapters/triage-v3 support=/models/adapters/support-v1
```

- `--max-loras`: adapters that can be active **in one batch** (default 1). This reserves GPU memory for adapter slots.
- `--max-lora-rank`: the largest rank allowed (default 16; allowed values 1, 8, 16, 32, 64, 128, 256, 320, 512). It sizes the slots, so don't set it higher than you need.
- `--max-cpu-loras`: adapters cached in host memory, an LRU cache in front of the GPU slots.
- Each adapter appears in `/v1/models` under its name, and clients select it with `"model": "triage"`.

Adapters can also be loaded at runtime: with `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`, `POST /v1/load_lora_adapter` and `/v1/unload_lora_adapter` add and remove them, and **LoRA resolver** plugins load an unknown adapter name on first request from a local directory, the Hugging Face Hub or a custom source such as object storage. Treat runtime loading as a privileged operation: anyone who can call it can make your server load arbitrary files.

Multi-LoRA serving is the reason to keep your Month 5 adapter *unmerged* when you have several fine-tunes of one base. When you have one fine-tune and care about latency, merging it removes the per-request adapter overhead.

### 7. The flags that matter

Verified against `vllm serve --help=all` for vLLM v0.35.0 (December 2026):

| Flag | What it controls |
| --- | --- |
| `--max-model-len` | Maximum context (prompt + output) per request. Lower it to fit more requests if you don't need the model's full context. |
| `--gpu-memory-utilization` | Fraction of GPU memory vLLM may use (weights + activations + KV cache). If unset: 1.0 with the extensible KV cache (default on CUDA and ROCm) and 0.92 otherwise. Set it explicitly when anything else shares the GPU. |
| `--kv-cache-memory-bytes` | Size the KV cache directly instead (overrides the above). |
| `--max-num-seqs` | Upper bound on concurrent sequences in a step. |
| `--max-num-batched-tokens` | The per-step token budget for chunked prefill. |
| `--block-size` | Tokens per KV block (platform default if unset). |
| `--enable-prefix-caching` / `--disable-prefix-caching` | Hash-based block reuse across requests. |
| `--kv-cache-dtype` | Store KV in FP8 (or other formats) to roughly halve KV memory, with a small quality cost. |
| `--quantization`, `-q` | Load quantized weights (AWQ, GPTQ, FP8 and others). |
| `--tensor-parallel-size`, `-tp` / `--pipeline-parallel-size`, `-pp` / `--data-parallel-size`, `-dp` | Split one model across GPUs, or run replicas inside one server. |
| `--enable-lora`, `--max-loras`, `--max-lora-rank`, `--max-cpu-loras`, `--lora-modules` | Multi-LoRA serving. |
| `--speculative-config`, `-sc` | Speculative decoding (Day 108). |
| `--served-model-name` | The name clients use in `"model"`. |
| `--enforce-eager` | Skip CUDA graph capture and `torch.compile`: faster start-up, slower steady state. Useful for debugging and tiny demos. |
| `--api-key` | Require a bearer token. Put real authentication in front anyway (Day 114). |

And the Prometheus metrics you'll autoscale and alert on in Week 23, on `/metrics`: `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`, plus latency histograms for time to first token and inter-token latency.

## Build (55 min)

The reference solution is [`labs/week_22/day_107_paged_attention.py`](../../../labs/week_22/day_107_paged_attention.py). The simulator is [`labs/week_22/paged_kv.py`](../../../labs/week_22/paged_kv.py), tested in [`labs/week_22/test_paged_kv.py`](../../../labs/week_22/test_paged_kv.py). Steps 1–3 run in seconds on any laptop and need no GPU.

```bash
uv run python labs/week_22/day_107_paged_attention.py
# optional: also start vLLM's CPU image with two LoRA adapters (Docker, 5-30 min)
VLLM=1 uv run python labs/week_22/day_107_paged_attention.py
```

### Step 1 — KV arithmetic (5 min)

Write `kv_bytes_per_token(n_layers, n_kv_heads, head_dim, bytes_per_value)` and check it against the table in Learn section 1. The script reads SmolLM2's shapes from the Hugging Face config, so the same code works for your Month 5 model. Note that `head_dim` isn't always in the config: when it's missing, it's `hidden_size // num_attention_heads`.

Then do one by hand: how many 4,096-token requests fit in 40 GiB for Llama 3.1 70B? (327,680 / 4,096 ≈ 80 for the 8B; 131,072 / 4,096 = 32 for the 70B.)

### Step 2 — Build the paged KV cache (15 min)

Read `paged_kv.py` top to bottom. It's bookkeeping only (no tensors), in about 230 lines:

- `BlockAllocator` hands out physical block ids from a free list and keeps a reference count per block.
- `PagedKVCache` keeps a block table per sequence. `add_sequence` allocates $\lceil n / \text{block size}\rceil$ blocks; `append_token` allocates a new block only when the last one is full; `fork` makes a child share all of its parent's blocks (incrementing reference counts); and `append_token` on a shared, partly filled last block first copies it (copy-on-write).
- `simulate` runs a continuous-batching scheduler step by step, with either policy:
  - **contiguous**: each request reserves `max_model_len` = 2,048 slots up front;
  - **paged**: each request holds only the blocks it has filled, and when a step runs out of blocks the newest request is preempted (blocks freed, re-queued at the front, recomputed later).

Then run the tests:

```bash
uv run pytest -q labs/week_22/test_paged_kv.py
```

They check lazy allocation and freeing, out-of-blocks errors, copy-on-write counts, fragmentation accounting, that paging runs bigger batches and finishes sooner, that preemption still completes every request, and the SmolLM2 KV size.

### Step 3 — Contiguous vs paged, same memory (15 min)

The workload is 300 requests with prompts of 20–400 tokens and outputs of 10–300 tokens (mean final length 363). Two budgets: 16,384 tokens, and 46,592 tokens, which is exactly what vLLM's CPU backend allocated for SmolLM2-135M with a 1 GiB KV cache (Step 5).

| KV budget (tokens) | policy | decode steps | mean batch | peak batch | KV used | preemptions |
|---:|---|---:|---:|---:|---:|---:|
| 16,384 | contiguous | 5,655 | 7.8 | 8 | 15.4% | 0 |
| 16,384 | paged/8 | 1,009 | 43.9 | 72 | 98.9% | 172 |
| 16,384 | paged/16 | 1,031 | 42.9 | 72 | 97.7% | 174 |
| 16,384 | paged/32 | 1,065 | 41.6 | 69 | 95.4% | 182 |
| 46,592 | contiguous | 2,169 | 20.4 | 22 | 15.5% | 0 |
| 46,592 | paged/8 | 467 | 94.8 | 211 | 99.0% | 120 |
| 46,592 | paged/16 | 471 | 94.0 | 208 | 97.8% | 131 |
| 46,592 | paged/32 | 481 | 92.0 | 201 | 95.6% | 158 |

Read it carefully:

- **Contiguous reservation uses about 15% of the memory it holds.** 16,384 ÷ 2,048 = 8 requests at a time, each using on average a few hundred of its 2,048 tokens. This is the waste Kwon et al. measured.
- **Paging runs 4.6–5.6× bigger batches in the same memory and finishes in 4.6–5.6× fewer decode steps.** Because each step costs roughly the same at these batch sizes (bandwidth-bound), fewer steps means proportionally higher throughput. That's the mechanism behind the paper's 2–4× (real systems also pay for prefill, scheduling and the kernels themselves).
- **Smaller blocks waste less** (98.9% vs 95.4% used at 16,384 tokens) but need bigger block tables and more indirection in the kernel. 16 is the common default; the differences here are small.
- **Preemptions are the price.** Paging admits requests optimistically, betting they won't all grow at once. When they do, the newest gets evicted and recomputed. A production server tunes this with `--max-num-seqs` and memory headroom, and you watch the preemption counter in its metrics.

> **Experiment.** Change `max_model_len` to 4,096 for the contiguous policy. The paged results don't change at all, because paging doesn't care about the worst case, but the contiguous batch halves. This is why "just raise the context limit" was so expensive on older servers.

### Step 4 — Copy-on-write for parallel sampling (5 min)

Section 3 of the script adds one 100-token prompt, forks it three times (four samples, like `n=4` in the OpenAI API) and generates 20 tokens for each:

```text
after fork: 7 physical blocks for 4 x 100-token sequences (no copies)
after 20 tokens each: 14 blocks, 3 copy-on-write block copies
without sharing: 32 blocks
```

The prompt fills 6 full blocks plus a seventh holding 4 tokens, and all four sequences share those 7 blocks (reference count 4). The first sample to write token 101 finds its last block shared, so it gets a private copy and the shared block's count drops to 3. The second and third writers do the same. The fourth finds a count of 1, so it owns the block and writes in place. That's 3 copies. After 20 tokens each, 14 blocks hold what would take 32 without sharing.

### Step 5 — The real thing: vLLM on a CPU (optional, 10 min + waiting)

vLLM is built for GPUs, but it publishes a CPU image. `VLLM=1` runs `vllm/vllm-openai-cpu:v0.35.0-x86_64` with SmolLM2-135M-Instruct and two rank-8 LoRA adapters made on the spot with PEFT: `identity` (its $B$ matrices are zero, so it must reproduce the base model exactly) and `noisy` (random $B$ with standard deviation 0.2, so its output should differ):

```bash
docker run -d --name mlw-m06-vllm -p 127.0.0.1:<port>:8000 --shm-size 2g \
  -e HF_HUB_OFFLINE=1 -e VLLM_CPU_KVCACHE_SPACE=1 \
  -v ~/.cache/huggingface:/root/.cache/huggingface -v $PWD/labs/week_22/output/lora:/lora:ro \
  vllm/vllm-openai-cpu:v0.35.0-x86_64 \
  HuggingFaceTB/SmolLM2-135M-Instruct --served-model-name smollm2 \
  --max-model-len 2048 --enable-lora --max-loras 2 --max-lora-rank 8 \
  --lora-modules identity=/lora/identity noisy=/lora/noisy --enforce-eager
```

`VLLM_CPU_KVCACHE_SPACE` is the CPU backend's KV budget in GiB (the CPU equivalent of `--gpu-memory-utilization`).

The engine's start-up log in the reference run:

```text
CPU KV cache size: 46,592 tokens
Maximum concurrency for 2,048 tokens per request: 22.75x
```

Check it against your arithmetic: 1 GiB ÷ 23,040 bytes per token = 46,603 tokens, rounded down to whole 16-token blocks = 2,912 blocks = 46,592 tokens. "Maximum concurrency 22.75×" is 46,592 ÷ 2,048: how many *worst-case* requests fit. With paging, the real concurrency is much higher, as Step 3 showed (mean batch 94 at this budget).


The rest of the reference run (`labs/week_22/output/day107_vllm.json`), 80 s from `docker run` to a ready server on the shared 16-core host:

```text
models:   ['smollm2', 'identity', 'noisy']
smollm2:  The primary colors are:\n\n1. Red: A warm, reddish-brown color that is often associated with fire,
identity: The primary colors are:\n\n1. Red: A warm, reddish-brown color that is often associated with fire,
noisy:    Three primary colors are:\n\n1. Red\n2. Blue\n3. Yellow\n\nThe colors are the primary
vllm:num_requests_running{engine="0",model_name="smollm2"} 0.0
vllm:num_requests_waiting{engine="0",model_name="smollm2"} 0.0
vllm:kv_cache_usage_perc{engine="0",model_name="smollm2"} 0.0
vllm:prefix_cache_hits_total{engine="0",model_name="smollm2"} 0.0
```

`/v1/models` lists each adapter as its own model, and the `model` field of each request picks one, so one engine serves three "models" from one copy of the base weights. `identity` matches the base token for token, which shows vLLM applies the adapter path without changing the output when $B = 0$. `noisy` diverges at the first token.

Two lessons came out of getting there:

- **A first attempt used `noisy` with $B \sim \mathcal{N}(0, 0.02)$, and all three outputs were identical.** In Hugging Face FP32 that weak adapter did change the text, but only from "deep red" to "reddish-brown". vLLM ran the model in BF16 (`--dtype auto` keeps a BF16 checkpoint like SmolLM2's in BF16), and its *base* output already said "reddish-brown". So the test couldn't tell "adapter applied" from "adapter ignored". The lab now uses std 0.2. A test whose expected difference is smaller than the numeric noise between engines proves nothing. You'll meet the same trap with eval gates in Week 24.
- **The first run stalled.** It sat on `No available shared memory broadcast block found in 60 seconds` while the host was busy with other benchmarks; the same command on a quieter host came up in 80–95 s. On a shared CPU machine, run vLLM when nothing else is busy, or give up and read along.

The gauges are all zero because they're scraped after the requests finish. Under load, `num_requests_running` is the batch size, `num_requests_waiting` is the queue, and `kv_cache_usage_perc` is the fraction of KV blocks in use. Those are the signals Day 113's autoscaler and the Gateway API Inference Extension's endpoint picker use.

### Step 6 — Your Month 5 adapter on a GPU (read, 5 min)

On a GPU node you'd serve the base model plus your unmerged adapter like this. It isn't executed here (no GPU), but every flag is from the v0.35.0 help text:

```bash
docker run --gpus all -p 8000:8000 --ipc=host \
  -v ~/ml-lab/models:/models:ro \
  vllm/vllm-openai:v0.35.0 \
  HuggingFaceTB/SmolLM2-135M-Instruct --served-model-name smollm2 \
  --max-model-len 4096 --gpu-memory-utilization 0.85 \
  --enable-lora --max-loras 4 --max-lora-rank 16 \
  --lora-modules triage=/models/adapters/triage
```

Then `client.chat.completions.create(model="triage", ...)` uses your adapter, and `model="smollm2"` uses the base. Week 23 puts this behind KServe and the Gateway API Inference Extension, which can route by adapter name.

## Reflect (15 min)

### Check your understanding

1. Compute the KV bytes per token for a model with 40 layers, 8 KV heads, head_dim 128, in FP8. How many 8,192-token requests fit in 30 GiB?
2. Why does continuous batching need something like paging to deliver its full benefit?
3. In the simulation, contiguous reservation used 15% of its KV memory. Name the three kinds of waste, and say which one paging can't eliminate completely.
4. A team serves a chatbot with a 1,500-token system prompt on every request. Which vLLM feature helps, and what does it save?
5. Your vLLM dashboard shows `vllm:num_requests_waiting` steadily above zero and `vllm:kv_cache_usage_perc` near 100%, with frequent preemptions. List three changes, with their trade-offs.
6. You have eight LoRA fine-tunes of the same 8B base. Compare serving them as eight merged deployments vs one multi-LoRA deployment, on GPU memory, latency and operational risk.
7. Why does `--max-lora-rank 512` "just to be safe" cost you something even if all your adapters are rank 8?

<details>
<summary>Answers</summary>

1. $2 \times 40 \times 8 \times 128 \times 1 = 81{,}920$ bytes = 80 KiB per token. 30 GiB ÷ 80 KiB = 393,216 tokens, so 48 requests at 8,192 tokens, if all of them use their full length. With paging, more will usually fit.
2. Continuous batching admits a new request as soon as there's room. With contiguous worst-case reservations, "room" means a whole `max_model_len` region, which is rarely free, so the batch stays small. Paging makes room proportional to tokens actually used, so admission happens far more often.
3. Reservation waste (space for tokens not yet generated), internal fragmentation (space never used because the request ended early) and external fragmentation (free space that isn't contiguous). Paging eliminates external fragmentation and reservation waste; internal fragmentation remains, but only within each request's last, partly filled block.
4. Prefix caching. The system prompt's KV blocks are computed once and reused by hash; each new request skips prefill for those 1,500 tokens. That cuts time to first token and prefill compute, and the shared blocks are stored once.
5. Any three: add replicas (cost); lower `--max-model-len` if requests don't need it (rejects long requests); use `--kv-cache-dtype fp8` (small quality risk; evaluate it); quantize the weights to free memory for KV (quality risk); lower `--max-num-seqs` (fewer preemptions but more queueing); use a bigger GPU or tensor parallelism (cost and complexity).
6. Merged: 8 copies of 16 GB of weights, 8 deployments to scale, patch and monitor, and no per-request adapter overhead. Multi-LoRA: one copy of the base, tiny adapters, requests for different adapters batched together, so better utilization and one thing to operate. But there's some per-request LoRA compute overhead, a shared failure domain, and noisy-neighbour effects between tenants.
7. `--max-lora-rank` sizes the GPU slots reserved for adapters (and related kernel workspace). Larger slots take memory that would otherwise go to the KV cache, and can slow the LoRA kernels, for no benefit.

</details>

### Journal prompt

Your Kubernetes instincts say "capacity = CPU and memory requests". Write a paragraph on what capacity means for an LLM server instead: which resource runs out first, what the scheduler does when it does, and which metric you'd put on a dashboard to see it coming. How would that change your Horizontal Pod Autoscaler (HPA) configuration?

### Study with NotebookLM

Add to your **Week 22** notebook: this session file; Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180); vLLM's [Optimization and Tuning](https://docs.vllm.ai/en/latest/configuration/optimization.html) and [LoRA Adapters](https://docs.vllm.ai/en/latest/features/lora.html) pages.

Prompts:

- "Explain PagedAttention to me as an operating-systems engineer, then tell me exactly where the analogy breaks."
- "Quiz me on KV-cache arithmetic: give me model configs and memory budgets and ask how many requests fit."
- "What does the vLLM paper say about the memory efficiency of earlier systems, and what workloads gain the most from paging?"

## Stretch goals (optional)

1. **Prefix caching in the simulator.** Give every request the same 200-token system prompt, and make `add_sequence` reuse blocks whose (prefix) hash already exists. How much bigger does the mean batch get?
2. **Swap instead of recompute.** Add a `preempt="swap"` mode that moves a victim's blocks to a CPU pool with a transfer cost per block. When is it cheaper than recompute?
3. **Fairness.** Preempting the newest request is simple but can starve long requests. Measure the worst-case number of preemptions per request, and try a policy that protects requests that have already been preempted.
4. **Multi-LoRA on CPU.** With the `VLLM=1` container running, send concurrent requests to `smollm2`, `identity` and `noisy`. Check that `identity` matches the base exactly at temperature 0.

## Further reading

- Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (SOSP 2023).
- Yu et al., [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu) (OSDI 2022): iteration-level scheduling.
- Chen et al., [Punica: Multi-Tenant LoRA Serving](https://arxiv.org/abs/2310.18547) (2023), and Sheng et al., [S-LoRA: Serving Thousands of Concurrent LoRA Adapters](https://arxiv.org/abs/2311.03285) (2023).
- vLLM docs: [Optimization and Tuning](https://docs.vllm.ai/en/latest/configuration/optimization.html), [Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html), [LoRA Adapters](https://docs.vllm.ai/en/latest/features/lora.html), [Engine Arguments](https://docs.vllm.ai/en/latest/configuration/engine_args.html).

## New terms

weights / KV cache / activations (serving memory), grouped-query attention (GQA), static batching, continuous batching (iteration-level scheduling), reservation waste, internal fragmentation, external fragmentation, PagedAttention, KV block, block table, copy-on-write (KV cache), prefix caching, preemption (recompute, swap), chunked prefill, token budget (`max_num_batched_tokens`), multi-LoRA serving, LoRA resolver, `VLLM_CPU_KVCACHE_SPACE`
