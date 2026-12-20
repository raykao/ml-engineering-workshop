# Day 108 — The wider field: TensorRT-LLM, SGLang, ONNX Runtime GenAI; speculative decoding

> **Month 6 · Week 22 · Session 108 of 120** · ~2 hours
> **Prerequisites:** Day 107 (vLLM, PagedAttention, continuous batching), Day 104 (why decode is memory-bandwidth-bound), Day 106 (llama-server), Month 4 (sampling: greedy, temperature, top-p)
> **You will leave with:** a map of the serving engines and when to pick each, a greedy speculative decoder you wrote and proved exact, llama-server's draft-model speculation measured on your machine, and your model exported to ONNX INT4 and running in ONNX Runtime GenAI

## Learning objectives

- **Compare** vLLM, SGLang, TensorRT-LLM, ONNX Runtime GenAI and llama.cpp by hardware, strengths and operational cost, and choose one for a given deployment.
- **Explain** SGLang's RadixAttention and the workloads where prefix reuse matters.
- **Implement** greedy speculative decoding with a draft and a target model, and **prove** with tests that its output equals the target's.
- **Predict** when speculation speeds generation up and when it slows it down, using acceptance rate and the draft-to-target cost ratio.
- **Export** a Hugging Face model to ONNX INT4 with the ONNX Runtime GenAI model builder and generate with it.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from the previous session |
| 0:10–0:50 | Learn | Concept reading (this document) |
| 0:50–1:45 | Build | Speculative decoding from scratch; llama-server drafts; ONNX Runtime GenAI |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. On a GPU at batch size 1, why does processing 5 tokens in one forward pass take almost the same time as processing 1?
2. What does vLLM's prefix caching store, and how does it find a match?
3. What's the difference between greedy decoding and sampling with temperature 0.8?
4. Your Month 5 triage model answers with one label. Would a faster decode loop help its latency much? Why or why not?

<details>
<summary>Answers</summary>

1. At batch size 1, decode is memory-bandwidth-bound: the time goes into reading every weight from memory once. Five tokens reuse the same weights, so the extra arithmetic fits into compute that was idle anyway. This is the observation speculative decoding exploits.
2. The KV-cache blocks of previous requests, indexed by a hash of each full block's tokens chained with the hash of the blocks before it. A new request with the same prefix reuses those blocks and skips their prefill.
3. Greedy decoding always takes the most likely token (deterministic). Sampling draws from the softmax distribution after scaling the logits by 1/temperature, so the output varies.
4. Not much. With a one-token answer, latency is almost all prefill (TTFT). Prompt length, prefix caching and prefill speed matter much more than decode speed.

</details>

## Learn (40 min)

### 1. The engine landscape, December 2026

You've now met two engines in depth (llama.cpp and vLLM). Here's the rest of the map. Versions are as of December 2026; check the release pages before you rely on any of them.

| Engine | Maintainer | Runs on | Strengths | Costs |
| --- | --- | --- | --- | --- |
| **vLLM** (v0.35) | vLLM project (PyTorch Foundation) | NVIDIA, AMD, Intel, TPU, CPU and others | The default open-source GPU server: widest model coverage, PagedAttention, multi-LoRA, speculative decoding, large community | Python stack, big images; per-model tuning for peak numbers |
| **SGLang** (v1.0) | SGLang project (LMSYS origins) | NVIDIA, AMD, TPU, Intel, Apple Silicon, Ascend, CPU | RadixAttention prefix reuse, fast structured output, strong large-MoE and disaggregated serving, EAGLE speculation | Similar operational profile to vLLM |
| **TensorRT-LLM** (v1.3) | NVIDIA | NVIDIA GPUs only | Peak NVIDIA performance, FP8 and NVFP4 kernels, deep integration with NVIDIA Dynamo and Triton | NVIDIA lock-in; NGC containers; **collects anonymous telemetry by default** |
| **llama.cpp** | ggml-org | Almost anything: CPU, Metal, CUDA, Vulkan, ROCm, SYCL | One binary, GGUF quantization, edge and Apple Silicon, small footprint | Lower peak throughput on big GPUs; fewer multi-GPU features |
| **ONNX Runtime GenAI** (v0.20) | Microsoft | CPU, CUDA, DirectML, WebGPU, TensorRT RTX | ONNX models on Windows, edge and browsers; the engine under Foundry Local | Model must be exported first; fewer server-side features |

Two more names you'll meet. **NVIDIA Dynamo** (v1.8) and **llm-d** aren't engines: they orchestrate engines (vLLM, SGLang, TensorRT-LLM) across many GPUs, with KV-aware routing and prefill/decode disaggregation (Week 23). And Hugging Face **Text Generation Inference (TGI)** has been archived since late 2025, so migrate off it if you still run it.

How to choose, in practice:

- **A Kubernetes GPU fleet serving open models:** start with vLLM or SGLang. Benchmark both on your model with your traffic (Day 109); the winner differs by model and workload.
- **All NVIDIA, and the last 20–40% of throughput is worth engineering time:** add TensorRT-LLM to the benchmark.
- **CPU, laptop, edge or Apple Silicon:** llama.cpp (or Ollama on top of it).
- **Windows apps, browsers, or a Microsoft on-device stack:** ONNX Runtime GenAI.

> **Infra analogy.** Choosing an engine is like choosing an ingress controller. They all implement the same API (OpenAI-compatible HTTP, like the Ingress or Gateway API), so clients don't care. They differ in performance, features at the edges, and how they fit your operations, and you'd benchmark two before standardizing on one.

### 2. SGLang and RadixAttention

SGLang (Zheng et al., 2024) started as a *language* for LLM programs (a Python DSL with `gen`, `select` and `fork` primitives) plus a *runtime* to execute them fast. The runtime's key idea is **RadixAttention**: keep the KV cache of finished requests in a **radix tree** (a compressed trie) keyed by token sequences, instead of throwing it away.

- When a new request arrives, the runtime walks the tree to find the **longest cached prefix**, reuses its KV entries and prefills only the rest.
- When memory runs out, it evicts **least-recently-used leaves** first (`--radix-eviction-policy lru` by default), so shared prefixes near the root survive longest.
- The scheduler can order the queue to maximize hits: `--schedule-policy lpm` (longest prefix match) instead of the default `fcfs`.

Where it pays off: multi-turn chat (every turn resends the conversation), agents (long shared system prompts and tool definitions), few-shot prompts, and fan-out patterns such as "generate five candidates from the same context". The paper reports up to 6.4× higher throughput than the state of the art at the time on such workloads.

vLLM's automatic prefix caching (Day 107) now does the same job with hashed blocks instead of a tree, so the gap between the two has narrowed. The tree makes "longest match" and prefix-aware scheduling natural; the hash table is simple and fits the block allocator. Both depend on your prompts sharing *exact* token prefixes, which is a design rule for your application: **put the stable parts of a prompt first** (system prompt, tool definitions, documents) and the variable parts last.

SGLang's launch command is `sglang serve <model> --host 0.0.0.0 --port 30000` (or the older `python -m sglang.launch_server --model-path ...`), and it serves the same OpenAI-compatible API.

### 3. TensorRT-LLM

TensorRT-LLM began as a compiler: you built a TensorRT *engine* for one model, GPU type, precision and maximum batch shape, and served the engine. Since version 1.0 it's "architected on PyTorch": the default path loads a Hugging Face checkpoint directly, with NVIDIA's custom kernels, so you can run:

```bash
trtllm-serve Qwen/Qwen3-8B --host 0.0.0.0 --port 8000 --no-telemetry
```

in NVIDIA's NGC container. What you get for the lock-in: in-flight batching (NVIDIA's name for continuous batching), a paged KV cache with reuse, FP8 on Hopper and NVFP4 on Blackwell (Day 101's formats, with kernels tuned for each GPU generation), speculative decoding, disaggregated serving and wide expert parallelism. It also ships `trtllm-bench` and `trtllm-eval`.

> **In production.** TensorRT-LLM collects anonymous usage telemetry by default (GPU type, model architecture, configuration, but not prompts or weights, according to its README). Turn it off with `TRTLLM_NO_USAGE_STATS=1` (or `DO_NOT_TRACK=1`) in the pod spec, or `--no-telemetry` on the CLI, if your environment requires it. Check every engine's telemetry defaults before deploying to a regulated environment.

### 4. ONNX Runtime GenAI

ONNX Runtime is Microsoft's general-purpose inference engine for ONNX graphs. **ONNX Runtime GenAI** (`onnxruntime-genai`) adds the generation loop on top: tokenization, the KV cache, search and sampling, and a model builder.

The workflow has two steps:

1. **Export.** `python -m onnxruntime_genai.models.builder -i <hf dir> -o <out> -p int4 -e cpu` converts a supported architecture into an ONNX graph with fused attention and a KV cache. It applies weight-only quantization (`MatMulNBits`, block size 32 by default), and writes a `genai_config.json`. Precision and execution provider must match: `int4` works for CPU, CUDA, DirectML and WebGPU, and `fp16` for CUDA, DirectML and TensorRT RTX.
2. **Run.** Use the `og.Model`, `og.Tokenizer`, `og.GeneratorParams` and `og.Generator` APIs from Python, C#, C++ or Java.

Microsoft's **Olive** tool (`olive-ai`) automates export, quantization and tuning across targets. Foundry Local serves ONNX Runtime GenAI models behind an OpenAI-compatible API. Choose ONNX when the target is a Windows app, a browser (WebGPU) or a device where a single portable format with many hardware back-ends matters more than peak server throughput.

### 5. Speculative decoding

Decode is slow because each token needs one full forward pass of the big model, and at small batch sizes that pass is limited by reading the weights, not by arithmetic. So checking several tokens in one pass costs about the same as generating one. **Speculative decoding** (Leviathan et al., 2023; Chen et al., 2023) uses that spare compute:

1. A cheap **draft** proposes $k$ tokens, one at a time: $d_1, \dots, d_k$.
2. The **target** model runs **once** on the context plus all $k$ draft tokens, producing its own prediction at every position.
3. **Accept** the longest prefix where the draft matches the target. Then append one token from the target: a correction at the first mismatch, or a free "bonus" token if all $k$ matched.
4. Roll back the KV caches past the accepted tokens and repeat.

With greedy decoding, the acceptance rule is "the draft token equals the target's argmax", and the output is **exactly** the target's greedy output. The target makes every decision; the draft only decides how many decisions get batched into one pass.

With sampling, the rule is probabilistic. Accept $d_i$ with probability $\min(1, p(d_i)/q(d_i))$, where $p$ and $q$ are the target's and draft's probabilities. On rejection, sample from the normalized residual $\max(0, p - q)$. Leviathan et al. prove the output then has *exactly the target's distribution*. Speculation is lossless in both cases; only "lossy" variants that relax the rule (some engines offer them, clearly labelled) change outputs.

**When does it pay?** Call the per-token acceptance rate $\alpha$ and the draft's cost per token relative to a target pass $c$. If acceptances were independent, a round would produce on average

$$
\mathbb{E}[\text{tokens per target pass}] = \frac{1 - \alpha^{k+1}}{1 - \alpha}
$$

tokens and cost $1 + kc$ target-pass equivalents, so the speed-up is roughly $\frac{1-\alpha^{k+1}}{(1-\alpha)(1+kc)}$ (Leviathan et al., Section 3). Three consequences:

- **High acceptance is essential.** Code, structured output, lists, and text that copies the prompt (summaries, edits, RAG answers) are predictable. Open-ended creative writing isn't.
- **The draft must be *much* cheaper than the target**: $c$ of 0.01–0.05, such as a 1B draft for a 70B target, or a small head attached to the target. A 135M draft for a 360M target has $c \approx 0.4$, which you'll see is too expensive.
- **Verification must actually be nearly free.** That holds on a GPU at small batch sizes. On a CPU, or on a GPU already running a large batch, a $(k+1)$-token pass costs noticeably more than a 1-token pass, and speculation competes with other users' work. Engines therefore aim speculation at **low-to-medium load, latency-sensitive** serving; vLLM's docs describe it as a tool to "reduce inter-token latency under medium-to-low QPS".

**Where the draft comes from:**

| Method | Draft source | Extra model? |
| --- | --- | --- |
| Draft model | A small model with the same tokenizer (e.g. Qwen3-0.6B for Qwen3-8B) | Yes |
| N-gram / prompt lookup | Match the last few tokens against the prompt and earlier output, and propose what followed | No: great for summaries, code edits, RAG |
| Suffix decoding | Like n-gram, but also matches against previous responses | No |
| Medusa (Cai et al., 2024) | Extra decoding heads on the target, verified as a tree | Small heads, trained |
| EAGLE, EAGLE-3 (Li et al., 2024; 2025) | A one-layer draft network that reads the target's hidden states; EAGLE-3 fuses several layers and reports up to 6.5× speed-up | Small, trained (vLLM's `speculators` or SGLang's SpecForge) |
| Multi-token prediction (MTP) | Heads trained *with* the model (DeepSeek-V3, some Qwen and Gemma models) | Built in |

How to turn it on in each engine (all verified against current docs):

```bash
# vLLM: a JSON speculative config (methods include draft_model, ngram, eagle, eagle3, mtp)
vllm serve Qwen/Qwen3-8B --speculative-config \
  '{"method": "draft_model", "model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 5}'
vllm serve Qwen/Qwen3-8B --speculative-config \
  '{"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4}'

# SGLang: EAGLE3 (recommended), EAGLE, MTP, STANDALONE (draft model), NGRAM, ...
sglang serve meta-llama/Llama-3.1-8B-Instruct --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path <eagle3 draft> --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4

# llama-server: -md loads the draft; --spec-type turns speculation on (default: none)
llama-server -m target.gguf -md draft.gguf --spec-type draft-simple --spec-draft-n-max 8
llama-server -m target.gguf --spec-type ngram-simple    # no draft model
```

> **Watch out.** In llama.cpp b13526, `-md` alone loads the draft model and then **doesn't use it**, because `--spec-type` defaults to `none`. The first version of today's lab fell into exactly this trap: it reported identical speeds with and without a draft. Always confirm that speculation is happening: llama-server's response timings include `draft_n` and `draft_n_accepted` only when drafting occurred, and `/metrics` has `llamacpp:spec_decode_num_draft_tokens_total`.

## Build (55 min)

The reference solutions are [`labs/week_22/speculative.py`](../../../labs/week_22/speculative.py) (tested in [`test_speculative.py`](../../../labs/week_22/test_speculative.py)), [`labs/week_22/day_108_speculative_decoding.py`](../../../labs/week_22/day_108_speculative_decoding.py) and [`labs/week_22/day_108_onnx_genai.py`](../../../labs/week_22/day_108_onnx_genai.py).

```bash
uv run python labs/week_22/day_108_speculative_decoding.py             # ~3-5 min on CPU
uv run --with onnxruntime-genai python labs/week_22/day_108_onnx_genai.py   # ~1 min
```

The draft is SmolLM2-135M-Instruct and the target is SmolLM2-360M-Instruct: same family, same tokenizer (the script asserts the vocabularies match). Your Month 5 model is a fine-tuned 135M, so it can't be its own target. Use it as a *draft* for a fine-tuned 360M if you trained one (`DRAFT_MODEL=...`), or keep the base pair.

### Step 1 — Write greedy speculative decoding (25 min)

Implement `speculative_generate(target, draft, prompt_ids, max_new_tokens, k, eos_token_id)` before reading the reference. Keep a `DynamicCache` for each model, and a helper that feeds a model only the tokens its cache hasn't seen yet:

```python
def _feed(model, cache, seq):
    start = cache.get_seq_length()
    return model(input_ids=torch.tensor([seq[start:]]), cache=cache, use_cache=True).logits[0]
```

The core loop:

```python
drafted = []
for _ in range(k):                                   # 1. draft k tokens, cheap model
    tok = int(_feed(draft, d_cache, seq + drafted)[-1].argmax())
    drafted.append(tok)
    if tok == eos_token_id:
        break
logits = _feed(target, t_cache, seq + drafted)        # 2. ONE target pass over all of them
preds = logits[-(len(drafted) + 1):].argmax(dim=-1).tolist()
n_acc = 0                                             # 3. accept the agreeing prefix...
while n_acc < len(drafted) and drafted[n_acc] == preds[n_acc]:
    n_acc += 1
seq += drafted[:n_acc] + [preds[n_acc]]               #    ...plus the target's own next token
_rollback(t_cache, len(seq) - 1)                      # 4. forget rejected positions
_rollback(d_cache, len(seq) - 1)
```

Two details trip people up:

- **Indexing.** `logits[-(len(drafted) + 1):]` gives the target's prediction *after* the last accepted context token and after each draft token. `preds[i]` is what the target would have produced in place of `drafted[i]`, and `preds[len(drafted)]` is the bonus token.
- **Rollback.** Both caches now contain entries for rejected draft tokens. `DynamicCache.crop(-n)` removes the last `n` positions (in transformers 5.x a negative argument means "this many tokens"). Keep `len(seq) - 1` positions: the newest token hasn't been fed to either model yet.

Then run the tests:

```bash
uv run pytest -q labs/week_22/test_speculative.py
```

They check that greedy decoding with the cache matches `model.generate`, that speculative output **equals** target greedy output for several `k`, that a draft identical to the target accepts everything (so each target call yields $k+1$ tokens), and that generation stops at end-of-sequence. The equality test is the one that matters: it's your proof that speculation changed the cost and not the answer.

### Step 2 — Measure acceptance and speed-up (10 min)

The script runs three prompts with 96 new tokens (32 for the list), target alone and then with $k = 2, 4, 6$, FP32 on CPU. Here are two runs on the reference machine. The acceptance, tokens per call and target calls were **identical** in both, because they're deterministic properties of the two models and the prompt. The timings weren't:

| prompt | k | identical output? | acceptance | tokens / target call | target calls | speed-up, run 1 | speed-up, run 2 |
|---|---:|---|---:|---:|---:|---:|---:|
| code | — | — | — | 1.00 | 96 | 1.00 (15.4 s) | 1.00 (24.0 s) |
| code | 2 | yes | 94% | 2.82 | 34 | 1.03× | 1.52× |
| code | 4 | yes | 92% | 4.57 | 21 | 1.25× | 2.36× |
| code | 6 | yes | 83% | 6.00 | 16 | 1.20× | 1.48× |
| list | 2 | yes | 96% | 2.91 | 11 | 1.08× | 0.59× |
| list | 4 | yes | 89% | 4.57 | 7 | 1.07× | 1.02× |
| list | 6 | yes | 90% | 6.40 | 5 | 1.22× | 0.67× |
| open | 2 | yes | 62% | 2.23 | 43 | 0.71× | 0.73× |
| open | 4 | yes | 44% | 2.74 | 35 | 0.64× | 0.50× |
| open | 6 | yes | 33% | 3.00 | 32 | 0.57× | 0.43× |

What to take from it:

- **Exactness held every time.** All nine speculative runs produced exactly the target's tokens.
- **Acceptance depends on the text.** The code prompt (a Fibonacci function with a docstring) and the planet list are predictable: 83–96% of draft tokens accepted, and at $k = 6$ the target ran 6× fewer times. The open-ended story accepted 33–62%, and acceptance *falls* as $k$ grows, because a long guess about a story rarely survives.
- **Fewer target calls isn't the same as faster.** At $k = 4$ the code prompt needed 21 target calls instead of 96, but the best speed-up measured was 2.4×, and the other run gave 1.25×. The draft costs about 0.4 of a target pass here ($c \approx 0.4$), so four draft steps cost 1.6 target passes, and on a CPU the 5-token verification pass is not free. Plug in $\alpha = 0.92, k = 4, c = 0.4$: the formula predicts about $4.3 / 2.6 \approx 1.6×$.
- **Open-ended text got slower**, by 1.4–2.3×, in both runs. You pay for $k$ draft steps and a wider verification, and keep only two or three tokens.
- **The timings are noisy.** The same code baseline took 15.4 s in one run and 24.0 s in the other on this shared machine. The deterministic columns are trustworthy; to quote a speed-up, repeat and interleave runs (Day 105's lesson again).

### Step 3 — The same thing in llama-server (10 min)

The script converts SmolLM2-360M-Instruct to a Q8_0 GGUF and serves it three ways: alone, and with the 135M Q8_0 GGUF as a draft (`-md ... --spec-type draft-simple`) with at most 4 and 8 draft tokens per round. It sends the code prompt with `temperature: 0` and `cache_prompt: false`:

| llama-server (360M Q8_0, 4 threads) | tokens | decode tok/s | drafted | accepted | wall s |
|---|---:|---:|---:|---:|---:|
| target only | 96 | 29.1 | — | — | 3.94 |
| + draft, `--spec-draft-n-max 4` | 96 | 17.6 | 82 | 74 (90%) | 6.33 |
| + draft, `--spec-draft-n-max 8` | 96 | 21.4 | 96 | 82 (85%) | 5.42 |

All three produced the same text. Acceptance is high (85–90%), as in your Python version, but speculation **slowed decoding down** by 26–40%. The cause is the same $c \approx 0.4$: a 135M draft is far too big relative to a 360M target. Also, llama.cpp's quantized CPU kernels make the single-token target pass so cheap (34 ms) that there's little to save.

Speculation would win with a 1B draft for a 30B+ target on a GPU. Draw the conclusion for your own deployment: **measure speculative decoding on the target hardware with your traffic before enabling it.** It's a tuning knob, not a default.

### Step 4 — Export to ONNX and run in ONNX Runtime GenAI (10 min)

`onnxruntime-genai` isn't in the course's dependencies, so run it as an overlay with `uv run --with onnxruntime-genai` (it pulls in `onnxruntime`; the reference used onnxruntime-genai 0.20.0 and onnxruntime 1.32.0). The script:

1. Calls the model builder on the local Hugging Face snapshot. Use `-i <dir>`: `-m <hub id>` insists on a Hugging Face token even for public models.
2. Loads the result and generates greedily, timing the first token and the decode rate.

```python
model = og.Model(str(DST))
tok = og.Tokenizer(model)
ids = tok.encode(tok.apply_chat_template(messages_json, add_generation_prompt=True))
params = og.GeneratorParams(model)
params.set_search_options(do_sample=False, max_length=len(ids) + 96)
gen = og.Generator(model, params)
gen.append_tokens(ids)                 # prefill
while not gen.is_done():
    gen.generate_next_token()          # one decode step
    new_token = gen.get_next_tokens()[0]
```

On the reference machine:

```text
built smollm2-135m-int4-cpu in 16.2 s
smollm2-135m-int4-cpu: 85.9 MiB on disk
genai_config model.type: llama | context_length: 8192
prompt 49 tokens | 96 new tokens | first token 173 ms | decode 123.9 tok/s
```

A second run decoded at 93.7 tok/s, so there's the usual noise. The 85.9 MiB model is in the same size class as the 100.6 MiB Q4_K_M GGUF, and decode speed is in the same range as llama.cpp's. ONNX Runtime uses all physical cores by default, though, against llama.cpp's 4 threads, so this isn't a controlled comparison. Look inside the output directory: `model.onnx` (the graph, 210 KB), `model.onnx.data` (the weights), `genai_config.json` (context length, EOS tokens, search defaults, session options) and the tokenizer files. That directory is the deployable artifact, just as the GGUF file is for llama.cpp.

## Reflect (15 min)

### Check your understanding

1. Why is greedy speculative decoding guaranteed to produce the target model's exact output? What's the equivalent guarantee for sampling?
2. In the lab, the code prompt at $k = 4$ needed 21 target calls instead of 96, yet ran at most 2.4× faster. Give two reasons.
3. Why did acceptance on the story prompt *fall* as $k$ grew?
4. You serve a RAG assistant whose answers quote heavily from retrieved documents. Which speculation method would you try first, and why?
5. Your vLLM fleet runs at high load (large batches) during the day and low load at night. How might speculative decoding behave in each period?
6. What does RadixAttention store, and how should you structure prompts to benefit from it (or from vLLM's prefix caching)?
7. A team wants TensorRT-LLM for its throughput. What two operational questions do you raise before agreeing?
8. When would you choose ONNX Runtime GenAI over llama.cpp for an on-device deployment?

<details>
<summary>Answers</summary>

1. The target makes every decision: a draft token is kept only if it equals the target's argmax at that position, and the token after the accepted prefix always comes from the target. The output is token-for-token what the target would have produced alone. For sampling, the modified rejection rule (accept with probability $\min(1, p/q)$, resample rejections from the normalized residual $\max(0, p - q)$) makes the output follow exactly the target's distribution.
2. Each round also runs four draft forward passes, at about 0.4 of a target pass each on this CPU, and the 5-token verification pass costs more than a 1-token pass on a CPU (there's no idle compute to absorb it, unlike a GPU at batch 1). Also, timing noise on a shared machine.
3. Each extra draft token is conditioned on the previous draft tokens being right. In open-ended text the draft's chance of matching each token is low, so the chance of a long run of matches falls geometrically, and the extra tokens are mostly wasted (the measured rate counts them as proposed but rejected).
4. N-gram or prompt-lookup speculation (or suffix decoding). Answers that copy spans from the prompt have high acceptance from simple lookup, and it needs no draft model, no extra memory and no training.
5. At night (small batches, spare compute) it should cut inter-token latency. During the day, the GPU's compute is already busy with large batches, so verification work competes with other users and speculation can reduce throughput. Use dynamic or adaptive speculation if the engine offers it, or measure both regimes and decide.
6. The KV cache of earlier requests, in a radix tree keyed by token sequences, so a new request reuses the longest matching prefix. Put the stable parts first (system prompt, tool definitions, shared documents, few-shot examples) and the per-request parts last, and keep the stable parts byte-identical (no timestamps or request IDs at the top).
7. Any two of: NVIDIA lock-in (can we run on other accelerators later?); its telemetry default and how we disable it; the NGC container and upgrade cadence, and who builds and patches images; whether the gain over vLLM or SGLang on *our* model and traffic justifies a second engine to operate.
8. When the target is a Windows app, a browser (WebGPU), or a device where the Microsoft stack (DirectML, Foundry Local, Olive) is already the platform, or when you want one ONNX artifact for many hardware back-ends.

</details>

### Journal prompt

In `ml-lab/journal/day-108.md`: for your Month 5 triage service, write down which engine you'd run on (a) a GPU node pool and (b) a fleet of CPU-only edge boxes, and whether you'd enable speculative decoding on either. Justify each with a number from this week.

### Study with NotebookLM

Add to your **Week 22** notebook: this session file, the [speculative decoding paper](https://arxiv.org/abs/2211.17192), the [SGLang paper](https://arxiv.org/abs/2312.07104), and vLLM's [speculative decoding docs](https://docs.vllm.ai/en/latest/features/speculative_decoding/).

Prompts:

- "Walk me through the speculative sampling acceptance rule with a three-token vocabulary and concrete probabilities, and show why the output distribution equals the target's."
- "Compare RadixAttention with vLLM's hash-based automatic prefix caching: data structures, eviction, and scheduling."
- "Give me five deployment scenarios and ask me to choose an engine for each, then critique my answers."

## Stretch goals (optional)

1. **Sampling.** Extend `speculative_generate` to temperature sampling with the $\min(1, p/q)$ rule and residual resampling. Test that it's unbiased: with a fixed seed per position, compare token frequencies over many runs against plain sampling from the target.
2. **N-gram drafts.** Replace the draft model with prompt lookup: propose the tokens that followed the last 3 tokens' previous occurrence in the context. Measure acceptance on a "rewrite this paragraph" prompt.
3. **No draft at all.** Run `llama-server -m <360M> --spec-type ngram-simple` on a summarization prompt and compare `draft_n_accepted` with today's draft-model numbers.
4. **ONNX on a GPU.** If you have an NVIDIA GPU, build with `-p fp16 -e cuda` (or `-p int4 -e cuda`) and compare with llama.cpp's CUDA build on the same model.
5. **Bigger gap.** If your machine has the memory, repeat Step 3 with a 1.7B target (SmolLM2-1.7B-Instruct, same tokenizer) and the 135M draft. Does speculation now win?

## Further reading

- Leviathan, Kalman and Matias, [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (ICML 2023).
- Chen et al., [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318) (2023).
- Cai et al., [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774) (2024).
- Li et al., [EAGLE](https://arxiv.org/abs/2401.15077) (2024) and [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840) (2025).
- Zheng et al., [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104) (NeurIPS 2024).
- [SGLang speculative decoding docs](https://docs.sglang.io/docs/advanced_features/speculative_decoding) and [vLLM speculative decoding docs](https://docs.vllm.ai/en/latest/features/speculative_decoding/).
- [TensorRT-LLM quick start](https://nvidia.github.io/TensorRT-LLM/quick-start-guide.html) and [ONNX Runtime GenAI docs](https://onnxruntime.ai/docs/genai/).

## New terms

TensorRT-LLM, in-flight batching, `trtllm-serve`, SGLang, RadixAttention, radix tree, longest-prefix-match scheduling, ONNX Runtime GenAI, model builder, `MatMulNBits`, `genai_config.json`, Olive, Foundry Local, NVIDIA Dynamo, speculative decoding, draft model, target model, acceptance rate, bonus token, speculative sampling (rejection rule), n-gram / prompt-lookup speculation, suffix decoding, Medusa heads, EAGLE / EAGLE-3, multi-token prediction (MTP)
