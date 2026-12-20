# Day 110 — Week project: serve your model three ways and benchmark them

> **Month 6 · Week 22 · Session 110 of 120** · ~2 hours · **Friday: week project**
> **Prerequisites:** Day 106 (llama-server and Ollama), Day 107 (continuous batching), Day 109 (the benchmark client, TTFT, TPOT and goodput), Day 105 (the Q4_K_M GGUF you chose)
> **You will leave with:** one model behind three OpenAI-compatible servers, measured by one client on one workload, a serving report that recommends a server with evidence, and a Week 22 self-assessment

## Learning objectives

- **Build** a minimal OpenAI-compatible streaming server around Hugging Face transformers, so you know what the real servers add.
- **Run** a fair comparison of three servers: same model, same prompts, same thread budget, same client, one server at a time.
- **Evaluate** the results on goodput under an SLO, memory footprint and operational fit, not just tokens per second.
- **Write** a serving report that a platform team could act on.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from the week |
| 0:10–0:30 | Learn | What makes a fair comparison; reading the results |
| 0:30–1:40 | Build | Week project: three servers, one benchmark, one report |
| 1:40–2:00 | Reflect | Check your understanding + Week 22 self-assessment + journal |

## Warm-up (10 min)

1. What does a llama-server slot hold, and what does `-np 4` with `-c 4096` give each slot?
2. In one sentence each: what problem does PagedAttention solve, and what problem does continuous batching solve?
3. When does speculative decoding speed things up, and when does it slow them down?
4. Why did Day 109's one-slot server keep the same TPOT at concurrency 8 while its TTFT went from 0.25 s to 7.7 s?

<details>
<summary>Answers</summary>

1. A slot holds one request's state, mainly its part of the KV cache. `-c 4096 -np 4` splits the 4,096-token context into four 1,024-token slots (unless you use `--kv-unified`, which shares one pool between slots).
2. PagedAttention stops KV-cache memory being wasted on reservation and fragmentation, by allocating it in fixed-size blocks on demand. Continuous batching stops requests waiting for a whole batch to finish, by adding and removing requests at every decode step.
3. It speeds things up when the draft model's tokens are usually accepted (predictable text such as code or lists) and the server has spare compute (low load). It slows things down when acceptance is low (open-ended text) or the server is already busy.
4. With one slot, only one request decodes at a time, so each request's decode speed is unchanged. The others wait in a queue, and that wait is all TTFT.

</details>

## Learn (20 min)

### 1. What makes a comparison fair

A server comparison has many more ways to mislead than a model comparison, because the server, the model file and the machine all change the numbers. Hold everything constant except the server:

| Hold constant | How the lab does it |
| --- | --- |
| The model | All three serve SmolLM2-135M-Instruct. The naive server loads the original FP32 weights (that's what you'd do without a model-serving tool); llama-server and Ollama load the **same** Day 104 Q4_K_M GGUF. |
| The prompts | 16 "summarise this GitHub issue" chat prompts from the triage dataset, in the same order. |
| The decoding | Greedy (temperature 0), `max_tokens` 64. |
| The CPU budget | 4 threads each (`torch.set_num_threads`, `-t 4`, `PARAMETER num_thread 4`). |
| The concurrency | Up to 4 requests in parallel: llama-server `-np 4`, Ollama `OLLAMA_NUM_PARALLEL=4`. The naive server has a lock instead. |
| The client and SLO | Day 109's `bench_client`, SLO TTFT ≤ 1 s and TPOT ≤ 100 ms, at concurrency 1 and 4. |
| Isolation | One server at a time; the others are stopped. |

One thing isn't held constant, on purpose: **output length**. Day 109 forced 64 tokens with `ignore_eos` to compare *settings* of one server. Today each server stops when the model emits its end-of-turn token, as it would in production, and the report includes `mean_output_tokens`. This shows something a fixed length hides: the FP32 model and the Q4_K_M model write *different answers* to the same prompts (24.6 vs about 34 tokens on average). A quantized model isn't the same model, and that's another reason Day 105's evaluation matrix comes before serving.

### 2. What each server adds

- **Naive transformers + FastAPI** ([`labs/week_22/naive_server.py`](../../../labs/week_22/naive_server.py), about 150 lines). It implements `/v1/chat/completions` with server-sent-event streaming and usage, greedy decoding with a KV cache (`DynamicCache`), and **one request at a time** behind an `asyncio.Lock`. That's roughly what many teams first ship: a model in a web framework.
- **llama-server.** A C++ engine with quantized kernels, slots with continuous batching, prompt caching, `/metrics`, grammars and an OpenAI-compatible API in one binary.
- **Ollama.** A Go server that runs llama.cpp-based runners, plus model management: a Modelfile, a content-addressed blob store, model loading and unloading (`OLLAMA_KEEP_ALIVE`) and a registry. It trades some control (fewer engine knobs, its own copy of ggml at its own revision) for a smoother developer workflow.

### 3. The axes of the decision

Rank servers on several axes, and say which ones your use case weights:

1. **Goodput at your SLO, per replica.** This sets the replica count and the bill.
2. **Memory per replica.** This sets the node size and how many replicas fit.
3. **Operational fit.** Metrics, health endpoints, configuration as flags or files, image size, start-up time, upgrade cadence, and how it fits Kubernetes (Week 23).
4. **Feature fit.** Structured output, LoRA adapters, tool calling, embeddings, the API surface your clients need.
5. **Hardware fit.** CPU, Apple Silicon, one GPU, many GPUs. On a GPU fleet, today's two winners aren't the answer: that's vLLM or SGLang territory (Days 107–108).

## Build (70 min) — Week project: three servers, one benchmark

The reference solution is [`labs/week_22/day_110_serve_three_ways.py`](../../../labs/week_22/day_110_serve_three_ways.py). It needs the Day 104 GGUF and, for Ollama, Docker. It takes about 5–10 minutes on a laptop CPU.

```bash
uv run python labs/week_22/day_110_serve_three_ways.py
SKIP_OLLAMA=1 uv run python labs/week_22/day_110_serve_three_ways.py     # no Docker
QUICK=1 uv run python labs/week_22/day_110_serve_three_ways.py           # 8 requests per level
# your Month 5 model (merged weights + the GGUF you built from it on Day 104):
MODEL_ID=~/ml-lab/models/triage-merged GGUF_NAME=triage-merged \
  uv run python labs/week_22/day_110_serve_three_ways.py
```

### Step 1 — Write the naive server (20 min)

Before reading the reference, write your own. You need:

1. A pydantic request model with `messages`, `max_tokens`, `stream` and `stream_options`.
2. A generation loop: apply the chat template, run the prompt through the model once (prefill), then feed one token at a time with the cache (decode). Stop at `eos_token_id` or `max_tokens`.
3. Streaming: a `StreamingResponse` with `media_type="text/event-stream"` that yields `data: {json}\n\n` chunks shaped like OpenAI's `chat.completion.chunk`, a final chunk with `usage` when `stream_options.include_usage` is set, and `data: [DONE]\n\n`.
4. Non-blocking model calls. A forward pass is CPU-bound, so run it with `asyncio.to_thread` or the event loop freezes and even `/health` stops answering.

The key lines of the reference:

```python
def _step(self, ids: list[int], cache: DynamicCache) -> int:
    start = cache.get_seq_length()  # tokens already in the cache
    with torch.inference_mode():
        logits = self.model(input_ids=torch.tensor([ids[start:]]), cache=cache).logits
    return int(logits[0, -1].argmax())
```

The first call sends the whole prompt (prefill); every later call sends only the newest token (decode). In transformers 5.x the keyword is `cache`; in 4.x it was `past_key_values`. Check yours with `inspect.signature(model.forward)`.

Test it before benchmarking it:

```bash
MODEL_ID=HuggingFaceTB/SmolLM2-135M-Instruct uv run uvicorn labs.week_22.naive_server:app \
  --host 127.0.0.1 --port 18690 &
uv run python -c "
from openai import OpenAI
c = OpenAI(base_url='http://127.0.0.1:18690/v1', api_key='x')
for ch in c.chat.completions.create(model='naive', stream=True, max_tokens=20,
        messages=[{'role': 'user', 'content': 'Say hi'}]):
    print(ch.choices[0].delta.content or '', end='', flush=True)"
kill %1
```

`uv run pytest -q labs/week_22/test_naive_server.py` checks the reference on a tiny random-weight Llama (so it runs in seconds): the non-streaming answer and token counts must match a plain greedy loop, and four concurrent streaming clients (Day 109's `bench_client`) must all succeed while the model only ever runs one request at a time.

### Step 2 — Run the comparison (10 min of runtime)

Predict first. Write down which server will have the best goodput at concurrency 4, and by roughly how much. Then run the script. On the reference machine (a shared 16-core laptop, 4 threads per server, 16 requests per level):

| server | conc | req/s | out tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | ITL p99 ms | E2E p50 ms | mean out tokens | SLO met | memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| naive (transformers FP32) | 1 | 0.279 | 6.9 | 614.3 | 1235.6 | 117.9 | 217.0 | 3639.1 | 24.6 | 0% | 2,241 MiB RSS |
| naive (transformers FP32) | 4 | 0.290 | 7.1 | 10041.6 | 13940.0 | 115.8 | 191.4 | 12788.3 | 24.6 | 0% | 2,241 MiB RSS |
| llama-server Q4_K_M | 1 | 1.365 | 46.7 | 200.2 | 309.6 | 15.4 | 32.0 | 615.2 | 34.2 | 100% | 282 MiB RSS |
| llama-server Q4_K_M | 4 | 2.413 | 84.5 | 97.5 | 305.0 | 41.5 | 73.9 | 1347.4 | 35.0 | 100% | 282 MiB RSS |
| Ollama Q4_K_M | 1 | 1.511 | 51.7 | 209.0 | 301.3 | 13.7 | 21.8 | 578.5 | 34.2 | 100% | 937 MiB (container) |
| Ollama Q4_K_M | 4 | 2.753 | 98.4 | 95.1 | 328.2 | 35.6 | 59.3 | 1275.4 | 35.8 | 100% | 937 MiB (container) |

Your table is written to `labs/week_22/output/day110_table.md`, and the full percentiles to `day110_report.json`.

### Step 3 — Read the table (15 min)

Work through these questions in your notes before reading the commentary.

**Naive vs the engines.** The naive server decodes at 116–118 ms per token: it fails the 100 ms TPOT SLO even with one user, so its goodput is zero at both levels. The engines decode at 14–15 ms per token with one user, about **8× faster**, from the same model on the same four threads. Where does that come from?

- **Bytes moved per token.** Decode is memory-bandwidth-bound (Day 104). The FP32 model reads 4 bytes per weight per token; Q4_K_M reads about 0.8 (6.27 bits per weight for this model). That's about 5× less data.
- **Kernels and overhead.** llama.cpp's hand-written, quantized CPU kernels and a C++ loop, against PyTorch's eager mode, which launches one operator at a time with Python in between. For a model this small, per-operator overhead is a large share of each step.

So this comparison mixes two changes: quantization and the engine. Stretch goal 1 separates them.

**Concurrency.** With 4 users, the naive server's throughput doesn't move (0.279 → 0.290 req/s) and median TTFT jumps from 0.6 s to 10 s: everyone queues behind the lock. Both engines nearly double their request throughput (llama-server 1.365 → 2.413, Ollama 1.511 → 2.753) and keep every request inside the SLO. As on Day 109, TPOT rises with the batch (15 → 41 ms) but TTFT stays low because requests join the batch instead of queueing. That's continuous batching working.

**Memory.** The naive server's 2.2 GiB resident set holds PyTorch, transformers and 540 MB of FP32 weights. llama-server holds a 100 MiB model, a 4,096-token KV cache and its compute buffers in 282 MiB. Ollama's 937 MiB is the whole container's cgroup: the Go server, a runner process with its own context and compute buffers, and some page cache for the model blob that `ollama create` copied into Ollama's store (Docker's figure excludes only part of the page cache). On a node, that difference is the number of replicas you can pack.

**llama-server vs Ollama.** Ollama came out 10–15% ahead on throughput here. Before you believe it, remember Day 105's finding: identical files measured 30% apart on this shared machine. Both run llama.cpp-family code with the same thread count on the same file; the difference could be build flags, ggml revision, batch sizes or noise. To call it, you'd interleave runs, repeat them, and pin CPUs. For a decision, the useful conclusion is "the two engines perform about the same on this workload", and the decision turns on the other axes.

### Step 4 — Make it a fair fight, at least once (10 min, optional)

Pick one confounder and remove it:

- **Noise.** Run the script three times and report the median and range for each cell.
- **Thread pinning.** Start each server under `taskset -c 0-3` so they get the same cores.
- **Precision.** Set `MODEL_ID` to a directory where you saved an FP16 or BF16 copy of the model, or skip quantization in the comparison by serving an F16 GGUF with llama-server (`GGUF_NAME` and a Day 104 F16 file). Which half of the 8× gap is quantization and which is the engine?

### Step 5 — Write the serving report (15 min)

In `ml-lab/reports/week-22-serving-report.md`, use this template. Keep it to a page.

```markdown
# Serving report — <model name, quantization>, <date>

## 1. Recommendation
Serve with <server> at <flags>, <N> replicas of <size>, for <traffic estimate>.
One-sentence justification with the key number (goodput at SLO, memory).

## 2. Workload and SLO
Prompt and output length (mean, p90), arrival pattern, SLO (TTFT p99, TPOT p99), why.

## 3. Method
Hardware, threads, server versions and flags, model files (with SHA-256), client,
requests per level, closed/open loop, warm-up, cache settings, repetitions.

## 4. Results
The table. Goodput and SLO attainment first; throughput second; memory.

## 5. Why not the others
One line each, with the number that ruled it out.

## 6. Risks and follow-ups
Noise, untested loads (long prompts, overload), quality differences between
the FP32 and quantized outputs, what you'd measure on the target hardware.
```

A model answer for the reference results would recommend llama-server over Ollama for a Kubernetes deployment: the same performance within noise, a third of the memory, a single static binary configured entirely by flags, a Prometheus `/metrics` endpoint, and none of Ollama's model-management layer, which a cluster replaces with images and object storage anyway. Ollama is the better choice for a developer laptop. The naive server is ruled out by its TPOT (118 ms against a 100 ms SLO) and its queueing. And every number above comes from a shared laptop CPU, so the report's first follow-up is to measure on the target node type.

### Step 6 — Clean up (2 min)

The script stops each server when it finishes and removes the `mlw-m06-ollama-bench` container. Check:

```bash
docker ps -a --filter name=mlw-m06- --format '{{.Names}}'   # expect nothing
pgrep -a llama-server || echo "none running"
```

## Reflect (20 min)

### Check your understanding

1. The naive server failed its TPOT SLO with a single user. Name the two separate causes, and how you'd measure each one's share.
2. Why does the naive server's throughput stay at 0.28 req/s from concurrency 1 to 4, while the engines' throughput nearly doubles?
3. The FP32 and Q4_K_M models produced different average answer lengths (24.6 vs 34.2 tokens) for the same greedy prompts. Why, and why does it matter for how you compare servers?
4. A colleague reads the table and says "Ollama is 14% faster, ship Ollama". What do you say?
5. Why does Ollama's container use three times the memory of llama-server for the same GGUF?
6. Your platform runs on GPUs and your traffic is 50 requests per second. Which of today's servers, if any, would you put in the report's shortlist, and what would you benchmark instead?
7. Day 109 forced 64 output tokens with `ignore_eos`; today didn't. When is each the right choice?

<details>
<summary>Answers</summary>

1. Precision (FP32 reads about 5× more bytes per token than Q4_K_M, on a bandwidth-bound step) and the engine (eager PyTorch with Python between operators, against llama.cpp's fused, quantized C++ kernels). Measure them separately: serve an F16 or F32 GGUF with llama-server (same engine, more bytes), and run the transformers server with FP16 or BF16 weights (same engine, fewer bytes).
2. The naive server serializes requests behind a lock, so it only ever decodes one sequence; extra users just wait. The engines batch up to four sequences per decode step, and a step with four sequences costs much less than four steps with one, because the weights are read once per step.
3. Quantization changes the logits slightly, and greedy decoding follows the argmax, so once one token differs the continuations diverge, including where the model decides to stop. Throughput in tokens/s and E2E latency both depend on output length, so compare servers on the same model file where you can, report mean output tokens, and use `ignore_eos` when you need identical work.
4. The difference is inside this machine's measured noise (30% between identical files on Day 105), from one run each. Repeat and interleave runs, pin threads, measure on the target hardware, and then weigh it against memory (3× more for Ollama) and operational fit. Until then, the honest statement is "about the same".
5. It's a different measurement as well as a different server. Docker reports the whole container's cgroup: the Ollama Go server, a separate runner process with its own buffers, and some page cache for the blob `ollama create` copied into Ollama's store. llama-server's figure is one process's resident set, with the model memory-mapped from the original file. To compare like with like, run llama-server in a container too and read both from `docker stats`.
6. Neither llama-server nor Ollama is built for that. Shortlist vLLM and SGLang (and TensorRT-LLM on NVIDIA if you'll invest in it), and benchmark them on the target GPU with your real length distribution, an open-loop sweep with `vllm bench serve`, AIPerf or GuideLLM, and goodput at your SLO.
7. Use `ignore_eos` when comparing configurations of the *same model* (threads, slots, batch sizes, servers on one file), so each request does identical work. Let generation stop naturally when the comparison includes different model files or you want production-realistic latencies, and report the output lengths.

</details>

### Week 22 self-assessment

Tick each item you can do *without notes*. For anything you can't, revisit the session in brackets before Week 23. Week 23 puts the server you recommended today on Kubernetes.

**llama-server and Ollama (Day 106)**

- [ ] Start llama-server with an explicit context size, slot count, thread count and alias, and explain how `-c` is split across slots. (Day 106)
- [ ] Use one OpenAI client for chat, streaming, JSON-schema output and model listing against two different servers. (Day 106)
- [ ] Explain what "OpenAI-compatible" does and doesn't guarantee, and write a conformance check. (Day 106)
- [ ] Write a Modelfile for your GGUF and explain why the chat template must match the model. (Day 106)
- [ ] Explain what makes Apple Silicon good at local inference, and what to ship for an edge deployment. (Day 106)

**vLLM (Day 107)**

- [ ] Compute the KV-cache size per token for a model from its config. (Day 107)
- [ ] Explain static vs continuous batching, and fragmentation vs paged allocation. (Day 107)
- [ ] Implement a paged KV-cache block allocator with copy-on-write. (Day 107)
- [ ] Choose values for `--gpu-memory-utilization`, `--max-model-len`, `--max-num-seqs` and `--max-num-batched-tokens`, and say what each trades. (Day 107)
- [ ] Write a `vllm serve` command for a base model with several LoRA adapters, and route requests to an adapter by model name. (Day 107)

**The wider field and speculative decoding (Day 108)**

- [ ] Say when you'd choose TensorRT-LLM, SGLang, vLLM, ONNX Runtime GenAI or llama.cpp. (Day 108)
- [ ] Explain RadixAttention and the workloads that benefit from it. (Day 108)
- [ ] Explain why greedy speculative decoding produces exactly the target model's output, and when it speeds things up. (Day 108)
- [ ] Turn on draft-model speculation in llama-server and read its acceptance statistics. (Day 108)

**Benchmarking (Days 109–110)**

- [ ] Define TTFT, TPOT, ITL, E2E latency, throughput and goodput, and say what dominates each. (Day 109)
- [ ] Write a streaming benchmark client with percentiles and SLO-based goodput. (Day 109)
- [ ] Explain closed vs open loop and coordinated omission, and find the knee of a server. (Day 109)
- [ ] Spot common benchmark flaws: prompt-cache hits, varying output lengths, no warm-up, noisy machines. (Days 109–110)
- [ ] Run a fair multi-server comparison and write a serving report with a recommendation. (Day 110)

### Journal prompt

In `ml-lab/journal/day-110.md`: write a one-paragraph retrospective on Week 22. Which result changed your mental model most: the 8× gap between the naive server and the engines, the TTFT explosion with one slot, the goodput collapse at 150% load, or speculative decoding *slowing down* open-ended text? Add three retrieval questions that cover the whole week.

### Study with NotebookLM

Add to your **Week 22** notebook: this session file and your serving report.

Prompts:

1. "Generate a 15-question quiz covering all of Week 22, weighted towards batching, KV-cache memory and benchmark interpretation." Take it, then review your mistakes against the cited passages.
2. "Review my serving report as a sceptical platform engineer. Which claims need more evidence, and which numbers would you want measured on our hardware?"
3. "Create an Audio Overview on how this week's server will be deployed and autoscaled on Kubernetes in Week 23."

## Stretch goals (optional)

1. **Separate quantization from the engine.** Add a fourth server: llama-server with the F16 GGUF from Day 104. Now you have engine-only (naive FP32 vs llama-server F16) and quantization-only (F16 vs Q4_K_M) comparisons.
2. **Batch the naive server.** Replace the lock with a simple static batcher: collect requests for up to 50 ms, left-pad them, and decode them together. Compare its TTFT and goodput with llama-server's continuous batching at concurrency 4.
3. **Open loop.** Add a Poisson sweep (Day 109's `rate=`) to the script and find each engine's knee.
4. **A GPU, if you have one.** Add vLLM as a fourth server (`vllm serve HuggingFaceTB/SmolLM2-135M-Instruct --max-model-len 4096`). On a GPU, how do the naive server and vLLM compare?

## Further reading

- Hugging Face, [transformers: Caching](https://huggingface.co/docs/transformers/main/en/cache_explanation): how `DynamicCache` and other caches work.
- llama.cpp, [`llama-server` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md): every flag used today.
- Ollama, [FAQ](https://docs.ollama.com/faq): `OLLAMA_NUM_PARALLEL`, `OLLAMA_KEEP_ALIVE` and memory.
- Yu et al., [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu) (OSDI 2022): the paper that introduced iteration-level (continuous) batching.

## New terms

naive server (baseline), fair comparison (confounders), server-sent events (SSE) streaming, `asyncio.to_thread`, resident set size (RSS), engine overhead vs precision, serving report, operational fit
