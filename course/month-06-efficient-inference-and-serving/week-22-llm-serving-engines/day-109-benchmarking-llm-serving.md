# Day 109 — Benchmarking LLM serving: TTFT (time to first token), TPOT (time per output token), throughput, goodput

> **Month 6 · Week 22 · Session 109 of 120** · ~2 hours
> **Prerequisites:** Day 106 (llama-server, slots, `/metrics`), Day 107 (continuous batching, KV-cache capacity), Day 108 (speculative decoding changes per-token latency)
> **You will leave with:** an async streaming benchmark client you wrote and tested, concurrency sweeps and an open-loop arrival-rate sweep against llama-server, and the habit of reporting goodput under a stated service-level objective (SLO) instead of a single tokens-per-second number

## Learning objectives

- **Define** time to first token (TTFT), time per output token (TPOT), inter-token latency (ITL), end-to-end latency, request and token throughput, and goodput, and say what each one is dominated by.
- **Implement** a streaming benchmark client that measures them from server-sent events, with percentiles.
- **Compare** closed-loop and open-loop load generation and explain why closed loops hide overload.
- **Interpret** a concurrency sweep: where throughput stops scaling, what queueing does to TTFT, and the latency cost of batching.
- **Choose** between `vllm bench serve`, AIPerf and GuideLLM for a production benchmark, and avoid the common benchmarking traps.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from the previous session |
| 0:10–0:45 | Learn | Concept reading (this document) |
| 0:45–1:45 | Build | Benchmark client, sweeps, goodput |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Which phase of generation is compute-bound and which is memory-bandwidth-bound?
2. What does continuous batching change about how a new request waits?
3. Speculative decoding with a good draft makes each user's tokens arrive faster. What happens to its benefit when the server is already running a large batch?
4. You already run latency SLOs for web APIs. What's different about a response that streams for ten seconds?

<details>
<summary>Answers</summary>

1. Prefill (processing the prompt) is compute-bound: many tokens per weight read. Decode (one token per step per request) is memory-bandwidth-bound at small batch sizes.
2. It joins the running batch at the next engine step if there's KV-cache memory, instead of waiting for the current batch to finish.
3. It shrinks. A big batch already uses the spare compute that speculation exploits, so verifying draft tokens competes with other users' decode work. Speculation is a latency optimization for lightly loaded servers.
4. A single "response time" hides two different experiences: how long until *anything* appears, and how fast the text arrives afterwards. A user tolerates a few hundred milliseconds of waiting and then reads at a steady pace; a slow start and a slow stream fail for different reasons and have different fixes.

</details>

## Learn (35 min)

### 1. The metrics

For one streamed request:

| Metric | Definition | Dominated by | User feels it as |
| --- | --- | --- | --- |
| **TTFT** | Request sent → first content token received | Queueing + prefill (prompt length) | "Is it thinking?" |
| **ITL** | Gap between consecutive streamed tokens (a distribution per request) | Decode step time, and stalls when other requests' prefills run | Stutter |
| **TPOT** | $(\text{E2E} - \text{TTFT}) / (\text{output tokens} - 1)$: the mean decode time per token after the first | Decode step time at the current batch size | Reading speed |
| **E2E latency** | Request sent → last byte | All of the above × output length | Total wait for non-streaming clients |

And for a run:

| Metric | Definition |
| --- | --- |
| **Request throughput** | Completed requests per second |
| **Output-token throughput** | Generated tokens per second, summed over all requests: the number GPU vendors quote |
| **Goodput** | Completed requests per second **that met every SLO** |

TPOT and ITL sound like the same thing, but they aren't. TPOT is one number per request (an average). ITL is every gap, so its p99 catches the moment a long prefill froze your stream for 400 ms, which TPOT averages away. Tools differ in the details; vLLM's docs say outright that "metric terminology is not standardized across benchmarking tools". vLLM's benchmark uses the TPOT formula above and records ITL per streamed *output*. With speculative decoding one output can carry several tokens, so mean ITL can be 40 ms while TPOT is 20 ms. Always read a tool's definitions before comparing its numbers with another's.

**Goodput** comes from the DistServe paper (Zhong et al., 2024). Raw throughput rewards a server for finishing requests that users had already given up on. Goodput counts only requests that met the SLO, so pushing a server past its knee *reduces* goodput even while raw throughput holds steady. If you take one idea from today, take this one: **report goodput at a stated SLO, not raw tokens/s.**

> **Analogy.** This is the LLM version of what you already do for web services: p99 latency under a stated load, with an error budget. The twists are that one "request" has two latencies (TTFT and TPOT), and that the server's capacity depends on prompt and output *lengths*, not just request count.

### 2. Percentiles, not means

Latency distributions under load are skewed: most requests are fine and a few wait behind a queue. Report p50 (the typical user), p90 and p99 (the unlucky ones), and the number of requests behind each percentile. A p99 from 24 requests is really "the worst one or two", so the lab says how many requests were measured. For production decisions, run hundreds or thousands.

### 3. Closed loop vs open loop

- **Closed loop** (`concurrency = c`): $c$ virtual users each send a request, wait for it to finish, then immediately send the next. The load *adapts to the server*: if the server slows down, users send less. It's easy to run and good for finding peak throughput, but it can never show a queue growing without bound.
- **Open loop** (`rate = r`): requests arrive at random times, a **Poisson process** at $r$ per second, whether or not earlier ones have finished. That's how independent users behave. Above the server's capacity, the queue grows for as long as the test runs, and TTFT goes with it.

**Coordinated omission** is the name for the closed-loop blind spot: the slow server "coordinates" with the load generator to omit the requests that would have arrived during the stall. Use closed loops to find capacity, and open loops at fractions of that capacity to check your SLOs.

### 4. Shape the workload like your traffic

A serving benchmark is only as good as its workload:

- **Prompt and output lengths.** A 4,000-token retrieval-augmented generation (RAG) prompt with a 100-token answer stresses prefill and TTFT. A 50-token chat prompt with a 1,000-token answer stresses decode and KV capacity. Sample lengths from your logs.
- **Fixed output length for comparisons.** Models stop when they emit an end-of-sequence token, so two quantizations can produce different lengths for the same prompt. When you compare servers or settings, force the same output length (`ignore_eos` in llama.cpp and vLLM), and report it.
- **Prefix and prompt caching.** If the benchmark sends the same few prompts repeatedly, the server's prompt cache will make TTFT look better than it ever will in production. The lab falls into exactly this trap; you'll see it in the server's metrics.
- **Warm-up.** The first request pays for lazy initialization (memory mapping, graph capture, kernel selection). Send a few and discard them.
- **Same hardware, same everything.** Change one variable at a time.

### 5. The tools to use in production

Writing your own client teaches you what the numbers mean. For real benchmarks, use a maintained tool so your colleagues can reproduce and trust your numbers. As of December 2026:

- **`vllm bench serve`** (part of vLLM 0.35). Works against any OpenAI-compatible server. Key flags: `--backend` (default `openai`), `--base-url`, `--endpoint` (default `/v1/completions`), `--max-concurrency`, `--request-rate` with `--burstiness` (1.0 = Poisson), `--dataset-name` (for example `random` with `--random-input-len` and `--random-output-len`), `--num-prompts`, `--percentile-metrics`, `--metric-percentiles`, and `--goodput ttft:<ms> tpot:<ms> e2el:<ms>`. `vllm bench sweep serve` automates parameter sweeps and resets server caches between runs.
- **AIPerf** (`pip install aiperf`, from the NVIDIA Dynamo project; version 0.15.0). It replaces GenAI-Perf. For example:

  ```bash
  aiperf profile -m Qwen/Qwen3-0.6B --endpoint-type chat --streaming \
    --url localhost:8000 --concurrency 8 --request-count 200 \
    --goodput "time_to_first_token:1000 inter_token_latency:100"
  ```

- **GuideLLM** (`pip install guidellm`, from the vLLM project; version 0.9.0). Sweeps from synchronous to maximum throughput automatically and reports where SLOs break: `guidellm run --backend kind=openai_http,target=http://localhost:8000 --profile kind=sweep --data kind=synthetic_text,prompt_tokens=256,output_tokens=128`. Profiles are `synchronous`, `concurrent`, `users`, `throughput`, `constant`, `poisson` and `sweep`. vLLM's own benchmarking docs recommend GuideLLM for production servers.

All three report TTFT, ITL, TPOT, throughput and goodput (or SLO attainment), with percentiles. GPU servers also need GPU-side telemetry, such as the Data Center GPU Manager (DCGM) exporter's utilization and memory-bandwidth counters, to explain *why* a number is what it is (Week 23).

## Build (60 min)

The reference solution is [`labs/week_22/day_109_benchmarking.py`](../../../labs/week_22/day_109_benchmarking.py). The client is [`labs/week_22/bench_client.py`](../../../labs/week_22/bench_client.py), tested in [`labs/week_22/test_bench_client.py`](../../../labs/week_22/test_bench_client.py). It needs the Q4_K_M GGUF from Day 104 and takes about 3–5 minutes on a laptop CPU.

```bash
uv run python labs/week_22/day_109_benchmarking.py
QUICK=1 uv run python labs/week_22/day_109_benchmarking.py   # fewer requests
GGUF_NAME=triage-merged uv run python labs/week_22/day_109_benchmarking.py   # your Month 5 model
```

The reference numbers are from a shared 16-core laptop with 4 threads for the server. **Your numbers will differ**; the *shapes* of the curves are what matter.

### Step 1 — The streaming client (20 min)

Write `stream_chat`: one `POST /v1/chat/completions` with `"stream": true` and `"stream_options": {"include_usage": true}`, timed chunk by chunk.

```python
t0 = time.perf_counter()
async with client.stream("POST", "/v1/chat/completions", json=body) as resp:
    async for line in resp.aiter_lines():
        if not line.startswith("data: "):
            continue  # blank keep-alive lines between server-sent events
        data = line[len("data: "):]
        if data.strip() == "[DONE]":
            break
        chunk = json.loads(data)
        if chunk.get("usage"):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            if (choice.get("delta") or {}).get("content"):
                stamps.append(time.perf_counter())
```

Three details matter:

- Timestamp only chunks that carry **content**. The first chunk is often just `{"role": "assistant"}`, and timing that would make TTFT look too good.
- Take the output-token count from the final `usage` chunk, not from the number of chunks: a chunk may carry several tokens.
- Count HTTP errors and timeouts as failed requests. Don't raise, and don't drop them: a benchmark that silently discards failures reports the latency of the survivors.

Then `run_benchmark` sends $N$ requests either closed-loop (an `asyncio.Semaphore(concurrency)`) or open-loop (sleep `random.expovariate(rate)` between arrivals, the gaps of a Poisson process), and `summarize` computes percentiles and goodput.

Run the tests:

```bash
uv run pytest -q labs/week_22/test_bench_client.py
```

They run the client against a mock streaming server with known delays (so TTFT and ITL must come out at the injected values), check that HTTP errors are counted rather than raised, that `percentile` matches NumPy's definition, and that goodput counts only requests meeting *every* SLO.

### Step 2 — Closed loop, one slot vs eight (15 min)

The workload: 24 "summarise this GitHub issue" chat prompts (mean 75.7 prompt tokens), exactly 64 output tokens each (`ignore_eos: true`, temperature 0), at concurrency 1, 2, 4 and 8. The SLO: TTFT ≤ 1 s and TPOT ≤ 100 ms (at least 10 tokens/s, faster than people read).

First with `-np 1`, a server that decodes one request at a time:

| conc | req/s | out tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | ITL p99 ms | E2E p50 ms | SLO met | goodput req/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.728 | 46.6 | 249.2 | 417.9 | 17.9 | 41.7 | 1390.4 | 100% | 0.728 |
| 2 | 0.921 | 58.9 | 1157.5 | 1553.1 | 16.2 | 36.5 | 2169.4 | 16.7% | 0.153 |
| 4 | 1.097 | 70.2 | 2753.9 | 3061.4 | 13.8 | 22.5 | 3605.6 | 8.3% | 0.091 |
| 8 | 0.870 | 55.7 | 7690.6 | 9654.9 | 16.9 | 50.5 | 8848.1 | 4.2% | 0.036 |

Then `-np 8`, continuous batching with up to eight requests per step:

| conc | req/s | out tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | ITL p99 ms | E2E p50 ms | SLO met | goodput req/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.911 | 58.3 | 211.4 | 296.2 | 14.2 | 28.1 | 1107.1 | 100% | 0.911 |
| 2 | 1.020 | 65.3 | 157.7 | 383.8 | 24.9 | 96.2 | 1829.4 | 100% | 1.020 |
| 4 | 1.745 | 111.7 | 202.2 | 388.0 | 35.3 | 55.0 | 2420.2 | 100% | 1.745 |
| 8 | 2.612 | 167.2 | 165.3 | 181.5 | 46.9 | 84.9 | 3029.4 | 100% | 2.612 |

Read them side by side:

- **One slot: TPOT stays flat, TTFT explodes.** Each request decodes alone at about 15–18 ms per token, but every extra user waits in a queue. At concurrency 8 the median user waits 7.7 s for the first token. Throughput barely moves (one decode stream is all the server does), so goodput collapses to almost nothing. The TTFTs at concurrency 8 in the raw JSON read like a queue: 0.04, 1.12, 2.28, 3.27, 4.37 … 9.7 s.
- **Eight slots: TTFT stays flat, TPOT rises.** New requests join the running batch at the next step, so TTFT stays around 160–210 ms at every level. Each decode step now serves more sequences, so it takes longer: TPOT rises from 14 to 47 ms. That's the **latency cost of batching**, and it's the right trade: total output rises from 58 to 167 tokens/s (2.9×), and every request still meets the SLO.
- **The server's own counters confirm it.** `/metrics` after each sweep shows `llamacpp:n_decode_total` = 6,272 for one slot (one decode call per generated token) and 3,013 for eight slots (6,272 tokens in 3,013 calls: about 2.1 sequences per step on average across the whole sweep, including the concurrency-1 runs).
- **Ignore the c=1 differences** between the two tables (46.6 vs 58.3 tokens/s). Both are the same single-stream workload; the difference is noise from other jobs on the shared machine.

On a GPU the same shapes appear with bigger numbers: batching is even more effective because a GPU has far more spare compute per byte of memory bandwidth, so TPOT rises much more slowly with batch size.

### Step 3 — Open loop and goodput (15 min)

Now the realistic test: Poisson arrivals at 25%, 50%, 75%, 100% and 150% of the peak closed-loop request rate (2.612 req/s), against `-np 8`:

| rate (req/s) | req/s | out tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | ITL p99 ms | E2E p50 ms | SLO met | goodput req/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.65 | 0.522 | 33.4 | 187.2 | 602.9 | 12.5 | 24.0 | 967.8 | 100% | 0.522 |
| 1.31 | 1.032 | 66.0 | 50.6 | 196.8 | 19.3 | 31.2 | 1318.5 | 100% | 1.032 |
| 1.96 | 1.520 | 97.3 | 47.0 | 225.6 | 33.0 | 121.9 | 2130.3 | 100% | 1.520 |
| 2.61 | 1.873 | 119.9 | 69.0 | 580.8 | 46.3 | 70.1 | 3010.3 | 100% | 1.873 |
| 3.92 | 1.675 | 107.2 | 3169.7 | 5213.5 | 68.7 | 184.0 | 7418.0 | 37.5% | 0.628 |

- **Below capacity, everything meets the SLO** and achieved throughput tracks the offered rate. (It's a little lower than the target rate because 24 random arrivals is a short sample, and the run includes the tail while the last requests finish.)
- **Above capacity, goodput collapses.** At 150% of peak, raw throughput still reads 1.675 req/s, but only 37.5% of requests met the SLO, so goodput is 0.628 req/s: lower than at 25% load. The median user waited 3.2 s for a first token. A dashboard showing tokens/s would say the server is fine.
- **Open-loop TTFT at moderate load (about 50 ms) is lower than closed-loop TTFT (160–210 ms).** In the closed loop, users fire their next request the instant the previous one finishes, so new prefills keep colliding with each other and with the running batch. Poisson arrivals spread out, and most requests find the server between prefills. This is one reason closed-loop numbers mislead in both directions.

The capacity you'd write in a design document isn't "2.6 req/s". It's something like "≈2 req/s of this workload per replica at TTFT p99 ≤ 1 s and TPOT p99 ≤ 100 ms, with 25% headroom". Week 23 turns that into an autoscaling target.

### Step 4 — Find the benchmark's own bug (5 min)

Look at the prompt counters the script saved from `/metrics` after the eight-slot sweep:

```text
llamacpp:prompt_tokens_total 1516
llamacpp:prompt_tokens_cached_total 5914
```

The sweep cycles through the same 24 prompts at every concurrency level, so after the first level llama-server's prompt cache already holds most of them. Only 20% of prompt tokens were actually prefilled. Real users rarely send byte-identical prompts (but they *do* share system prompts, which is why prefix caching matters). vLLM's benchmark docs carry the same warning: repeated `vllm bench serve` runs reuse prefix-cached prompts and inflate throughput, so vary `--seed`, restart the server, or use `vllm bench sweep serve`.

TTFT in this lab is therefore optimistic. With 76-token prompts on this model the effect is small (prefill takes milliseconds); with 4,000-token RAG prompts it would dominate. Fix it in the stretch goals, and check your server's cache counters in every benchmark you run.

### Step 5 — Write down the method (5 min)

In `ml-lab/reports/week-22-benchmark.md`, record what someone needs to reproduce your numbers: model and quantization, server and version, flags (`-np`, `-c`, threads), hardware and what else was running, prompt and output length distributions, `ignore_eos`, warm-up, number of requests per level, closed or open loop, SLO, and the cache counters. A benchmark without its method is an anecdote.

## Reflect (15 min)

### Check your understanding

1. A vendor's slide says their server does "5,000 tokens/s". What four questions do you ask before you believe it's relevant to you?
2. Why can TPOT p50 look fine while users complain that the stream "freezes"? Which metric would show it?
3. In the one-slot run, why does throughput stay flat while TTFT grows almost linearly with concurrency?
4. Goodput was 1.873 req/s at 100% offered load but 0.628 req/s at 150%, while raw throughput barely changed (1.873 vs 1.675). Explain why. What happens to goodput if you leave the overload running for an hour?
5. Why does a closed-loop benchmark hide overload? Give the name of the effect.
6. Your benchmark reuses 24 prompts and shows TTFT p99 of 200 ms. Production shows 900 ms. Name two likely causes from today.
7. You need to compare a Q4_K_M and a Q8_0 build of your model on throughput. Why must you set `ignore_eos`?

<details>
<summary>Answers</summary>

1. Which model and quantization, on what hardware? At what prompt and output lengths? At what concurrency or arrival rate, and what were TTFT and TPOT at that load? Is it output tokens or input + output? (And: what's the goodput at *my* SLO?)
2. TPOT is a per-request average, so one 500 ms stall among 64 tokens barely moves it. ITL p99 (or max ITL per request) shows the stall. Stalls usually come from other requests' prefills sharing the step; chunked prefill (Day 107) is the fix.
3. With one slot the server decodes one request at a time, so its output rate is fixed. Extra users just wait in the queue: the $k$-th user waits for about $k-1$ full generations before its prefill starts.
4. Beyond capacity, the queue grows, so an increasing share of requests miss the TTFT SLO; requests that do complete still count in raw throughput, but not in goodput. In an hour-long open-loop overload, the queue grows without bound and goodput tends to zero, while raw throughput stays at the server's capacity. (The lab's 24-request run is too short to show the full collapse.)
5. Each virtual user waits for its previous response before sending the next request, so when the server slows down the load generator slows with it and never sends the requests that would have piled up. This is coordinated omission.
6. Prompt-cache hits in the benchmark (identical prompts), and unrealistic lengths (production prompts are longer, so prefill takes longer). Others: closed-loop load hiding queueing at production arrival rates; a warm server in the benchmark vs cold starts in production; a different concurrency mix.
7. The two quantizations can stop at different points for the same prompt, so they generate different numbers of tokens, and throughput and E2E latency become incomparable. Forcing a fixed output length removes that variable.

</details>

### Journal prompt

Write the SLO you'd set for your Month 5 triage model as a product. It answers with one label, not a stream, so which of today's metrics matter and which don't? Then do the same for a chat assistant built on the same model. How would you benchmark each?

### Study with NotebookLM

Add to your **Week 22** notebook: this session file, the [DistServe paper](https://arxiv.org/abs/2401.09670) (for goodput), vLLM's [benchmark CLI docs](https://docs.vllm.ai/en/latest/benchmarking/cli/), and the [AIPerf goodput tutorial](https://github.com/ai-dynamo/aiperf/blob/main/docs/tutorials/goodput.md).

Prompts:

- "Give me five benchmark result tables with a hidden flaw each (cache hits, closed loop, mixed lengths, no warm-up, wrong metric) and ask me to find it."
- "Explain goodput and why DistServe argues for optimizing it, with an example where raw throughput and goodput rank two systems differently."
- "Quiz me on which metric (TTFT, TPOT, ITL, E2E, throughput) each of ten user complaints maps to."

## Stretch goals (optional)

1. **Fix the cache trap.** Add `"cache_prompt": false` to `EXTRA` (llama-server's per-request switch), or prefix each prompt with a unique request id. Re-run and compare TTFT and the `prompt_tokens_cached_total` counter.
2. **Long prompts.** Replace the prompts with ~1,500-token documents and repeat the eight-slot sweep. How do TTFT and ITL p99 change? Try `-ub` / `-b` (llama-server's batch sizes) to trade TTFT for ITL.
3. **A real tool.** Run `vllm bench serve --backend openai-chat --base-url http://127.0.0.1:<port> --endpoint /v1/chat/completions --dataset-name random --random-input-len 128 --random-output-len 64 --num-prompts 100 --max-concurrency 8 --goodput ttft:1000 tpot:100` against llama-server (install vLLM or run its image), and compare its numbers with your client's.
4. **Longer overload.** Run the 150% open-loop level with 200 requests and plot TTFT against arrival time. Is the queue growing linearly?

## Further reading

- Zhong et al., [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670) (OSDI 2024).
- vLLM, [Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/): `vllm bench serve` and its metric definitions.
- NVIDIA Dynamo, [AIPerf](https://github.com/ai-dynamo/aiperf) and its [goodput tutorial](https://github.com/ai-dynamo/aiperf/blob/main/docs/tutorials/goodput.md).
- vLLM project, [GuideLLM](https://github.com/vllm-project/guidellm).
- Gil Tene, [How NOT to Measure Latency](https://www.youtube.com/watch?v=lJ8ydIuPFeU) (talk): coordinated omission and percentiles.

## New terms

time to first token (TTFT), time per output token (TPOT), inter-token latency (ITL), end-to-end latency (E2E), request throughput, output-token throughput, goodput, SLO attainment, closed-loop load, open-loop load, Poisson arrivals, coordinated omission, `ignore_eos`, prompt-cache hit (benchmark trap), `vllm bench serve`, AIPerf, GuideLLM
