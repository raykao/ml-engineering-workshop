# Day 106 — `llama-server` and Ollama: OpenAI-compatible APIs, Modelfiles, CPU, Apple Silicon and edge

> **Month 6 · Week 22 · Session 106 of 120** · ~2 hours
> **Prerequisites:** Day 104 (your Q4_K_M GGUF), Day 103 (the chat template is stored in the GGUF), Day 73 (prefill, decode and the KV cache), Month 3 (serving a model behind an HTTP API)
> **You will leave with:** one GGUF served by two different OpenAI-compatible servers on your laptop, the same Python client code talking to both, a Modelfile for your model, and a clear picture of what "OpenAI-compatible" does and doesn't guarantee

## Learning objectives

- **Run** `llama-server` with the flags that matter in production (slots, context, aliases, metrics, API keys), and call it with the official `openai` Python client, including streaming and JSON-schema-constrained output.
- **Explain** how `llama-server` divides its context into slots and why `-c` is a total, not a per-request limit.
- **Package** a GGUF for Ollama with a Modelfile, and explain how its Go chat template differs from the Jinja template in the GGUF.
- **Verify** that two servers render the same prompt by comparing token counts, and catch a template bug that way.
- **Describe** what's different about serving on Apple Silicon and edge devices, and estimate whether a model will run usefully on one.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions on GGUF metadata and decode speed |
| 0:10–0:45 | Learn | What a model server does; `llama-server`; "OpenAI-compatible"; structured output; Ollama and Modelfiles; Apple Silicon and edge |
| 0:45–1:45 | Build | Serve the Day 104 GGUF with `llama-server`, then with Ollama in a container; compare |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Where does a GGUF file keep its chat template, and what language is it written in?
2. Your Q4_K_M file is 100 MiB. Roughly how many tokens per second would batch-size-1 decode reach on a device with 20 GB/s of memory bandwidth, ignoring overheads?
3. In Month 3 you served a scikit-learn model behind FastAPI. Name two things an LLM server must do that that service didn't.
4. What's the difference between a model's context window and the KV cache?

<details>
<summary>Answers</summary>

1. In the metadata key `tokenizer.chat_template`, as a Jinja2 template (the same one `transformers`' `apply_chat_template` uses).
2. About $20{,}000 / 105 \approx 190$ tokens/s as a ceiling. Day 104 showed that fixed per-token costs make tiny models fall well short of it.
3. Any two of: render a chat template into a prompt and tokenize it; generate many tokens per request in a loop and stream them back; keep a KV cache per request and manage its memory; batch many concurrent requests' decode steps together; stop on stop sequences; constrain output to a grammar or schema.
4. The context window is the maximum number of tokens (prompt + output) one sequence can attend over, fixed by training and the RoPE configuration. The KV cache is the memory a server allocates to hold the keys and values for the tokens it's currently processing. A server's cache can be smaller than one full window per request, and usually is.

</details>

## Learn (35 min)

### 1. What an LLM server does

Every LLM server, from `llama-server` on a Raspberry Pi to vLLM on a rack of GPUs, does the same five things:

1. **Render** the conversation (`messages`) into one string with the model's chat template, and tokenize it.
2. **Schedule** the request into a **slot** (a sequence position in the running batch), allocate KV-cache memory for it, and run **prefill** over the prompt.
3. **Decode** one token per step, for this request and every other active request together in one batch: this is **continuous batching**, which Day 107 covers in detail.
4. **Sample** each token (greedy, temperature, top-p, …), optionally restricted by a **grammar**, and check stop conditions.
5. **Stream** tokens back (Server-Sent Events) and report usage (prompt and completion tokens).

The differences between servers are in steps 2 and 3: how memory is managed, how many requests run together, how prefill and decode are interleaved, and which hardware the kernels are good on.

### 2. `llama-server`

`llama-server` is llama.cpp's HTTP server: one C++ binary, one model (or a "router" over a directory of models), an OpenAI-compatible API, a web UI, and Prometheus metrics. Flags that matter, from build `b13526` (check `llama-server --help`, they change):

| Flag | Meaning |
| --- | --- |
| `-m FILE` | The GGUF to serve (or `-hf user/repo:Q4_K_M` to download from Hugging Face) |
| `--host`, `--port` | Bind address and port. The default port is 9931 in this build (older builds used 8080), so always set it explicitly |
| `-c N` | Total KV-cache size in tokens. `0` (the default) takes the model's trained context |
| `-np N` | Number of **slots**, the maximum number of requests decoded at once. Default `-1` = auto |
| `-kvu` / `--kv-unified` | One shared KV pool for all slots instead of `-c / -np` tokens each. On by default when `-np` is auto |
| `-cb` | Continuous batching (on by default) |
| `-a NAME` / `--alias` | The model id clients send and `/v1/models` reports |
| `--api-key KEY` / `--api-key-file` | Require `Authorization: Bearer KEY` |
| `--metrics` | Enable the Prometheus `/metrics` endpoint (off by default) |
| `--jinja` | Use the GGUF's Jinja chat template (on by default) |
| `--cache-reuse N` | Reuse cached prompt prefixes across requests by shifting the KV cache |
| `-t N`, `-ngl N` | CPU threads; layers to offload to the GPU |
| `--lora FILE` | Load a LoRA adapter (switchable at runtime through `/lora-adapters`) |
| `--models-dir DIR` | **Router mode**: serve every model in a directory, loading on demand |

**Slots and context.** With `-c 4096 -np 4` and no unified KV cache, each slot gets $4096 / 4 = 1024$ tokens. A request whose prompt plus output exceeds 1,024 tokens fails or is truncated even though "the server has 4K context". This is the most common `llama-server` misconfiguration. Either size `-c` as `slots × longest request`, or use `--kv-unified` so slots draw from one pool (with `--kv-unified-preempt`, the default, a request is paused and recomputed later if the pool runs out).

**Endpoints.** OpenAI-style: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`. Anthropic-style: `/v1/messages`. Native: `/completion`, `/tokenize`, `/detokenize`, `/apply-template` (returns the rendered prompt; very useful for debugging templates), `/health`, `/props` (server settings), `/slots` (per-slot state) and `/metrics`.

> **Infra analogy.** A slot is a worker in a fixed-size worker pool, and `-c` is the pool's memory limit, divided among workers like a container's memory limit shared by its processes. **Where it breaks:** a web worker's memory use is roughly constant per request. A slot's KV cache grows with every token generated, so a request that fits when it starts can run out of room halfway through its answer.

### 3. What "OpenAI-compatible" guarantees

It means the request and response **shapes** match OpenAI's Chat Completions API, so the `openai` client, LangChain, and most tools work if you change `base_url`. It doesn't mean:

- **The same behaviour.** Unsupported parameters may be ignored silently. Defaults differ (temperature, maximum tokens, stop sequences).
- **The same prompt.** Each server renders `messages` with *its* copy of the chat template. If two servers' templates differ, so do their prompts and outputs. You'll catch exactly this in the Build.
- **The same `model` semantics.** `llama-server` mostly ignores the `model` field (it serves what it loaded, unless in router mode). Ollama and vLLM route on it.
- **The same tokens.** `usage.prompt_tokens` is computed by each server's tokenizer and template.

> **In production.** Write a small conformance test, like the `exercise()` function in today's lab, and run it against every server you deploy: list models, chat, stream, structured output, and check the token counts against a known-good reference. It's the LLM equivalent of a contract test.

### 4. Structured output: grammars constrain structure, not meaning

`response_format: {"type": "json_schema", "json_schema": {...}}` makes `llama-server` convert the schema to a **GBNF grammar** (llama.cpp's grammar format) and mask, at every decode step, any token that would break the grammar. The output is guaranteed to *parse*. It isn't guaranteed to *validate*: llama.cpp's grammar README says unsupported schema features "are skipped silently", and that `minimum`/`maximum` are only enforced for `"type": "integer"`, not `number`. You'll watch a model answer `"confidence": 1000000000000000` to a schema that says `"maximum": 1`. **Always validate structured output with a real JSON Schema validator**, then retry or reject.

### 5. Ollama and Modelfiles

**Ollama** is a Go server and CLI that wraps an inference engine (llama.cpp's server as a runner process, and on Apple Silicon also an MLX backend) with a Docker-like model workflow: `ollama pull`, `ollama run`, `ollama create`, `ollama push`, a content-addressed blob store and a registry at ollama.com. As of December 2026 the current release is v0.40.25.

A **Modelfile** is to a model what a Dockerfile is to an image. Its instructions are `FROM` (required: a GGUF, a safetensors directory or an existing model), `PARAMETER`, `TEMPLATE`, `SYSTEM`, `MESSAGE`, `LICENSE`, `REQUIRES` and `CAPABILITY`. Ollama doesn't quantize GGUF files on import; you bring them already quantized (Day 104).

```text
FROM /models/smollm2-135m-instruct-Q4_K_M.gguf
TEMPLATE """{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
"""
SYSTEM """You are a helpful AI assistant named SmolLM, trained by Hugging Face"""
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0
PARAMETER num_ctx 4096
```

`TEMPLATE` is a **Go `text/template`**, not Jinja. When you import a GGUF, Ollama tries to match its Jinja template to a known Go one; for a fine-tune with a custom template, write it yourself and **check it** (Build step 4 shows how).

Useful server settings (environment variables): `OLLAMA_HOST` (bind address), `OLLAMA_CONTEXT_LENGTH` (default context, 4,096), `OLLAMA_NUM_PARALLEL` (parallel requests per model: 1 by default on most backends), `OLLAMA_MAX_LOADED_MODELS`, `OLLAMA_KEEP_ALIVE` (how long an idle model stays in memory, 5 minutes by default), `OLLAMA_MAX_QUEUE`, `OLLAMA_FLASH_ATTENTION` and `OLLAMA_KV_CACHE_TYPE`. The OpenAI-compatible API is at `/v1`; the native API is `/api/chat`, `/api/generate`, `/api/ps` and friends.

**When to use which.** Ollama is the best developer experience for running many models on one machine: pull by name, models load and unload on demand. `llama-server` gives you every llama.cpp knob, one process per model, and nothing hidden, which is what you want in a container on Kubernetes (Day 113). Neither is built for high-concurrency GPU serving; that's vLLM and SGLang.

### 6. Apple Silicon and the edge

Decode speed is memory bandwidth ÷ model bytes (Day 104), so the device's **memory bandwidth** and **capacity** decide what you can run:

| Device (as of December 2026) | Memory | Bandwidth | 8B at Q4_K_M (~4.9 GB): decode ceiling |
| --- | --- | --- | --- |
| Raspberry Pi 5 | 8–16 GB LPDDR4X | ~17 GB/s | ~3 tokens/s |
| Typical x86 laptop, dual-channel DDR5 | 16–64 GB | ~60–90 GB/s | ~12–18 tokens/s |
| MacBook Pro, M5 Pro | up to 64 GB unified | 307 GB/s | ~60 tokens/s |
| MacBook Pro, M5 Max (40-core GPU) | up to 128 GB unified | 614 GB/s | ~125 tokens/s |
| NVIDIA H100 SXM (for comparison) | 80 GB HBM3 | 3.35 TB/s | ~680 tokens/s |

Apple Silicon has two things going for it. **Unified memory** means the GPU can use most of system RAM, so a 128 GB laptop can hold a 70B model at Q4 that wouldn't fit on any single consumer GPU. And its bandwidth is high for a laptop. llama.cpp's **Metal** backend is built by default on macOS. Apple's own **MLX** framework, with the `mlx-lm` package (`mlx_lm.convert --model <hf-id> -q`, `mlx_lm.generate`, `mlx_lm.server`), is often faster on the same hardware and uses its own quantized safetensors format rather than GGUF.

On the **edge** (phones, single-board computers, NVIDIA Jetson modules, industrial PCs), the constraints are memory, power and heat as much as speed: a device that throttles after two minutes of sustained decode has a lower *real* bandwidth than its spec sheet. The playbook is the one from this week: a small model (0.5–4B parameters), Q4 or lower with an imatrix calibrated on your domain, `llama.cpp` (it builds for Android, iOS and Arm Linux) or ONNX Runtime GenAI (Day 108), and a strict eval gate, because small quantized models lose quality fastest.

> **In production.** For the edge, the GGUF *is* the release artifact. Ship it with a checksum and signature (Day 114), the eval report from Day 105, and the exact llama.cpp build it was tested with. Devices in the field update slowly; you'll be supporting old runtimes against new files.

## Build (60 min)

The reference solution is [`labs/week_22/day_106_llama_server_ollama.py`](../../../labs/week_22/day_106_llama_server_ollama.py). It needs Day 104's Q4_K_M file and, for part 2, Docker. It runs in 1–2 minutes (plus a one-time ~1 GB pull of the `ollama/ollama` image):

```bash
uv run python labs/week_22/day_106_llama_server_ollama.py
SKIP_OLLAMA=1 uv run python labs/week_22/day_106_llama_server_ollama.py    # llama-server only
GGUF_NAME=my-triage-model uv run python ...                                  # your Month 5 model
```

### Step 1 — Start `llama-server` (10 min)

The lab's `llama_server()` context manager (in [`labs/week_21/llamacpp.py`](../../../labs/week_21/llamacpp.py)) starts the server on a free port in 18600–18699, waits for `/health`, yields the base URL and always stops the process. The command it runs:

```bash
llama-server -m smollm2-135m-instruct-Q4_K_M.gguf --host 127.0.0.1 --port 18600 \
    -c 4096 -np 4 -t 4 --metrics --alias smollm2-q4km
```

Then the server's own view of itself:

```text
/props: {'total_slots': 4, 'build_info': 'b13526-d2413cefa'}
chat template starts: '{% for message in messages %}{% if loop.first and messages[0'
/slots: 4 slots, n_ctx per slot = 1024
```

**What just happened?** `/props` confirms the build and that the chat template came from the GGUF (it's SmolLM2's ChatML template). `/slots` confirms section 2's arithmetic: `-c 4096` split across four slots is 1,024 tokens each. Bind to `127.0.0.1` on a laptop; in a pod you'll bind `0.0.0.0` and put authentication in front (Day 114).

### Step 2 — One client, every feature (20 min)

Write `exercise(client, model)` so it works against *any* OpenAI-compatible server. It lists models, makes a chat call, streams the same call (timing the first token), and asks for JSON matching a schema, which it validates with `jsonschema`.

```python
client = OpenAI(base_url=f"{base}/v1", api_key="not-needed-locally")
r = client.chat.completions.create(model="smollm2-q4km", messages=QUESTION, temperature=0, max_tokens=40)
```

Output against `llama-server`:

```json
{
  "models": ["smollm2-q4km"],
  "chat": {
    "text": "The capital of France is Paris, a city steeped in history and culture.",
    "finish_reason": "stop",
    "usage": {"completion_tokens": 16, "prompt_tokens": 42},
    "seconds": 0.983
  },
  "stream": {"chunks": 15, "ttft_ms": 325.2, "total_ms": 693.5, "same_text_as_non_streaming": true},
  "json_schema": {
    "raw": "{\n  \"label\": \"bug\",\n  \"confidence\": 1000000000000000\n}",
    "valid": false,
    "error": "1000000000000000 is greater than the maximum of 1"
  }
}
```

**What just happened?**

- **42 prompt tokens for an 11-word question.** The template added SmolLM2's default system prompt ("You are a helpful AI assistant named SmolLM…") and the ChatML markers. Remember the number 42: it's your fingerprint for "this server rendered the prompt correctly".
- **Streaming produced the same text** at temperature 0, in 15 chunks (one per token, minus the final stop token). Time to first token (TTFT) was 325 ms and the whole answer 694 ms on a busy CPU. Day 109 measures these properly, over many requests.
- **The JSON parsed, but it's wrong.** The label is one of the four allowed values (the grammar enforced the `enum`), but `confidence` is $10^{15}$ against a `maximum` of 1. As section 4 explained, `llama-server`'s grammar doesn't enforce `maximum` for numbers. Without the `jsonschema.validate` call, this would have flowed into your application. A 135M model is especially prone to this, but larger models do it too.

Finally, the lab reads `/metrics`:

```text
llamacpp:prompt_tokens_total 84
llamacpp:tokens_predicted_total 74
llamacpp:n_decode_total 74
llamacpp:requests_processing 0
```

These are the counters you'll scrape with Prometheus on Day 113. `requests_processing` (and its sibling `requests_deferred`) is the queue-depth signal you'll autoscale on.

### Step 3 — The same GGUF in Ollama (15 min)

The lab runs the official image as container `mlw-m06-ollama`, mounts Day 104's output directory read-only at `/models`, and builds the model from the Modelfile in section 5:

```bash
docker run -d --name mlw-m06-ollama -p 127.0.0.1:18650:11434 \
    -v "$PWD/labs/week_21/output:/models:ro" -v "$PWD/labs/week_22/output/Modelfile:/Modelfile:ro" \
    ollama/ollama:0.40.25
docker exec mlw-m06-ollama ollama create smollm2-q4km -f /Modelfile
docker exec mlw-m06-ollama ollama list
```

```text
NAME                   ID              SIZE      MODIFIED
smollm2-q4km:latest    cbfc19187568    105 MB    Less than a second ago
```

Then it runs the *same* `exercise()` function against `http://127.0.0.1:18650/v1`:

```json
{
  "models": ["smollm2-q4km:latest"],
  "chat": {
    "text": "The capital of France is Paris, a city steeped in history and culture.",
    "usage": {"completion_tokens": 16, "prompt_tokens": 42},
    "seconds": 1.507
  },
  "stream": {"chunks": 15, "ttft_ms": 34.0, "total_ms": 402.0, "same_text_as_non_streaming": true},
  "json_schema": {"raw": "{\n  \"label\": \"bug\",\n  \"confidence\": 1000000000000000\n}", "valid": false}
}
/api/ps: smollm2-q4km:latest size=208 MiB ctx=4096
```

**What just happened?**

- **`ollama create` took 1.1 seconds.** It hashed the GGUF into its blob store (the 105 MB `SIZE`) and wrote a manifest that references the GGUF blob plus small blobs for the template, system prompt and parameters, exactly like image layers. `ollama push` would upload those blobs to a registry.
- **Same text, same 42 prompt tokens, same broken JSON.** The two servers render identical prompts, run the same engine family and use equivalent grammars. That's what you want to be able to say about any two deployments of one model.
- **TTFT was 34 ms instead of 325 ms.** Not because Ollama is faster: the streamed request repeated the previous request's prompt exactly, and Ollama reused the cached prompt, so it skipped prefill. One request proves nothing about speed; Day 110 compares the two under load.
- **`/api/ps` says 208 MiB loaded** for a 100 MiB file: the weights plus a 4,096-token KV cache (SmolLM2's 22.5 KiB per token × 4,096 ≈ 90 MiB, Day 107) plus compute buffers.

### Step 4 — Catch a template bug (10 min)

Change the Modelfile's `TEMPLATE` to the "obvious" version that renders the system prompt explicitly, then iterates over the messages:

```text
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
"""
```

Re-run with `SKIP_OLLAMA=` unset and look at `usage.prompt_tokens`. When the reference solution was being written, this version reported **63** prompt tokens instead of 42. Ollama passes the `SYSTEM` prompt inside `.Messages` as well as in `.System`, so this template renders it twice. The answer text happened to be identical for this question, so an output-only test wouldn't have caught it.

**What just happened?** You used token counts as a cheap, exact check that two servers built the same prompt. For your Month 5 model, a doubled or missing system prompt is a silent accuracy regression: the model was fine-tuned on one exact format. Compare against `transformers`: `len(tok.apply_chat_template(messages, add_generation_prompt=True))` should equal the server's `prompt_tokens`.

### Step 5 — Clean up (5 min)

The lab removes its container in a `finally` block. Check nothing is left running:

```bash
docker ps --filter name=mlw-m06
```

## Reflect (15 min)

### Check your understanding

1. You start `llama-server -c 8192 -np 8` and users report that answers are cut off after about a page. Why, and what are two fixes?
2. Your client sends `"model": "gpt-4o"` to `llama-server` and gets an answer. Is that a bug?
3. Why did the JSON-schema response pass the grammar but fail validation, and what should your application do about it?
4. Ollama's `TEMPLATE` and the GGUF's `tokenizer.chat_template` describe the same thing. Why can they disagree, and how do you detect it?
5. Which would you pick to run a 30B model at Q4 for a single developer: a 64 GB M5 Pro MacBook or a laptop with a 16 GB discrete GPU? Explain with bandwidth and capacity.
6. A colleague says "Ollama is 10× faster than `llama-server`; look at the TTFT." What do you tell them?

<details>
<summary>Answers</summary>

1. Each of the 8 slots gets $8192 / 8 = 1024$ tokens of KV cache, so prompt plus answer is capped at 1,024 tokens. Fixes: raise `-c` to slots × the longest request you support; use fewer slots; or enable `--kv-unified` so slots share one pool and a long request can use more than its share.
2. Not a bug in the server: `llama-server` serves whatever it loaded and mostly ignores `model` (except in router mode). It *is* a risk in your client: it means your code will "work" against the wrong server. Use `--alias` and check `/v1/models` in your conformance test.
3. The grammar enforces structure and some keywords (types, `enum`, required properties), but llama.cpp skips unsupported keywords silently, and `maximum` isn't enforced for numbers. Validate every response with a JSON Schema validator; on failure, retry (perhaps with the error in the prompt) or fall back.
4. Ollama converts or matches the Jinja template to a Go template when importing, or you write it by hand; nothing checks that the two produce the same string. Detect it by comparing `prompt_tokens` (or the rendered prompt) from both servers, and from `transformers`, for the same messages.
5. The 30B model at Q4 is about 18 GB: it fits in the Mac's 64 GB of unified memory but not in 16 GB of VRAM, so on the PC most layers would run on the CPU at DDR5 bandwidth (~60–90 GB/s). The Mac would decode at up to ~$307/18 \approx 17$ tokens/s. The Mac wins on capacity, and therefore on speed.
6. That one measurement was a prompt-cache hit: the request repeated the previous prompt, so Ollama skipped prefill. Measure many different requests, at several concurrency levels, with the same thread budget (Days 109–110).

</details>

### Journal prompt

"OpenAI-compatible" is becoming the HTTP of model serving. Write down what you'd put in a conformance test suite that every model server in your organization must pass before it goes behind your gateway: which endpoints, which parameters, which invariants (token counts, streaming equivalence, schema validation), and which differences you'd accept.

### Study with NotebookLM

Add to your **Week 22** notebook: this session file; the [`llama-server` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md); the [llama.cpp grammars README](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md); the [Ollama Modelfile reference](https://docs.ollama.com/modelfile); the [Ollama FAQ](https://docs.ollama.com/faq).

Prompts:

- "Quiz me on `llama-server` flags: give me a workload (users, prompt length, answer length) and ask me for `-c`, `-np` and whether to use `--kv-unified`."
- "Show me three Go chat templates for Ollama, one of them subtly wrong, and ask me to find the bug."
- "Give me five devices with their memory size and bandwidth, and quiz me on the largest model and quantization each can run at 10 tokens/s or more."

## Stretch goals (optional)

1. **API key.** Restart `llama-server` with `--api-key-file` and confirm that the `openai` client fails without the key and works with it. Where would you store the key in Kubernetes?
2. **Router mode.** Put the Q8_0 and Q4_K_M files in one directory, start `llama-server --models-dir` on it, and send requests to both by model name. Watch `/models` as they load.
3. **Template check.** Write `assert_same_prompt(server_url, tokenizer, messages)` that compares `/apply-template` (or `prompt_tokens`) with `transformers`' `apply_chat_template`, and add it to your `ml-lab` tests for your Month 5 model.
4. **On a Mac.** Install `mlx-lm`, run `mlx_lm.convert --model HuggingFaceTB/SmolLM2-135M-Instruct -q`, start `mlx_lm.server`, and point `exercise()` at it.

## Further reading

- llama.cpp, [`llama-server` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md): every flag and endpoint.
- llama.cpp, [GBNF grammars and JSON schema support](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md): what the schema converter does and doesn't enforce.
- Ollama, [Modelfile reference](https://docs.ollama.com/modelfile) and [FAQ](https://docs.ollama.com/faq): parameters, templates, concurrency settings.
- OpenAI, [Chat Completions API reference](https://platform.openai.com/docs/api-reference/chat): the contract everyone is "compatible" with.
- Apple, [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm).

## New terms

`llama-server`, slot (server), unified KV cache, OpenAI-compatible API, Server-Sent Events (SSE), GBNF grammar, structured output, Ollama, Modelfile, Go template (Ollama `TEMPLATE`), unified memory, Metal, MLX, edge inference
