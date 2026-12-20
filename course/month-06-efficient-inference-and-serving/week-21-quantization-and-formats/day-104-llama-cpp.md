# Day 104 — llama.cpp: build it, convert Hugging Face → GGUF, quantize, `llama-bench`, perplexity

> **Month 6 · Week 21 · Session 104 of 120** · ~2 hours
> **Prerequisites:** Day 103 (GGUF layout, k-quants, quant mixes, importance matrices), Day 102 (perplexity as a quality metric), Day 73 (prefill vs decode)
> **You will leave with:** your own GGUF files of SmolLM2-135M-Instruct (F16, Q8_0, Q4_K_M, and Q4_K_M calibrated with an importance matrix), made with a pinned llama.cpp release, plus measured speed and perplexity for each, and a script you can point at your Month 5 fine-tune

## Learning objectives

- **Build** llama.cpp from source with CMake for your hardware, or choose the matching prebuilt release, and explain why the version of the converter must match the version of the binaries.
- **Convert** a Hugging Face safetensors checkpoint to GGUF with `convert_hf_to_gguf.py`, and read the converter's log to check names, dtypes and metadata.
- **Quantize** with `llama-quantize` (Q8_0, Q4_K_M) and with an importance matrix from `llama-imatrix`, and read the size and fallback summary it prints.
- **Measure** speed with `llama-bench` (prompt processing vs token generation) and quality with `llama-perplexity`, and explain what each number does and doesn't tell you.
- **Explain** why token generation on a CPU is limited by memory bandwidth, and use that to predict which file is fastest.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions on GGUF, k-quants and perplexity |
| 0:10–0:45 | Learn | What llama.cpp is; building it; the converter; `llama-quantize`; `llama-imatrix`; `llama-bench`; `llama-perplexity` |
| 0:45–1:45 | Build | Get llama.cpp, convert, quantize, calibrate, benchmark, measure perplexity, read every log |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. A `Q4_K_M` GGUF of SmolLM2-135M came out at 6.17 bits per weight on Day 103, not 4.5. Why?
2. Perplexity is $\exp$ of what?
3. During decode (generating one token at a time), how many bytes of weights does the model read per token, roughly?
4. Your CI system builds a Go binary with `-tags` that enable optional features. What's the analogous decision when you build an inference engine?

<details>
<summary>Answers</summary>

1. The file is a *mix*: SmolLM2's 576- and 1,536-wide rows aren't multiples of 256, so many tensors fall back from `Q4_K` to `Q5_0` or from `Q6_K` to `Q8_0`. Some tensors are kept at higher precision on purpose (`attn_v`, `ffn_down`, the embedding/output), and norms stay F32.
2. The mean negative log-likelihood per token on held-out text: $\text{PPL} = \exp\left(-\frac{1}{N}\sum_i \log p(x_i \mid x_{<i})\right)$.
3. All of them, once per token (plus the KV cache). Batch size 1 decode is a sweep through every weight for a handful of multiply–adds each.
4. Which **backend** to compile in: CPU only, or CUDA, Metal, Vulkan, ROCm/HIP, SYCL and so on. That's set with CMake options such as `-DGGML_CUDA=ON`.

</details>

## Learn (35 min)

### 1. What llama.cpp is

**llama.cpp** (MIT-licensed, [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)) is a C/C++ inference engine for LLMs built on **ggml**, a small tensor library with hand-written kernels for every quantization type from Day 103. It started in March 2023 as "run LLaMA on a MacBook" and is now the engine underneath many local and edge tools, including Ollama (Day 106), LM Studio and the `llama-cpp-python` bindings.

It ships as a set of command-line tools that share one library (`libllama`). You'll use these this week:

| Tool | What it does |
| --- | --- |
| `convert_hf_to_gguf.py` | Python script: Hugging Face checkpoint → GGUF (F32, F16, BF16 or Q8_0) |
| `llama-quantize` | GGUF → smaller GGUF (any quant type or mix) |
| `llama-imatrix` | Computes an importance matrix from calibration text |
| `llama-cli` / `llama-completion` | Interactive chat / one-shot text completion |
| `llama-bench` | Speed: prompt processing and generation tokens per second |
| `llama-perplexity` | Quality: perplexity, KL divergence, HellaSwag-style multiple choice |
| `llama-server` | OpenAI-compatible HTTP server (Day 106) |

**Backends.** ggml has one **backend** per kind of hardware: CPU (with x86 AVX2/AVX-512/AMX and Arm NEON/SVE kernels), CUDA, Metal (Apple Silicon), Vulkan, HIP (AMD), SYCL (Intel), CANN (Huawei Ascend), OpenCL, and others. A layer can run on one backend and the next on another, which is how `-ngl` (number of GPU layers) offloads part of a model that doesn't fit in VRAM.

> **Infra analogy.** llama.cpp is to LLM inference what BusyBox is to Unix tools: one small, dependency-free codebase that runs on almost anything, from a Raspberry Pi to a GPU server. **Where it breaks:** BusyBox trades features for size. llama.cpp is feature-rich (a server, grammars, speculative decoding, multimodal) but optimized for one or a few concurrent users. On a GPU fleet serving thousands of users, vLLM or SGLang (Days 107–108) usually get far more tokens per second per GPU.

### 2. Building it

The official build is plain CMake. As of December 2026 ([docs/build.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)):

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout b13526                  # pin a release tag; llama.cpp releases several times a day
cmake -B build                       # CPU backend; Metal is on by default on macOS
cmake --build build --config Release -j 8
ls build/bin/                        # llama-server, llama-quantize, llama-bench, ...
```

Pick backends at configure time:

| Hardware | Configure flag | Notes |
| --- | --- | --- |
| NVIDIA | `-DGGML_CUDA=ON` | Needs the CUDA toolkit. Add `-DCMAKE_CUDA_ARCHITECTURES="86;89"` to build only for your GPUs (faster build) |
| Apple Silicon | (default on macOS) | `-DGGML_METAL=OFF` to disable |
| Any GPU with Vulkan | `-DGGML_VULKAN=ON` | Needs the Vulkan SDK |
| AMD | `-DGGML_HIP=ON -DGPU_TARGETS=gfx1030` | ROCm |
| CPU with a BLAS library | `-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS` | Speeds up prompt processing, not generation |

`GGML_NATIVE` (on by default) compiles for the CPU you're building on, using every instruction set it has. That's great on your laptop and wrong in a container image that runs on other machines: set `-DGGML_NATIVE=OFF` there.

**Prebuilt releases.** Every tag on GitHub has binaries: `llama-<tag>-bin-ubuntu-x64.tar.gz`, macOS arm64, Windows with CUDA or Vulkan, and so on. There are also container images (`ghcr.io/ggml-org/llama.cpp:server`, `:server-cuda`, `:full`). The Linux CPU archive solves the `GGML_NATIVE` problem in a neat way. Open it and you'll find one CPU backend per microarchitecture (`libggml-cpu-haswell.so`, `-skylakex.so`, `-icelake.so`, `-sapphirerapids.so`, `-zen4.so`, …). At start-up, llama.cpp loads the best one for the CPU it finds. The course labs use this archive, pinned to build `b13526`, because the course machine has no compiler. If you built your own, point the labs at it:

```bash
LLAMA_CPP_BIN=~/src/llama.cpp/build/bin LLAMA_CPP_SRC=~/src/llama.cpp uv run python labs/week_21/day_104_llama_cpp.py
```

> **In production.** Pin the tag in your Dockerfile, just like a base image digest. The GGUF format is stable, but tool flags change between builds: for example, the speculative-decoding flag `--draft-max` was replaced by `--spec-draft-n-max` (Day 108). A loose `latest` image will eventually break a deployment.

### 3. The converter: safetensors → GGUF

`convert_hf_to_gguf.py` lives at the top of the source tree. It:

1. Reads `config.json` and picks a model class by architecture (`LlamaForCausalLM`, `Qwen3ForCausalLM`, `Gemma3ForCausalLM`, … there are hundreds).
2. Streams each safetensors tensor, renames it to the GGUF convention (`model.layers.0.self_attn.q_proj.weight` → `blk.0.attn_q.weight`), applies any architecture-specific transforms (some architectures need Q/K weights permuted to match llama.cpp's RoPE layout), and casts it to the output type.
3. Writes the hyperparameters, the tokenizer (vocabulary, merges, special token ids) and the Jinja chat template into the metadata.

`--outtype` accepts `f32`, `f16`, `bf16`, `q8_0`, `tq1_0`, `tq2_0` or `auto` (the default: keep the checkpoint's 16-bit type). Convert to a 16-bit file once and quantize from that. Use `bf16` for models whose activations or weights exceed FP16's range of ±65,504 (Day 101). SmolLM2 is stored in BF16 and is fine in F16.

Two practical rules:

- **The converter and the binaries must come from the same build.** New architectures and metadata keys land in both at once. A converter that's newer than your binaries can write a file the binaries can't load.
- **Keep it out of your project's environment.** `requirements/requirements-convert_hf_to_gguf.txt` pins exact versions (in `b13526`: `torch==2.11.0`, `transformers==4.57.6`, `sentencepiece`, `gguf`). Installing that into your course venv would downgrade transformers. The lab runs the converter with the course venv plus a temporary `sentencepiece` overlay (`uv run --with sentencepiece`), which works for SmolLM2. For other architectures, use a separate virtual environment just for the converter.

The script also converts LoRA adapters (`convert_lora_to_gguf.py`) so llama.cpp can apply them at load time with `--lora`. For Month 5's model, though, merge the adapter first and convert the merged model: it's simpler and faster to serve.

### 4. `llama-quantize`

```text
llama-quantize [options] model-f16.gguf [model-quant.gguf] type [nthreads]
```

`type` is a file type such as `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`, `Q3_K_M`, `IQ4_XS` or `Q2_K`. Useful options in build `b13526` (run `llama-quantize --help`, they change):

| Option | Use |
| --- | --- |
| `--imatrix FILE` | Weight the rounding error by an importance matrix (section 5) |
| `--output-tensor-type`, `--token-embedding-type` | Override the type of the output head or the embedding |
| `--tensor-type attn_q=q8_0` | Override individual tensors by name pattern (repeatable) |
| `--pure` | Disable the mix: every tensor gets the same type |
| `--leave-output-tensor` | Don't quantize `output.weight` |
| `--allow-requantize` | Quantize an already-quantized file (avoid: errors compound) |
| `--dry-run` | Print the sizes without writing anything |
| `--target-bpw N`, `--target-size N` | Newer: let the tool choose per-tensor types to hit a size budget |

Always quantize from the 16-bit file, never from another quantized file.

### 5. `llama-imatrix`: calibrating with your traffic

`llama-imatrix -m model-f16.gguf -f calibration.txt -o imatrix.gguf -c 512 --chunks 32` runs the model over calibration text and records, for each linear layer, the mean of the squared input activations per input channel, $\mathbb{E}[x_j^2]$. That's the diagonal of GPTQ's Hessian from Day 102. `llama-quantize --imatrix` then chooses each block's scale to minimize *importance-weighted* rounding error.

The calibration text matters. Use text that looks like your production traffic (for Month 5's model: GitHub issues), never the text you'll evaluate on. The default output is now GGUF (`--output-format gguf|dat`). Inspect it with `llama-imatrix -m model.gguf --in-file imatrix.gguf --show-statistics`.

### 6. `llama-bench`: two numbers, two bottlenecks

`llama-bench -m model.gguf -p 256 -n 64 -t 4 -r 5` reports two tests:

- **`pp256`, prompt processing (prefill):** 256 prompt tokens in one batch. Each weight is loaded once and used 256 times, so this is **compute-bound**: it's limited by multiply–add throughput (SIMD width, AMX, GPU tensor cores).
- **`tg64`, text generation (decode):** 64 tokens, one at a time. Each token reads every weight once for one multiply–add each, so this is **memory-bandwidth-bound**: tokens per second ≈ effective memory bandwidth ÷ bytes read per token.

That second line is the single most useful equation of the month. A 7-billion-parameter model at Q4_K_M is about 4.4 GB. On a laptop with ~60 GB/s of usable DRAM bandwidth, the ceiling is about $60/4.4 \approx 14$ tokens/s. On an H100 with 3.35 TB/s it's about 760 tokens/s for one user. Quantization speeds up decode *because it shrinks the bytes*, not because 4-bit arithmetic is faster: the kernels unpack to 8- or 16-bit before multiplying.

Other useful options: comma lists sweep a parameter (`-t 1,2,4,8`, `-p 128,512`); `-pg 512,128` measures a combined prompt-then-generate run; `-d 4096` measures at a context depth (decode slows as the KV cache grows); `-ngl` sets GPU layers; `-fa on|off` toggles flash attention; `-o json|md|csv` picks the output format.

> **In production.** `llama-bench` measures the engine, not your service. It has no HTTP, no tokenization of chat templates, no concurrent users and no queueing. Use it to choose a file and a build. Use Day 109's client-side benchmark to choose a deployment.

### 7. `llama-perplexity`: quality in one number (and its limits)

`llama-perplexity -m model.gguf -f wiki.test.raw -c 512 --chunks 16` splits the text into 512-token windows and, in each, scores only the *second half* of the tokens, so every scored token has at least 256 tokens of context. It prints a running estimate per chunk and a final `PPL = X +/- Y`.

Use perplexity for **relative** comparisons: the same text, tokenizer, context and chunks, across quantizations of the same model. Don't compare perplexity across models with different tokenizers (the "per token" changes meaning). And remember Day 102's lesson: a small perplexity change can hide a large change on a narrow task. Day 105 adds task evals.

Two more modes worth knowing:

- **KL divergence.** `--kl-divergence-base logits.bin` (run on F16) saves the full output distributions; `--kl-divergence` on a quantized file compares against them token by token. It reports mean KL divergence and "same top token" percentage, which are more sensitive than perplexity. It's what the llama.cpp community uses to rank quant types.
- **Multiple choice.** `--hellaswag`, `--winogrande` and `--multiple-choice` score benchmark files by log-likelihood. Day 105 uses `--hellaswag` with a 40-question file.

## Build (60 min)

The reference solution is [`labs/week_21/day_104_llama_cpp.py`](../../../labs/week_21/day_104_llama_cpp.py). The helpers it calls are in [`labs/week_21/llamacpp.py`](../../../labs/week_21/llamacpp.py) and tested in [`labs/week_21/test_llamacpp.py`](../../../labs/week_21/test_llamacpp.py). It runs in about 5–10 minutes on a laptop CPU; the first run downloads the llama.cpp release (~40 MB), a shallow clone of the source at the same tag, and the model.

```bash
uv run python labs/week_21/day_104_llama_cpp.py
# your Month 5 model (merged, not the adapter):
MODEL_DIR=~/ml-lab/models/triage-merged uv run python labs/week_21/day_104_llama_cpp.py
```

The numbers below are from the reference run on a shared 16-core x86 laptop with 4 threads. **Your numbers will differ**, especially speed. Quality numbers (perplexity) should match to two or three decimal places on any CPU.

### Step 1 — Get llama.cpp (10 min)

Write `ensure_llama_cpp()` in `llamacpp.py`: download `llama-<tag>-bin-ubuntu-x64.tar.gz` from the release page into `~/.cache/ml-workshop/llama.cpp`, unpack it with `tarfile` (use `filter="data"`, which refuses absolute paths and `..` entries), and return the `bin` directory. Write `ensure_source()` to shallow-clone the matching tag: `git clone --depth 1 --branch b13526`. Make everything overridable by environment variable so a self-built copy works too.

```text
llama.cpp: version: 1.2.0-dev (build 13526, commit d2413cefa)
```

**What just happened?** You pinned both halves of the toolchain to one build. `test_release_binary_reports_pinned_build` checks that the binary really is the build you asked for. In a Dockerfile this is `ARG LLAMA_CPP_TAG=b13526` used by both the download and the clone.

If you're building from source instead, run section 2's commands, then `./build/bin/llama-cli --version`.

### Step 2 — Convert (10 min)

```bash
uv run --with sentencepiece python ~/.cache/ml-workshop/llama.cpp/src-b13526/convert_hf_to_gguf.py \
    <snapshot dir> --outfile labs/week_21/output/smollm2-135m-instruct-f16.gguf --outtype f16
```

The log (trimmed) is worth reading line by line:

```text
INFO:hf-to-gguf:Model architecture: LlamaForCausalLM
INFO:hf-to-gguf:token_embd.weight,           torch.bfloat16 --> F16, shape = {576, 49152}
INFO:hf-to-gguf:blk.0.attn_norm.weight,      torch.bfloat16 --> F32, shape = {576}
INFO:hf-to-gguf:blk.0.ffn_down.weight,       torch.bfloat16 --> F16, shape = {1536, 576}
INFO:hf-to-gguf:blk.0.attn_k.weight,         torch.bfloat16 --> F16, shape = {576, 192}
...
INFO:hf-to-gguf:gguf: context length = 8192
INFO:hf-to-gguf:gguf: head count = 9
INFO:hf-to-gguf:gguf: key-value head count = 3
WARNING:hf-to-gguf:Unknown RoPE type: default
INFO:hf-to-gguf:gguf: rope theta = 100000
INFO:gguf.vocab:Adding 48900 merge(s).
INFO:gguf.vocab:Setting special token type eos to 2
INFO:gguf.vocab:Setting chat_template to {% for message in messages %}...
INFO:gguf.gguf_writer:...smollm2-135m-instruct-f16.gguf: n_tensors = 272, total_size = 269.1M
```

**What just happened?**

- **Names and shapes changed convention.** `q_proj` became `attn_q`, and shapes are ggml order (`{in, out}`, Day 103), so `attn_k` is `{576, 192}`: 576 inputs, 3 KV heads × 64 dims out.
- **Norms are kept in F32** whatever `--outtype` says. They're tiny, and precision matters there.
- **There's no `output.weight`.** SmolLM2 ties its output head to the token embedding, so llama.cpp reuses `token_embd.weight` for both. That's one reason the embedding gets a high-precision type in quantized files.
- **The chat template travelled with the weights.** llama-server will use this exact Jinja template (Day 106). If you fine-tuned with a different template in Month 5, this is where a mismatch would silently hurt quality.
- **The warning is harmless here.** "Unknown RoPE type: default" means `config.json` has a `rope_type` the converter doesn't map, and it falls back to no RoPE scaling, which is correct for this model. Always read warnings, and check them against the model card.

The file is 258.3 MiB, and conversion took about 20 seconds.

### Step 3 — Quantize to Q8_0 and Q4_K_M (10 min)

```bash
llama-quantize smollm2-135m-instruct-f16.gguf smollm2-135m-instruct-Q4_K_M.gguf Q4_K_M 4
```

Write `parse_quantize_log()` to pull out the summary lines:

```text
Q8_0:   model size = 256.63 MiB (16.00 BPW), quant size = 136.40 MiB (8.51 BPW), 0 fallbacks
Q4_K_M: model size = 256.63 MiB (16.00 BPW), quant size =  98.87 MiB (6.17 BPW), 180 of 272 tensors required fallback
```

**What just happened?** `Q8_0` is a uniform block format with no row-length constraint beyond 32, so it hits its theoretical 8.5 bits per weight exactly. `Q4_K_M` needed fallbacks for 180 of 272 tensors, as you predicted on Day 103, so it's only 28% smaller than Q8_0 instead of the ~47% you'd expect from 4.5 vs 8.5 bits. For a 7B or 8B model with 4,096-wide rows, Q4_K_M really is about 4.8–4.9 bits per weight. **Small models are a bad guide to quantized file sizes.**

### Step 4 — Calibrate with an importance matrix (10 min)

The lab writes 400,000 characters of the WikiText-2 **train** split as calibration text (the evaluation uses the **test** split) and runs:

```bash
llama-imatrix -m smollm2-135m-instruct-f16.gguf -f wiki.train.calib.txt \
    -o smollm2-135m-instruct.imatrix.gguf -c 512 --chunks 32 -t 4
llama-quantize --imatrix smollm2-135m-instruct.imatrix.gguf \
    smollm2-135m-instruct-f16.gguf smollm2-135m-instruct-Q4_K_M-imat.gguf Q4_K_M 4
```

The imatrix file is 1,259 KiB: 210 entries (7 linear layers × 30 blocks), each a vector of per-channel statistics. Look inside it:

```bash
llama-imatrix -m smollm2-135m-instruct-f16.gguf --in-file smollm2-135m-instruct.imatrix.gguf --show-statistics
```

```text
 Layer | Tensor                   |   Mean   StdDev     Skew      Kurt  H Norm |  ∑ E[A²]
     0 | blk.0.attn_q.weight      | 0.0016   0.0229  14.9497  287.2953  61.86% |   1.2940
     0 | blk.0.ffn_down.weight    | 0.0003   0.0411   2.2571  108.3248  86.19% |  49.1790
     1 | blk.1.attn_q.weight      | 0.0059   0.1646  23.2764  550.2074  35.78% |  22.0694
...
    28 |                                                                         17440.6172
    29 |                                                                         19237.4746
```

**What just happened?**

- **The kurtosis is huge.** A Gaussian has kurtosis 3; these inputs have 100–550. A few input channels carry far more energy than the rest. Those are the **outlier features** that Day 102's LLM.int8() and AWQ were designed around, and the imatrix tells the quantizer to spend precision on them.
- **`attn_q`, `attn_k` and `attn_v` have identical statistics** because they read the same normalized input.
- **The total activation energy (`∑ E[A²]`) grows by four orders of magnitude** from layer 0 to layer 29. The residual stream accumulates, and later layers see much larger inputs. This is one reason late layers are often more sensitive to quantization.

### Step 5 — Sanity check: generate (5 min)

A greedy completion from each file for "The three primary colors are":

```text
  F16          -> 'the primary colors, which are the three primary colors: red, blue, and yellow. These colors'
  Q8_0         -> 'the primary colors, which are the three primary colors: red, blue, and yellow. These colors'
  Q4_K_M       -> 'the primary colors, which are the three primary colors: red, blue, and yellow. These colors'
  Q4_K_M+imat  -> 'the primary colors: red, blue, and yellow. These three colors are the foundation of the color'
```

**What just happened?** Q8_0 and plain Q4_K_M reproduce F16's greedy output token for token. The imatrix version diverges at the third token and then writes a different, equally good sentence. Greedy decoding amplifies tiny logit changes: once one token differs, everything after it is conditioned on a different prefix. **Don't judge a quantization by eyeballing one completion**: one changed token says nothing about whether it's better or worse. That's what the next two steps are for.

### Step 6 — Speed and quality (15 min)

```text
llama-bench -m <file> -p 256 -n 64 -t 4 -r 5 -o json
llama-perplexity -m <file> -f wiki.test.raw -c 512 --chunks 16 -t 4
```

| file | MiB on disk | pp256 tokens/s | tg64 tokens/s | PPL (16 × 512 tokens) |
| --- | ---: | ---: | ---: | ---: |
| F16 | 258.3 | 178.5 ± 5.8 | 50.5 ± 2.1 | 23.283 ± 1.087 |
| Q8_0 | 138.1 | 231.4 ± 20.5 | 69.0 ± 3.3 | 23.407 ± 1.092 |
| Q4_K_M | 100.6 | 219.2 ± 15.4 | 67.1 ± 5.9 | 24.524 ± 1.125 |
| Q4_K_M + imatrix | 100.6 | 193.7 ± 2.8 | 78.6 ± 4.7 | 24.130 ± 1.113 |

**What just happened?**

- **Quality: Q8_0 is essentially free, and Q4_K_M costs about 5%.** Perplexity rises by 0.5% at Q8_0 and 5.3% at Q4_K_M. The importance matrix wins back about a third of that loss (+3.6% instead of +5.3%), for the same file size and the same speed. That matches what you saw with GPTQ on Day 102: calibration helps most where the grid is coarse.
- **The ± on perplexity isn't the error on the *difference*.** All four files score the same 4,096 tokens, so their errors are strongly correlated. A 0.4 difference between the two Q4_K_M files is real even though each has a ±1.1 band. (KL divergence, stretch goal 1, measures the difference directly.)
- **Decode got faster as files got smaller, but less than bandwidth alone predicts.** Q8_0 reads 47% fewer bytes than F16 but decodes only 37% faster, and Q4_K_M is no faster than Q8_0. Work out the effective bandwidth: 258 MiB × 50.5 tokens/s ≈ 13.7 GB/s for F16, but only about 7 GB/s for Q4_K_M. For a 135M model, much of each token's time goes on fixed costs: dequantizing, thread synchronization across 30 layers, attention, sampling, and the 49,152-wide output head. A large part of the weights may also stay in the CPU's caches. For an 8B model, weight reads dominate and the bandwidth rule is close to exact.
- **Prefill was slowest at F16.** Most x86 CPUs have no fast FP16 multiply, so F16 weights are converted on the fly, whereas Q8_0 and k-quants use integer dot-product instructions (AVX-512 VNNI and friends). On a GPU with tensor cores, prefill would rank differently.
- **The two Q4_K_M files differ in speed only by noise.** They contain exactly the same tensor types; the imatrix only changes which codes are stored. The 67 vs 79 tokens/s gap, with ±5 on each, is the shared machine (other jobs were running). Run `llama-bench` with `-r 5` or more, look at the ±, and never compare speed across runs taken at different times on a busy machine.
- **`llama-bench` calls the model "llama 256M".** That label is llama.cpp's guess of the model size bucket from its layer count, not the parameter count. Read the `params` column (134.52 M).

### Step 7 — Run the tests (5 min)

```bash
uv run pytest -q labs/week_21/test_llamacpp.py
```

The parsers are tested against captured tool output, so they don't need llama.cpp. `test_release_binary_reports_pinned_build` runs the real binary and is skipped if it hasn't been downloaded yet.

> **In production.** This whole session is one CI job: check out the model at a commit, convert with a pinned converter, quantize, run `llama-perplexity` (or KL divergence) against the F16 baseline, fail if the change exceeds a threshold, then publish the GGUF with its imatrix and eval results as one versioned artifact (Day 112) and sign it (Day 114). The Week 24 capstone builds exactly that.

## Reflect (15 min)

### Check your understanding

1. Why does the lab clone the llama.cpp *source* when it already has prebuilt binaries?
2. You build llama.cpp with default options on a new AMD EPYC build server and ship the binaries in a container image. Your Kubernetes nodes are older Intel Xeons. What might go wrong, and what are two fixes?
3. Why is `tg64` limited by memory bandwidth while `pp256` isn't?
4. Estimate the batch-size-1 decode ceiling for an 8B model at Q4_K_M (~4.9 GB) on a GPU with 1 TB/s of memory bandwidth, and for the same model at F16.
5. Q4_K_M with an imatrix had lower perplexity than Q4_K_M without, yet its greedy completion differed from F16's and the plain Q4_K_M's didn't. Which result should you trust, and why?
6. A colleague reports their Q4_K_M has perplexity 6.1 and yours has 24.1, so theirs is "four times better". What questions do you ask?

<details>
<summary>Answers</summary>

1. `convert_hf_to_gguf.py` is a Python script in the source tree and isn't in the binary release. It has to come from the same tag as the binaries, so the converter writes exactly the architecture names and metadata keys that the binaries expect.
2. `GGML_NATIVE=ON` (the default) may compile in instructions the Xeons don't have (for example AVX-512 variants), and the binary crashes with "illegal instruction". Fixes: build with `-DGGML_NATIVE=OFF` and an explicit baseline, or use a build with dynamically loaded CPU backends like the official release (one `libggml-cpu-*.so` per microarchitecture, chosen at start-up), or build on (or for) the target CPU.
3. Prefill multiplies a 256-row batch by each weight matrix, so each weight byte loaded from memory is used for 256 multiply–adds, and arithmetic dominates. Decode multiplies one row, so each weight byte is used once, and the processor waits on memory.
4. About $1000 / 4.9 \approx 200$ tokens/s at Q4_K_M and $1000 / 16 \approx 62$ tokens/s at F16 (8B × 2 bytes). Real numbers are lower: you never get all the bandwidth, and the KV cache must be read too.
5. Trust perplexity (and Day 105's task evals) over one greedy sample. Perplexity averages over 4,096 scored tokens; the completion is one sample where a tiny logit change at token 3 sent decoding down a different but equally valid path. Use KL divergence or top-token agreement if you want a token-level measure.
6. Same model? Same tokenizer? Same evaluation text, context length (`-c`), number of chunks? Same llama.cpp version? A 7B model on WikiText-2 at `-c 512` will have far lower perplexity than a 135M model. Perplexity only compares quantizations of the *same* model under the *same* settings.

</details>

### Journal prompt

Today you turned a model into a set of files with a toolchain that releases several times a day. Write down how you'd make this reproducible a year from now: what you'd pin (tag, converter requirements, calibration text, imatrix file), where you'd store each, and what metadata you'd attach to the published GGUF so someone could rebuild it byte for byte, or at least explain why they can't.

### Study with NotebookLM

Add to your **Week 21** notebook: this session file; [llama.cpp `docs/build.md`](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md); the [`llama-quantize` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md); the [`llama-perplexity` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md).

Prompts:

- "Give me five models and five devices with their memory bandwidth, and quiz me on the batch-1 decode ceiling for each at Q4_K_M and F16."
- "I'll paste a `llama-quantize` log. Ask me to explain the fallback line and predict the file size."
- "Explain the difference between perplexity and KL divergence as quantization metrics, and when they disagree."

## Stretch goals (optional)

1. **KL divergence.** Run `llama-perplexity --kl-divergence-base f16.logits -f wiki.test.raw --chunks 8` on the F16 file, then `--kl-divergence --kl-divergence-base f16.logits` on each quantized file. Which ranks Q4_K_M vs Q4_K_M+imat more confidently, perplexity or KL divergence? (The logits file is large: about 49,152 × 2 bytes per scored token.)
2. **Thread scaling.** `llama-bench -m Q4_K_M.gguf -t 1,2,4,8,16 -p 256 -n 64`. Where does `tg` stop improving, and why does `pp` keep scaling further?
3. **Size budgets.** Try `llama-quantize --dry-run` with a few file types, then `--target-size 90m --imatrix ...`. Which tensors did it choose to keep at high precision?
4. **Build it.** On a machine with a compiler, build `b13526` from source with `-DGGML_NATIVE=ON` and compare `llama-bench` with the prebuilt release.

## Further reading

- llama.cpp, [`docs/build.md`](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md): every backend and CMake option.
- llama.cpp, [`llama-quantize` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) and [`llama-imatrix` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/imatrix/README.md).
- llama.cpp, [`llama-perplexity` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md): perplexity, KL divergence and the multiple-choice modes.
- llama.cpp, [`llama-bench` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md).
- Hugging Face, [GGUF usage with llama.cpp](https://huggingface.co/docs/hub/gguf-llamacpp).

## New terms

llama.cpp, ggml, ggml backend, `GGML_NATIVE`, `convert_hf_to_gguf.py`, `llama-quantize`, `llama-imatrix`, calibration text, `llama-bench`, prompt processing (pp), text generation (tg), memory-bandwidth-bound decode, `llama-perplexity`, KL divergence (quantization metric), tied embeddings
