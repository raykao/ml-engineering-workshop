# Day 102 — Post-training quantization: GPTQ, AWQ, bitsandbytes; measuring quality loss with evals

> **Month 6 · Week 21 · Session 102 of 120** · ~2 hours
> **Prerequisites:** Day 101 (affine quantization, granularity, bits per weight), Day 12 (evals and metrics), Day 73 (prefill vs decode)
> **You will leave with:** a perplexity-and-task eval harness for any Hugging Face causal LM, a measured table of what round-to-nearest INT8/INT4/INT3 does to SmolLM2-135M, and a working ~100-line GPTQ that runs on your CPU and beats round-to-nearest at the same bit width

## Learning objectives

- **Explain** why naive round-to-nearest fails at 4 bits and below, and name the three families of fixes: error compensation (GPTQ), outlier protection (AWQ, LLM.int8()) and better number grids (NF4).
- **Describe** the core idea of GPTQ, AWQ, LLM.int8(), NF4 with double quantization and SmoothQuant precisely enough to choose between them.
- **Measure** the quality cost of a quantization scheme with perplexity, top-1 agreement with the full-precision model and task accuracy, and judge whether a difference is real or noise.
- **Implement** GPTQ's Hessian-weighted error compensation and show that it beats round-to-nearest on the same model and bit width.
- **Choose** a current tool (GPTQModel, llm-compressor, bitsandbytes, Transformers quantization configs) for a given target runtime.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions on Day 101's quantization math |
| 0:10–0:50 | Learn | PTQ vs QAT; how to measure quality; GPTQ; AWQ; LLM.int8() and NF4; SmoothQuant; today's tools |
| 0:50–1:45 | Build | Eval harness, RTN sweep, GPTQ from scratch, optional real bitsandbytes on CPU |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. What's the true bits per weight of INT4 with one FP16 scale per group of 32?
2. Yesterday, INT4 per-channel on SmolLM2's `down_proj` had a relative error of 0.17 and INT4 g32 had 0.10. Does that tell you how much worse the *model* gets?
3. What's an outlier, and why do outliers hurt per-tensor quantization so badly?
4. Your eval set has 40 items. Model A scores 0.45 and model B scores 0.50. Roughly what's the standard error of each score?

<details>
<summary>Answers</summary>

1. $4 + 16/32 = 4.5$ bits.
2. No. Tensor error is a proxy. Errors in different layers interact, some layers matter more than others, and the model's output is a long chain of nonlinear functions. You have to run the model and measure.
3. A value far larger in magnitude than the rest. The scale is set by the largest value, so one outlier stretches the step size for everyone else and most values get rounded to a handful of codes near zero.
4. $\sqrt{p(1-p)/n} = \sqrt{0.45 \times 0.55 / 40} \approx 0.079$. A 0.05 difference is well inside one standard error: you can't tell A and B apart.

</details>

## Learn (40 min)

### 1. Post-training quantization vs quantization-aware training

There are two ways to get a quantized model:

- **Post-training quantization (PTQ)** takes a finished model and converts its weights (and maybe activations) to fewer bits. It needs no training, only a few hundred **calibration** samples at most: representative inputs used to measure activation statistics. It runs in minutes to hours on one GPU, even for 70-billion-parameter models.
- **Quantization-aware training (QAT)** inserts fake quantization (Day 101) into the forward pass during training or fine-tuning, so the model learns weights that survive rounding. Gradients flow through the non-differentiable `round` with the **straight-through estimator**, which pretends rounding is the identity function on the backward pass. QAT recovers more quality at very low bit widths but costs a training run.

For LLMs, PTQ is the default: you'll quantize other people's models far more often than you'll train your own. QAT shows up when a lab ships a model already trained for low precision (some open-weight models ship QAT 4-bit checkpoints) and in the stretch goal.

The simplest PTQ method is the one you wrote yesterday: **round-to-nearest (RTN)**. Compute a scale per group, divide, round, done. It's data-free, fast and good at 8 bits. At 4 bits and below it starts to hurt, and every method in this session is an answer to "how do we round better than nearest?"

### 2. How to measure "better"

Before the methods, the measuring stick. You'll use three kinds of evaluation today, and the whole week:

- **Perplexity** on held-out text (WikiText-2 is the traditional choice). Lower is better. It's sensitive and cheap, so it's the standard first check. But it measures next-token prediction on Wikipedia, not your task.
- **Top-1 agreement**: the fraction of positions where the quantized model's most likely next token equals the full-precision model's. It answers "how often does greedy decoding diverge?" and is easy to read.
- **Task accuracy** on your own eval set. Here: 40 general-knowledge multiple-choice questions scored by log-likelihood, and the 40-item issue-triage set (bug, feature, question, docs) that mirrors your Month 5 task.

Two traps to remember:

1. **Small eval sets are noisy.** With 40 items, the standard error is about ±0.08. A quantized model "beating" the original by 0.05 is noise, not a miracle. Track **flips** too: the number of items whose answer changed. Two models with the same accuracy can disagree on many items.
2. **Perplexity is computed on the same tokens for every variant**, so *differences* between variants are far more stable than absolute numbers. Never compare perplexities measured on different text, context lengths or tokenizers.

> **In production.** Teams that ship quantized models run a short ladder: perplexity first (minutes), then the task-specific eval suite with a regression threshold, then a side-by-side comparison of generated outputs on real prompts. The eval gate you built in Month 5 is exactly the tool to decide whether a quantized variant can replace the original. You'll wire it in on Day 105.

### 3. GPTQ: compensate for rounding errors as you go

**GPTQ** (Frantar et al., 2022) quantizes a Linear layer's weight one input column at a time and, after rounding each column, adjusts the *not-yet-quantized* columns to cancel out the damage.

The objective is the layer's output error on calibration inputs $X$ (one column per token), not the weight error:

$$
\min_{\hat W} \; \lVert W X - \hat W X \rVert_2^2
$$

Read it as: "choose quantized weights whose *outputs* on real data match the original outputs as closely as possible." This is a least-squares problem per output row, and its Hessian (matrix of second derivatives) is $H = 2 X X^\top$: an `[in, in]` matrix that says how the layer's input features co-vary.

The algorithm, building on Optimal Brain Quantization:

1. Collect $H$ by running calibration text through the model and accumulating $X X^\top$ for each layer's inputs.
2. For column $j = 1, 2, \dots$: quantize column $j$ by rounding. Compute its error $e = (w_j - \hat w_j) / [H^{-1}]_{jj}$. Update all remaining columns $k > j$ by $w_k \mathrel{-}= e \cdot [H^{-1}]_{jk}$.
3. Inputs that are correlated with column $j$ absorb its error: if feature $k$ usually moves together with feature $j$, nudging $w_k$ compensates in the output for what was lost in $w_j$.

GPTQ's contributions were making this fast enough for 175-billion-parameter models: quantize columns in a fixed order for all rows at once, apply updates lazily in blocks of 128 columns, and use a Cholesky decomposition of $H^{-1}$ for numerical stability, plus a small dampening term (1% of the mean diagonal) added to $H$. The paper quantized OPT-175B and BLOOM-176B to 3–4 bits in about four GPU hours.

Two knobs you'll see in every GPTQ tool:

- **`group_size`** (commonly 128 on GPUs, 32 or 64 for small models): per-group scales, exactly as yesterday.
- **`desc_act` / act-order**: quantize columns in order of decreasing $H_{jj}$ (the most active input features first), so the important columns are rounded while the most remaining columns can still absorb their error. Better quality, slightly more complex kernels.

> **Infra analogy.** GPTQ is like rolling out a change across a fleet with a canary and adjusting the remaining nodes' config based on what went wrong. Each step learns from the error of the previous one. **Where it breaks:** GPTQ's "adjustments" are a closed-form least-squares update on calibration data. If your calibration text doesn't look like production traffic, the compensation is tuned for the wrong workload. Calibrate on data from your domain.

### 4. AWQ: protect the weights that see big activations

**AWQ** (Activation-aware Weight Quantization, Lin et al., 2023) starts from an observation: about 1% of weight input channels are **salient**. Keeping just those in FP16 recovers most of the quality lost at 4 bits. Crucially, salience is decided by the *activation* magnitude on that input channel, not by the weight magnitude, because an error in a weight that multiplies a large activation produces a large output error.

Mixed precision is awkward for kernels, so AWQ uses an equivalent transformation instead. For a per-input-channel scale vector $s > 1$ on salient channels:

$$
y = W x = (W \,\mathrm{diag}(s)) \,(\mathrm{diag}(s)^{-1} x)
$$

Scaling a weight column up by $s$ makes its relative rounding error $s$ times smaller once you divide back, while the other columns barely change. The $\mathrm{diag}(s)^{-1}$ on the activations is folded into the previous operation (a normalization layer or the previous Linear), so it's free at inference. AWQ picks $s = s_X^{\alpha}$ (the average activation magnitude per channel to a power) with a small grid search over $\alpha \in [0, 1]$ per layer to minimise the output error.

Contrast with GPTQ: AWQ needs no backpropagation or reconstruction, it's fast, and it overfits calibration data less. In practice GPTQ and AWQ give similar 4-bit quality, and both ship as W4A16 models with group size 128 on GPUs.

### 5. bitsandbytes: LLM.int8() and NF4

**bitsandbytes** is the library behind `load_in_8bit=True` and `load_in_4bit=True` in Hugging Face Transformers. It quantizes on the fly while loading, with no calibration data.

**LLM.int8()** (Dettmers et al., 2022) found that in models above about 6.7 billion parameters, a few hidden-state *feature dimensions* carry systematic outliers (magnitude above 6, sometimes 100×) that break INT8 activation quantization. Its fix is a **mixed-precision decomposition**: for each matrix multiply, the input columns containing an outlier (above a threshold, 6.0 by default) are multiplied in FP16, and everything else in INT8 with per-row (vector-wise) scales. Outliers are fewer than 0.1% of values, so most of the work stays INT8. It made 175-billion-parameter inference possible on one server at the time, at a speed cost.

**NF4** (4-bit NormalFloat, from the QLoRA paper, Dettmers et al., 2023) is a different idea: change the *grid*, not the rounding. Pretrained weights are roughly normally distributed, so instead of 16 evenly spaced levels, NF4 places its 16 levels at the quantiles of a standard normal distribution, so each level gets roughly the same number of weights. Each block of 64 weights has an absmax scale. **Double quantization** then quantizes those FP32 block scales themselves to 8 bits (in blocks of 256), cutting the scale overhead from 0.5 to about 0.127 bits per weight.

NF4 is the storage format of QLoRA: the frozen base model is NF4, the LoRA adapters train in BF16. That's the setup you'd use to fine-tune a 7-billion-parameter model on a 16 GB GPU in Month 5.

> **In production.** bitsandbytes is primarily for memory savings and fine-tuning, not throughput: its kernels are slower than the GPTQ/AWQ/FP8 kernels in serving engines. Fine-tune with QLoRA, then *merge* the adapter into a BF16 base and re-quantize with a serving-oriented method. Recent releases also run on CPU, Apple Silicon (MPS) and AMD ROCm, which is why you can try it on your laptop today.

### 6. SmoothQuant: make activations quantizable

Weight-only methods (GPTQ, AWQ, NF4) leave activations in 16 bits, so the matrix multiply still runs in BF16 after dequantizing the weights. To use INT8 tensor cores you must quantize *activations* too (W8A8), and activations have far worse outliers than weights, concentrated in a few channels.

**SmoothQuant** (Xiao et al., 2022) migrates the difficulty from activations to weights with the same equivalent transformation as AWQ, applied for a different reason:

$$
Y = (X \,\mathrm{diag}(s)^{-1})(\mathrm{diag}(s)\, W), \qquad s_j = \frac{\max |X_j|^{\alpha}}{\max |W_j|^{1-\alpha}}
$$

(here $W$ is written input-by-output, so $\mathrm{diag}(s)$ scales its rows). Dividing activation channel $j$ by $s_j$ shrinks its outliers; multiplying the matching weight row by $s_j$ makes the weights a bit harder to quantize, but weights are easy. With $\alpha \approx 0.5$ both become quantizable to INT8 per-tensor or per-token. The scales are computed offline from calibration data and folded into the preceding LayerNorm or RMSNorm.

Today SmoothQuant is mostly used as a preprocessing step before W8A8 INT8 quantization (for example in llm-compressor recipes, which chain a `SmoothQuantModifier` before a GPTQ step). On Hopper and newer GPUs, FP8 W8A8 often makes it unnecessary because FP8's dynamic range tolerates outliers better (Day 101's comparison showed why).

### 7. Picking a tool

The tooling moved fast. As of December 2026:

| Tool | Methods | Output | Notes |
| --- | --- | --- | --- |
| [llm-compressor](https://github.com/vllm-project/llm-compressor) (vLLM project) | GPTQ, AWQ, SmoothQuant, FP8, INT8, NVFP4/MXFP4, KV-cache quantization | `compressed-tensors` format, loaded natively by vLLM | The default path for models you'll serve with vLLM |
| [GPTQModel](https://github.com/ModelCloud/GPTQModel) | GPTQ and related methods | GPTQ checkpoints for Transformers, vLLM, SGLang | Replaces AutoGPTQ (archived April 2025); also what Transformers' `GPTQConfig` uses |
| [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | LLM.int8(), NF4/FP4, 8-bit optimizers | Quantize-on-load | QLoRA fine-tuning; CPU, CUDA, MPS, ROCm backends |
| llama.cpp `llama-quantize` | k-quants, i-quants, with optional importance matrix | GGUF | CPUs, Apple Silicon, edge (Days 103–104) |
| [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) | FP8, NVFP4, INT4 AWQ, more | Checkpoints for TensorRT-LLM, vLLM, SGLang | NVIDIA GPU stacks (Day 108) |

AutoAWQ, the most popular AWQ library, was archived in May 2025; its maintainers pointed users to llm-compressor. Transformers can still *load* AWQ checkpoints. When you search the web for quantization guides, check the date: many 2023–2024 tutorials use libraries that are no longer maintained.

> **In production.** Pick the method by the runtime, not the other way round. Serving with vLLM on H100s? FP8 W8A8 via llm-compressor first, INT4 W4A16 (GPTQ or AWQ) if memory-bound. Serving on CPUs or Macs? GGUF k-quants. Fine-tuning on a small GPU? NF4 via bitsandbytes. Then measure on *your* eval set: published numbers are for someone else's model and data.

## Build (55 min)

The reference solution is [`labs/week_21/day_102_ptq_rtn.py`](../../../labs/week_21/day_102_ptq_rtn.py). It uses three modules you'll write: [`llm_evals.py`](../../../labs/week_21/llm_evals.py) (the eval harness, reused all month), [`rtn.py`](../../../labs/week_21/rtn.py) and [`gptq.py`](../../../labs/week_21/gptq.py). Tests are in [`test_rtn_evals.py`](../../../labs/week_21/test_rtn_evals.py) and [`test_gptq.py`](../../../labs/week_21/test_gptq.py). To see the end state:

```bash
uv run python labs/week_21/day_102_ptq_rtn.py
```

It's the longest lab this month: about 35 minutes on the reference laptop. Most of that is the two GPTQ runs (about 10 minutes each); the RTN sweep alone takes 5–10 minutes. Your timings will differ. Run it in the background while you read Learn §3. To use your own Month 5 model, point `MODEL_ID` at your merged checkpoint directory:

```bash
MODEL_ID=/path/to/your/merged-model uv run python labs/week_21/day_102_ptq_rtn.py
```

### Step 1 — An eval harness for causal LMs (15 min)

Write `llm_evals.py` with four evaluators that work on any Hugging Face causal LM:

- `wikitext_ids(tok, n_tokens, split)`: load `Salesforce/wikitext` (`wikitext-2-raw-v1`) and tokenize the first `n_tokens` tokens.
- `perplexity(model, ids, ctx, return_top1)`: split the tokens into non-overlapping windows of `ctx` tokens, run them in batches, sum the cross-entropy of every predicted token and return $\exp(\text{mean NLL})$. With `return_top1=True` also return the argmax prediction at each position, so you can compute top-1 agreement later.
- `mc_accuracy(model, tok)`: for each multiple-choice item in `data/tiny_knowledge_mc.jsonl`, score each choice by the summed log-probability of its tokens after the question and pick the highest.
- `triage_accuracy(model, tok)`: build the chat prompt for each issue in `data/issue_triage_eval.jsonl` with `apply_chat_template`, run one forward pass, and pick whichever of the four label words (`bug`, `feature`, `question`, `docs`) has the highest next-token logit. Batch the prompts with **left padding**, so the last position of every row is the real last token.

Scoring by restricting the output to the label tokens is a standard trick for classification with an LLM: it removes formatting failures from the measurement and makes the eval deterministic. You'll reproduce exactly the same scoring over HTTP against llama-server later this week.

### Step 2 — The RTN sweep (15 min)

`rtn.py` has two functions. `fake_quantize_weight(w, bits, group_size, symmetric)` is yesterday's per-group fake quantization specialised to a Linear weight `[out, in]`. `quantize_linear_layers(model, bits, group_size)` walks `model.named_modules()`, replaces every `nn.Linear` weight except `lm_head` with its fake-quantized version and reports the overall relative error and bits per weight.

Why skip `lm_head`? In SmolLM2 it's tied to the token embedding (one matrix, used twice), and embeddings and output heads are usually kept in higher precision anyway. Note also that SmolLM2's hidden size is 576, which is divisible by 32 and 64 but *not* by 128, the default GPTQ group size on GPUs. Small models break assumptions baked into tools; you'll hit this again in GGUF on Day 103.

The script saves the FP32 state dict, and for each configuration it restores it, quantizes and re-runs all four evals:

```text
| scheme | bits_per_weight | weight_rel_error | ppl | top1_agree | mc_acc | triage_acc |
|---|---:|---:|---:|---:|---:|---:|
| FP32 (reference) | 32.0 |  | 23.32 |  | 0.825 | 0.45 |
| INT8 per-channel | 8.02 | 0.0085 | 23.36 | 0.965 | 0.825 | 0.4 |
| INT4 per-channel | 4.02 | 0.1546 | 47.99 | 0.54 | 0.8 | 0.525 |
| INT4 g64 | 4.25 | 0.1128 | 31.96 | 0.676 | 0.775 | 0.5 |
| INT4 g32 | 4.5 | 0.1006 | 29.45 | 0.705 | 0.75 | 0.3 |
| INT3 g32 | 3.5 | 0.2342 | 129.67 | 0.362 | 0.625 | 0.325 |

quantized 210 Linear layers, 106.2 M parameters (of 134.5 M total)
```

**What just happened?**

- **INT8 is nearly free.** Perplexity moves from 23.32 to 23.36 (0.2%) and the model agrees with FP32 on 96.5% of next-token predictions.
- **INT4 per-channel doubles perplexity** (48.0) and agrees with FP32 on only 54% of tokens, yet its triage accuracy *rose* to 0.525. That's the noise trap from Learn §2: 40 items, ±0.08 standard error. Perplexity and top-1 agreement, measured over 4,096 tokens, tell the real story.
- **Groups help a lot at 4 bits.** g64 and g32 bring perplexity down to 32.0 and 29.5 for 0.25–0.5 extra bits per weight. Even so, a 26% perplexity increase is large. Small models suffer more from quantization than big ones: they have less redundancy, and you'll see this again in GGUF.
- **3 bits with RTN breaks the model** (perplexity 130, multiple-choice accuracy down to 0.625).
- The table's last line is a reminder that "4-bit model" doesn't mean every parameter is 4-bit: 21% of SmolLM2's parameters (the embedding, mostly) aren't in any Linear layer we quantized.

### Step 3 — GPTQ from scratch (20 min)

Now write `gptq.py`. It has three parts.

**Collect Hessians.** `HessianCollector` registers a forward hook on a Linear layer and accumulates a running average of $2 x x^\top$ over every input token vector $x$ it sees. For SmolLM2's `q_proj` that's a 576 × 576 matrix; for `down_proj`, whose inputs are the 1536-wide MLP activations, 1536 × 1536.

**Quantize one weight.** `gptq_quantize_weight(weight, hessian, bits, group_size, block_size)` is the heart. Read it alongside Learn §3:

```python
h += percdamp * torch.mean(torch.diag(h)) * torch.eye(n_in)      # dampening
hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
for i1 in range(0, n_in, block_size):                            # blocks of columns
    ...
    for i in range(i2 - i1):
        if i % group_size == 0:
            scale = _group_scale(w1[:, i : i + group_size], qmax)  # from *updated* weights
        q_col = _quant_dequant(w1[:, i], scale, qmax)
        err = (w1[:, i] - q_col) / hinv1[i, i]
        w1[:, i:] -= err.unsqueeze(1) @ hinv1[i, i:].unsqueeze(0)  # compensate inside block
        err1[:, i] = err
    w[:, i2:] -= err1 @ hinv[i1:i2, i2:]                          # lazy update of later blocks
```

The upper Cholesky factor of $H^{-1}$ gives, in row $i$, exactly the coefficients for updating the columns after $i$; that's the trick that makes the column loop numerically stable. Note the group scale is computed when the loop *reaches* the group, from weights that already absorbed earlier errors.

**Quantize the model sequentially.** `gptq_quantize_model(model, calib_batches, bits, group_size)` goes through the 30 decoder layers in order. For each layer it hooks the seven Linear modules, runs the calibration batches through the whole model, then quantizes the seven weights. Because the earlier layers are already quantized when layer $k$ is calibrated, each layer sees inputs that carry the upstream quantization error and compensates for it. (Production implementations run only the current block on cached inputs, rather than the whole model, to save time; the result is the same.)

Run the tests first. The key test builds correlated inputs, then checks two things:

```bash
uv run pytest labs/week_21/test_gptq.py -q
```

```text
....                                                                     [100%]
4 passed
```

`test_gptq_beats_rtn_on_output_error` asserts that GPTQ's *output* error $\lVert (W - \hat W) X \rVert$ is at least 20% lower than RTN's, while its *weight* error $\lVert W - \hat W\rVert$ is *higher*. That second assertion is the essence of GPTQ: it deliberately moves weights away from their nearest grid points when that makes the layer's outputs more faithful.

The script calibrates on 16 sequences of 256 tokens from WikiText-2's *train* split (never the test text it scores on) and adds two rows:

```text
| scheme | bits_per_weight | weight_rel_error | ppl | top1_agree | mc_acc | triage_acc |
|---|---:|---:|---:|---:|---:|---:|
| INT4 g32 | 4.5 | 0.1006 | 29.45 | 0.705 | 0.75 | 0.3 |
| INT3 g32 | 3.5 | 0.2342 | 129.67 | 0.362 | 0.625 | 0.325 |
| GPTQ INT4 g32 | 4.5 | 0.134 | 29.38 | 0.74 | 0.775 | 0.5 |
| GPTQ INT3 g32 | 3.5 | 0.31 | 72.6 | 0.472 | 0.65 | 0.325 |

GPTQ quantize time: 563 s (INT4), 659 s (INT3)
```

**What just happened?** (The RTN rows are repeated above for comparison.)

- **The weights got worse and the model got better.** GPTQ's relative weight error is *higher* than RTN's at both bit widths (0.134 vs 0.101 at INT4; 0.310 vs 0.234 at INT3), exactly as the unit test predicted. Every other column improved.
- **At 3 bits GPTQ rescues the model.** Perplexity drops from 129.7 to 72.6 and top-1 agreement rises from 36% to 47%. It's still not a model you'd ship, but error compensation matters most where the grid is coarsest. This is why GPTQ and AWQ, not RTN, are the standard for 3- and 4-bit GPU checkpoints.
- **At 4 bits with groups of 32 the gain is small** (perplexity 29.45 → 29.38, top-1 agreement 70.5% → 74%). Fine groups already absorb much of the error, so there's less left to compensate. Published results tell the same story: GPTQ's advantage over RTN grows as bits shrink and groups grow.
- **Triage accuracy jumped from 0.30 to 0.50.** Treat that as noise until proven otherwise: it's 8 more correct answers out of 40, the same size as the swings between RTN rows. Top-1 agreement over 4,096 tokens is the better signal.
- **It's slow on a CPU:** about 10 minutes per configuration on the reference laptop (shared with other jobs), because the script re-runs the full model for each of the 30 layers. The GPU implementations in GPTQModel and llm-compressor quantize a 7-billion-parameter model in minutes.

### Step 4 — Optional: real bitsandbytes on CPU (5 min)

bitsandbytes isn't in the course environment. Recent releases run on CPU, so you can try LLM.int8() and NF4 with a temporary overlay environment. **Warning:** the overlay resolves its own PyTorch and may download a multi-gigabyte CUDA build even on a CPU-only machine.

```bash
BNB=1 uv run --with bitsandbytes python labs/week_21/day_102_ptq_rtn.py
```

With bitsandbytes 0.51.0 the reference run printed:

```text
bitsandbytes 0.51.0
{'scheme': 'bnb NF4 (block 64)', 'ppl': 28.37, 'top1_agree': 0.725, 'mc_acc': 0.825, 'triage_acc': 0.575, 'footprint_mb': 109.8}
{'scheme': 'bnb LLM.int8()', 'ppl': 23.59, 'top1_agree': 0.918, 'mc_acc': 0.85, 'triage_acc': 0.4, 'footprint_mb': 162.9}
```

**What just happened?** NF4 with blocks of 64 (perplexity 28.4) beats your RTN INT4 g64 (32.0) at a similar bit cost: a grid shaped like the weight distribution beats an evenly spaced one. LLM.int8() is close to your RTN INT8 per-channel in perplexity (23.6 vs 23.4); it's quantizing *activations* to INT8 too, which is harder. The memory footprints (110 MB and 163 MB vs 538 MB in FP32) are real: bitsandbytes actually stores the packed weights. The embedding stays in full precision in both, which is why NF4 isn't four times smaller than INT8.

## Reflect (15 min)

### Check your understanding

1. In one sentence each: what problem do GPTQ, AWQ, LLM.int8(), NF4 and SmoothQuant each solve?
2. GPTQ's weight error is *higher* than RTN's, yet the model is better. How can that be?
3. Why does AWQ decide which weights are important using activation statistics instead of weight magnitudes?
4. INT4 per-channel RTN scored 0.525 on triage and FP32 scored 0.45. Your manager asks whether to ship the 4-bit model because "it's better". What do you say, and which numbers do you show?
5. You want to serve a 70-billion-parameter model on H100s with vLLM, and separately to fine-tune an 8-billion-parameter model on a 24 GB GPU. Which quantization approach and tool would you reach for in each case?
6. Why must GPTQ's calibration text be separate from the text you measure perplexity on?

<details>
<summary>Answers</summary>

1. GPTQ: rounding errors accumulate; fix by compensating each column's error in the remaining columns using the inverse Hessian. AWQ: a few input channels with large activations dominate the output error; fix by scaling those weight columns up before quantizing. LLM.int8(): rare huge activation outliers break INT8 matmuls; fix by computing outlier columns in FP16. NF4: evenly spaced 4-bit levels waste precision on normally distributed weights; fix by placing levels at normal quantiles. SmoothQuant: activations are too spiky for INT8; fix by moving per-channel scale from activations into weights.
2. GPTQ minimises the *output* error on real inputs, $\lVert (W - \hat W)X\rVert$, not the weight error. Moving a weight away from its nearest grid point can cancel errors made in correlated columns, so the layer's outputs, and therefore the model, end up closer to the original.
3. A weight's contribution to the output is weight × activation. A rounding error on a weight that multiplies large activations becomes a large output error; the same error on a weight whose input is usually near zero doesn't matter.
4. The difference is about one standard error on 40 items, so it's noise. Show perplexity (23.3 → 48.0) and top-1 agreement (54%), which are measured over thousands of tokens and say the model got much worse. Then grow the task eval or run a paired comparison of flips before deciding anything.
5. Serving: FP8 W8A8 (or INT4 W4A16 with GPTQ/AWQ if memory is the constraint) produced with llm-compressor, then validated on your eval suite. Fine-tuning: QLoRA, with the base model loaded in NF4 via bitsandbytes and LoRA adapters in BF16.
6. GPTQ fits the weights to the calibration inputs. If you evaluate on the same text, you measure how well it fit that text, which overstates quality on new text: the same train/test separation you've used since Month 1.

</details>

### Journal prompt

Find a quantized checkpoint of a model you care about on the Hugging Face Hub (search for "GPTQ", "AWQ", "FP8" or "GGUF" plus the model name). Open its `config.json` or model card. Which method, bits, group size and calibration data were used? What evaluation does the card report, and would that evaluation catch a regression on *your* task? Write down what you'd need to measure before trusting it.

### Study with NotebookLM

Add to your **Week 21** notebook: this session file; [GPTQ](https://arxiv.org/abs/2210.17323); [AWQ](https://arxiv.org/abs/2306.00978); [LLM.int8()](https://arxiv.org/abs/2208.07339); [QLoRA](https://arxiv.org/abs/2305.14314); [SmoothQuant](https://arxiv.org/abs/2211.10438).

Prompts:

- "Compare GPTQ and AWQ in a table: objective, calibration data needed, cost, what they're sensitive to. Then quiz me on the differences."
- "Walk me through one iteration of GPTQ's column loop on a 2 × 3 weight matrix with a made-up 3 × 3 Hessian. Ask me to compute the update."
- "Explain why emergent outlier features in LLM.int8() appear around 6.7B parameters, and how SmoothQuant's approach to the same problem differs."

## Stretch goals (optional)

1. **Act-order.** Add `act_order=True` to `gptq_quantize_weight`: permute the columns by decreasing `diag(H)`, quantize, then undo the permutation. Does INT3 g32 perplexity improve?
2. **AWQ-lite.** For each Linear, compute the mean absolute input activation per channel from the Hessian collector's inputs, scale weight columns by $s = a^{\alpha}$ for $\alpha \in \{0, 0.25, 0.5, 0.75, 1\}$, fake-quantize, divide back and keep the $\alpha$ with the lowest output error. Compare with GPTQ at INT4 g32.
3. **NF4 by hand.** Build the 16 NF4 levels from `scipy.stats.norm.ppf` (see the QLoRA paper's appendix for the exact construction), implement blockwise NF4 fake quantization with block size 64 in `rtn.py` and check that you land near bitsandbytes' perplexity.
4. **Calibration sensitivity.** Run GPTQ with calibration text from the triage issues instead of WikiText. What happens to perplexity and to triage accuracy?

## Further reading

- Frantar et al., [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323) (ICLR 2023).
- Lin et al., [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978) (MLSys 2024).
- Dettmers et al., [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339) (2022).
- Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (2023): NF4 and double quantization.
- Xiao et al., [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438) (ICML 2023).
- Hugging Face, [Transformers quantization overview](https://huggingface.co/docs/transformers/main/en/quantization/overview): every supported method and its config class.
- vLLM project, [LLM Compressor documentation](https://docs.vllm.ai/projects/llm-compressor/en/latest/).

## New terms

post-training quantization (PTQ), quantization-aware training (QAT), calibration data, straight-through estimator, round-to-nearest (RTN), top-1 agreement, flips, GPTQ, Hessian (of the layer reconstruction loss), act-order (`desc_act`), AWQ, salient channels, equivalent transformation, LLM.int8(), mixed-precision decomposition, NF4 (4-bit NormalFloat), double quantization, SmoothQuant, migration strength (α), `compressed-tensors`
