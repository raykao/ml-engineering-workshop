# Day 101 — Numeric formats: FP32, FP16, BF16, FP8, INT8, INT4; quantization math (scale, zero-point)

> **Month 6 · Week 21 · Session 101 of 120** · ~2 hours
> **Prerequisites:** Day 73 (prefill vs decode, KV cache, why decode is memory-bandwidth bound), Day 100 (your fine-tuned issue-triage model and its eval suite)
> **You will leave with:** a tested `numerics.py` module that decodes floating-point bits by hand and quantizes tensors with any bit width and granularity, plus measured error numbers for a real SmolLM2 weight matrix

## Learning objectives

- **Explain** how a floating-point number is stored (sign, exponent, mantissa) and what range and precision FP32, FP16, BF16, FP8 E4M3 and FP8 E5M2 each give you.
- **Derive** the affine quantization mapping (scale and zero-point) and compute it by hand for symmetric and asymmetric INT8.
- **Compare** per-tensor, per-channel and per-group quantization on a real LLM weight matrix, using relative error and signal-to-quantization-noise ratio.
- **Calculate** the true storage cost of a quantization scheme in bits per weight, including its scales.
- **Connect** bytes per weight to decode speed and GPU memory, so you can predict why quantization makes serving cheaper.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions on inference mechanics (Day 73) and your Month 5 model |
| 0:10–0:50 | Learn | Why bytes matter; floating-point anatomy; the 16- and 8-bit float formats; integer quantization math; granularity; what "4-bit" really costs |
| 0:50–1:45 | Build | Decode bits by hand, quantize by hand, quantize a real SmolLM2 matrix five ways, pack INT4 nibbles |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. During the decode phase, each new token needs a full pass over the model's weights. Why does that make decode memory-bandwidth bound rather than compute bound?
2. SmolLM2-135M has about 134.5 million parameters. How many bytes do its weights take in FP32? In BF16?
3. In Month 5 you fine-tuned a model for GitHub issue triage. What were the four labels, and what was the headline metric your eval gate checked?
4. What is perplexity, in one sentence?

<details>
<summary>Answers</summary>

1. Generating one token for one sequence is a matrix–vector product per layer: roughly 2 floating-point operations per weight, but every weight has to be read from memory once. A modern GPU can do hundreds of operations in the time it takes to fetch one byte from High Bandwidth Memory (HBM), so the arithmetic units sit idle waiting for weights. Time per token ≈ bytes of weights ÷ memory bandwidth.
2. FP32 is 4 bytes per parameter: about 538 MB. BF16 is 2 bytes: about 269 MB.
3. bug, feature, question, docs. The gate compared task accuracy (or macro-F1) against the previous champion on a golden set, with a tolerance for noise.
4. Perplexity is the exponential of the average negative log-likelihood per token. It's the "effective number of choices" the model is torn between at each step, so lower is better.

</details>

## Learn (40 min)

### 1. Why this month starts with bits

Month 4 gave you the most important equation in LLM serving. For one sequence, decode speed is bounded by memory bandwidth:

$$
\text{tokens/s} \lesssim \frac{\text{memory bandwidth (bytes/s)}}{\text{bytes read per token}} \approx \frac{\text{bandwidth}}{\text{parameters} \times \text{bytes per parameter}}
$$

Read it as: every generated token streams the whole model through the memory bus once, so halving the bytes per parameter roughly doubles the token rate. It also halves the GPU memory the weights occupy, and that memory goes to the KV cache instead, so you can batch more users. A 70-billion-parameter model is 140 GB in BF16 (two 80 GB GPUs) and about 35–40 GB at 4 bits (one GPU). That's the business case for **quantization**: storing and computing with numbers that use fewer bits than the format they were trained in.

> **Infra analogy.** Quantization is like compressing container image layers: same program, fewer bytes over the wire, faster cold starts. **Where it breaks:** image compression is lossless. Quantization is *lossy*. You change the program's behaviour slightly, and the only way to know by how much is to run evals. That's the thread through this whole week.

There are two families of formats to understand: floating-point (FP32, BF16, FP8, FP4) and integer (INT8, INT4). Let's take them apart.

### 2. Anatomy of a floating-point number

A floating-point number is scientific notation in base 2. It has three fields:

- **sign** (1 bit): positive or negative.
- **exponent** ($E$ bits): which power of two, i.e. the *range*. Stored with a **bias** so it can be unsigned.
- **mantissa** (or significand, $M$ bits): the digits after the binary point, i.e. the *precision*.

For a "normal" number:

$$
x = (-1)^{s} \times 2^{\,e - \text{bias}} \times \left(1 + \frac{m}{2^{M}}\right)
$$

In words: take the mantissa bits as a fraction between 1 and 2 (the leading 1 is implied and not stored), then scale it by a power of two. When the exponent field is all zeros the number is **subnormal**: the implied 1 becomes a 0, which lets the format represent values very close to zero with gradually less precision. In IEEE formats, an all-ones exponent means infinity or NaN (Not a Number).

Two properties follow:

- **Range** comes from exponent bits. Five exponent bits give exponents of roughly $2^{-14}$ to $2^{15}$; eight give $2^{-126}$ to $2^{127}$.
- **Precision** comes from mantissa bits. With $M$ mantissa bits, neighbouring representable numbers between 1 and 2 are $2^{-M}$ apart. That gap is the **machine epsilon**. Precision is *relative*: the absolute gap between neighbours doubles every time you cross a power of two.

### 3. The float formats you'll meet

| Format | Sign / exponent / mantissa | Largest finite | Machine epsilon | Typical use |
| --- | --- | ---: | ---: | --- |
| FP32 | 1 / 8 / 23 | 3.4 × 10³⁸ | 1.2 × 10⁻⁷ | Optimizer state, master weights, reference evals |
| FP16 | 1 / 5 / 10 | 65,504 | 9.8 × 10⁻⁴ | Older GPU inference; needs loss scaling to train |
| **BF16** | 1 / 8 / 7 | 3.4 × 10³⁸ | 7.8 × 10⁻³ | Default for training and serving LLMs today |
| **FP8 E4M3** | 1 / 4 / 3 | 448 | 0.125 | Weights and activations for inference (Hopper, Ada, Blackwell GPUs) |
| **FP8 E5M2** | 1 / 5 / 2 | 57,344 | 0.25 | Gradients in FP8 training |

You'll print exactly this table in the lab. Three things are worth noticing.

**BF16 is "FP32 with the mantissa chopped off".** It keeps FP32's 8 exponent bits, so it has the same range: no overflow at 70,000, which FP16 can't hold (its maximum is 65,504). It gives up precision instead. That trade is right for neural networks: training rarely needs more than 2–3 significant digits, but activations and gradients span many orders of magnitude. Converting FP32 → BF16 is just truncation (with rounding) of the low 16 bits, which is why hardware loves it.

**The two FP8 formats split 7 bits differently.** E4M3 spends more on precision and has a small range (±448). E5M2 has more range and less precision. Inference engines use E4M3 for weights and activations; FP8 training recipes use E4M3 in the forward pass and E5M2 for gradients. The E4M3 used by NVIDIA, PyTorch (`torch.float8_e4m3fn`) and the Open Compute Project (OCP) standard is a non-IEEE variant: it has **no infinities** and only one NaN bit pattern per sign (`S.1111.111`). Reclaiming those codes for finite values is how the maximum gets to 448 instead of 240. The `fn` suffix in PyTorch means "finite, NaN-only".

**Eight bits of float isn't enough on its own.** With a maximum of 448 and a subnormal floor of about 0.002, you can't drop a raw weight tensor into FP8 E4M3 and hope. You pick a **scale** so the tensor's largest magnitude lands near 448, store the scaled values in FP8 and keep the scale in higher precision. That's the same idea as integer quantization, which comes next.

**FP4 and microscaling.** The newest GPUs (NVIDIA Blackwell, AMD MI350-series) add 4-bit floats: **E2M1**, which can only represent ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}. That's usable only with a scale per small block. The OCP Microscaling (MX) specification defines **MXFP4**: blocks of 32 E2M1 values sharing one 8-bit power-of-two scale (E8M0). NVIDIA's **NVFP4** uses blocks of 16 with an FP8 E4M3 scale per block plus a per-tensor FP32 scale. PyTorch 2.16 already has a `torch.float4_e2m1fn_x2` dtype (two FP4 values packed per byte). The pattern to remember is *small format + shared scale per block*; it's exactly what GGUF k-quants and GPTQ/AWQ groups do with integers.

> **In production.** "FP8 inference" on an H100 or B200 usually means W8A8: weights *and* activations in FP8 with per-tensor or per-channel scales, using the Tensor Cores' native FP8 matrix multiply. It roughly doubles throughput over BF16 for compute-bound prefill and halves weight memory. "INT4 weight-only" (W4A16) means weights stored in 4 bits but **dequantized** to BF16 just before each matrix multiply. It helps memory-bound decode and memory capacity, but not compute. You'll meet the W*x*A*y* notation all month.

### 4. Integer quantization: scale and zero-point

Integer formats have no exponent: an INT8 code is just one of 256 evenly spaced levels. To store real numbers in it we use an **affine** map defined by a **scale** $s$ (a float) and a **zero-point** $z$ (an integer):

$$
q = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{x}{s}\right) + z,\; q_{\min},\; q_{\max}\right)
\qquad
\hat{x} = s\,(q - z)
$$

Read it as: divide by the step size, round to the nearest level, shift so the real value 0 lands on code $z$, and clip to the representable range. Going back (**dequantization**) multiplies the shifted code by the step. The difference $x - \hat{x}$ is the **quantization error**. For values inside the range it's at most $s/2$ (half a step, from rounding). Values outside the range are clipped, which can cost much more.

There are two common ways to choose $s$ and $z$ from the data's minimum and maximum:

- **Asymmetric** (or affine) quantization maps $[\min, \max]$ onto the full unsigned range $[0, 2^b - 1]$:
  $s = (\max - \min) / (2^b - 1)$ and $z = \operatorname{round}(-\min / s)$. It wastes no codes when data is lopsided (for example, outputs of a ReLU, which are never negative).
- **Symmetric** quantization fixes $z = 0$ and uses a signed range $[-(2^{b-1}-1), 2^{b-1}-1]$, so $s = \max|x| / (2^{b-1}-1)$. INT8 uses $[-127, 127]$, giving up the code $-128$ so that the range is symmetric around zero. It's simpler and faster: with $z = 0$, an integer matrix multiply needs no correction terms for the zero-point. Most weight quantization is symmetric, or asymmetric only per small group.

A worked example you'll reproduce in the lab: quantize $x = [-1.0, 0.0, 0.5, 3.0]$ to INT8.

- Asymmetric: $s = 4/255 \approx 0.01569$, $z = \operatorname{round}(1/0.01569) = 64$. The codes are $[0, 64, 96, 255]$ and they dequantize to $[-1.0039, 0, 0.502, 2.9961]$.
- Symmetric: $s = 3/127 \approx 0.02362$, $z = 0$. The codes are $[-42, 0, 21, 127]$ and they dequantize to $[-0.9921, 0, 0.4961, 3.0]$.

The symmetric version wastes about a quarter of its codes (nothing maps below −42), so its step size is 50% larger. On lopsided data asymmetric wins; on roughly symmetric data (most LLM weights) the difference is small.

> **Infra analogy.** Scale and zero-point are the units and offset on a metrics exporter: a gauge stored as an integer count of milliseconds with an offset. **Where it breaks:** a metrics exporter picks its units once. Quantization picks them *per tensor, per row or per block of 32 numbers*, and that choice matters more than the bit width.

### 5. Granularity: one scale for what?

A single scale for a whole weight matrix (**per-tensor**) has a problem: LLM weights contain **outliers**. One large value sets $\max|x|$, the step size gets large, and the bulk of small weights all round to the same few codes. In the lab you'll see that in SmolLM2's layer-0 `down_proj` matrix the largest row has an absolute maximum 4.8 times the median row's.

So we use more scales:

- **Per-channel** (per output row): one scale per row of the `[out_features, in_features]` matrix. It costs one FP16 number per row, which is negligible (576 extra numbers for 884,736 weights). It's the default for INT8 weights.
- **Per-group** (also called block-wise): split each row into groups of $g$ consecutive weights (typically 32, 64 or 128) with one scale each. It's the default for 4-bit weights: GPTQ and AWQ commonly use $g = 128$, GGUF uses blocks of 32 inside super-blocks of 256, and MXFP4 uses 32.

Granularity costs storage. With an FP16 scale per group of $g$ weights:

$$
\text{bits per weight} = b + \frac{16}{g} \;\; (\text{symmetric}) \qquad b + \frac{32}{g} \;\; (\text{asymmetric, FP16 zero-point too})
$$

So "INT4 with groups of 32" is really 4.5 bits per weight, and "INT4 g128" is 4.125. When someone quotes a 4-bit model's size, check whether they counted the scales. You'll compute **bits per weight (BPW)** constantly this week: it's the honest unit for comparing schemes.

The trade-off you'll measure on the real matrix:

| Scheme | BPW | What it buys |
| --- | ---: | --- |
| INT8 per-tensor | 8.00 | Simplest; one outlier hurts everyone |
| INT8 per-channel | 8.01 | Almost free; fixes row-to-row scale differences |
| INT4 per-channel | 4.01 | Often too coarse at 4 bits |
| INT4 per-group, g = 32 | 4.50 | The usual 4-bit sweet spot |

### 6. What gets quantized, and how it's computed

Three separate decisions hide behind "a quantized model":

1. **Which tensors.** Usually the Linear (fully connected) layer weights, which are 80–95% of parameters. Embeddings, the output head and normalization weights are often kept in higher precision. In SmolLM2 the output head is *tied* to the embedding (they share one matrix).
2. **Weights only, or activations too.** **Weight-only** quantization (W8A16, W4A16) stores weights in low precision and dequantizes them on the fly. Quantizing activations too (W8A8) lets the hardware run the matrix multiply itself in INT8 or FP8, but activations have far worse outliers than weights, which is the problem SmoothQuant tackles tomorrow.
3. **The KV cache.** For long contexts the KV cache can be bigger than the weights. Engines can store it in FP8 (vLLM's `--kv-cache-dtype fp8`) or Q8_0/Q4_0 (llama.cpp's `--cache-type-k`).

> **In production.** On CPUs and Apple Silicon (llama.cpp, Ollama) the standard is weight-only integer quantization in GGUF: you'll go deep on Days 103–104. On data-centre GPUs, today's defaults are BF16, FP8 W8A8 on Hopper and newer, and INT4 weight-only (AWQ or GPTQ) when memory is tight. Every one of them is the same affine math you're about to write.

### 7. Error metrics for quantization

Two simple numbers summarise how much damage a scheme does to a tensor:

- **Relative error** $= \lVert W - \hat W \rVert_F \,/\, \lVert W \rVert_F$: the size of the error as a fraction of the size of the weights (the $F$ means Frobenius norm, the square root of the sum of squares).
- **Signal-to-quantization-noise ratio (SQNR)** in decibels $= 10 \log_{10}\big(\sum W^2 / \sum (W - \hat W)^2\big) = -20\log_{10}(\text{relative error})$. Each extra bit adds about 6 dB; 40 dB is excellent, 20 dB is "noticeable", below 10 dB is broken.

These are **proxies**. A model is a deep composition of layers, and tensor error doesn't map linearly to task quality. Tomorrow you'll measure what actually matters: perplexity and task accuracy.

## Build (55 min)

The reference solution is [`labs/week_21/day_101_numeric_formats.py`](../../../labs/week_21/day_101_numeric_formats.py), the reusable module is [`labs/week_21/numerics.py`](../../../labs/week_21/numerics.py) and its tests are [`labs/week_21/test_numerics.py`](../../../labs/week_21/test_numerics.py). To see the end state:

```bash
uv run python labs/week_21/day_101_numeric_formats.py
```

It runs in about 5 seconds after downloading SmolLM2-135M-Instruct's 270 MB `model.safetensors` file once. You'll write your own version in your `ml-lab` repo; use the reference to check.

### Step 1 — Float formats as data (10 min)

In `numerics.py`, describe each format with a small dataclass: total bits, exponent bits, mantissa bits, bias, the PyTorch dtype and an integer dtype of the same width to reinterpret the bits. The bias is $2^{E-1} - 1$: 127 for FP32 and BF16, 15 for FP16 and E5M2, 7 for E4M3.

Then write `float_bits(value, fmt)`. Cast the value to the PyTorch dtype (that's where rounding happens), reinterpret the bytes as an integer with `.view(int_dtype)` and slice out the fields with shifts and masks. Write `format_summary(fmt)` that returns the largest finite value, smallest normal value and epsilon. Use `torch.finfo` for the 16- and 32-bit formats and compute the FP8 ones from their definitions.

```text
format    layout                                    max   min normal        eps
fp32      1 sign / 8 exponent / 23 mantissa    3.403e+38    1.175e-38   1.19e-07
fp16      1 sign / 5 exponent / 10 mantissa     6.55e+04    6.104e-05   0.000977
bf16      1 sign / 8 exponent / 7 mantissa     3.39e+38    1.175e-38    0.00781
fp8_e4m3  1 sign / 4 exponent / 3 mantissa          448      0.01562      0.125
fp8_e5m2  1 sign / 5 exponent / 2 mantissa    5.734e+04    6.104e-05       0.25
```

### Step 2 — Look at the bits (8 min)

Print four values in every format:

```text
      0.1 fp32      0 01111011 10011001100110011001101 -> stored 0.1
      0.1 fp16      0    01011 1001100110              -> stored 0.0999756
      0.1 bf16      0 01111011 1001101                 -> stored 0.100098
      0.1 fp8_e4m3  0     0011 101                     -> stored 0.101562
      0.1 fp8_e5m2  0    01011 10                      -> stored 0.09375

    300.0 fp8_e4m3  0     1111 001                     -> stored 288
    300.0 fp8_e5m2  0    10111 01                      -> stored 320

  70000.0 fp16      0    11111 0000000000              -> stored inf
  70000.0 bf16      0 10001111 0001001                 -> stored 70144
  70000.0 fp8_e4m3  0     1111 110                     -> stored 448
  70000.0 fp8_e5m2  0    11111 00                      -> stored inf
```

**What just happened?** Look at 0.1 in FP32 and BF16: the sign and exponent bits are *identical* (`01111011`), and BF16's mantissa is FP32's first 7 bits, rounded. That's the "truncated FP32" property. At 300 the FP8 formats show their coarseness: the nearest E4M3 value is 288 and the nearest E5M2 value is 320, because at that magnitude neighbouring E4M3 values are 32 apart. At 70,000 FP16 and E5M2 overflow to infinity. PyTorch's E4M3 cast *saturates* to 448 here, but don't rely on that: E4M3fn has no infinity, and depending on the library and rounding mode an out-of-range value can become NaN. That's why FP8 always comes with a scale.

Now write `decode_float(raw, fmt)`, which applies the formula from Learn §2 by hand, including subnormals and the special cases. Test it against PyTorch for every one of the 256 FP8 E4M3 bit patterns. That test is in `test_numerics.py`; it's the best way to convince yourself you understand the format.

### Step 3 — Quantize by hand (8 min)

Write `int_range(bits, symmetric)`, `compute_qparams(x, bits, symmetric, axis=None)`, `quantize(...)` and `dequantize(...)` straight from Learn §4. Two details:

- In the asymmetric case, extend the range to include 0 (`min = min(x.min(), 0)`, `max = max(x.max(), 0)`). That guarantees the real value 0 is exactly representable, which matters for padding and for ReLU outputs.
- Guard against a scale of 0 (an all-zero row) by replacing it with 1.

Run the worked example:

```text
asymmetric: scale=0.01569 zero_point= 64 q=[0, 64, 96, 255] x_hat=[-1.0039, 0.0, 0.502, 2.9961]
symmetric : scale=0.02362 zero_point=  0 q=[-42, 0, 21, 127] x_hat=[-0.9921, 0.0, 0.4961, 3.0]
```

**What just happened?** Both reproduce 0 exactly. The asymmetric scheme uses all 256 codes, so its step is smaller and the reconstruction of 3.0 is off by only 0.004. The symmetric scheme reconstructs its maximum (3.0) exactly, because the scale was chosen from it, but its step is 50% larger.

### Step 4 — A real weight matrix, five ways (15 min)

You don't need to load the model to look at its weights. `safetensors` files can be read tensor by tensor:

```python
from safetensors import safe_open
with safe_open(path, framework="pt") as f:  # stored as BF16; NumPy has no bfloat16 dtype
    w = f.get_tensor("model.layers.0.mlp.down_proj.weight").to(torch.float32).numpy()
```

Write `fake_quantize(w, bits, symmetric, granularity, group_size)` that quantizes and immediately dequantizes ("fake" or simulated quantization) per tensor, per channel or per group, by reshaping to `[out, in // g, g]` and reducing over the last axis. Then write `bits_per_weight(...)` and `quant_error(w, w_hat)`. Compare the schemes:

```text
model.layers.0.mlp.down_proj.weight: shape=(576, 1536) absmax=2.875 std=0.1930
per-row absmax: median=0.598 max=2.875 (ratio 4.8x)

scheme                 bits/weight  rel error  SQNR dB
INT8 tensor                   8.00     0.0339     29.4
INT8 channel                  8.01     0.0092     40.7
INT8 group g128               8.12     0.0069     43.2
INT8 group g32                8.50     0.0056     45.1
INT4 tensor                   4.00     0.5872      4.6
INT4 channel                  4.01     0.1665     15.6
INT4 group g128               4.12     0.1257     18.0
INT4 group g32                4.50     0.1012     19.9
FP8 E4M3 tensor               8.00     0.0265     31.5
```

**What just happened?**

- **Granularity matters as much as bits.** INT8 per-channel (40.7 dB) beats INT8 per-tensor (29.4 dB) by 11 dB for 0.01 extra bits per weight. INT4 per-tensor is destroyed (4.6 dB: the error is 59% of the signal), while INT4 per-channel recovers to 15.6 dB.
- **Each bit is worth about 6 dB**, as the rule of thumb predicts: INT8 channel vs INT4 channel is 25 dB apart for 4 bits.
- **FP8 E4M3 per-tensor beats INT8 per-tensor** (31.5 vs 29.4 dB) because a float's relative precision is the same for small and large values, so it handles the outlier-heavy distribution better. But INT8 per-channel beats both. Format choice and granularity interact.
- **4 bits is where it gets hard**: even g32 leaves a 10% relative error. Whether that hurts the *model* is tomorrow's question.

Open `labs/week_21/output/day101_weights.png`. The left panel's log-scale histogram shows a narrow bulk with long tails. The right panel shows how one row's weights collapse onto just 15 INT4 levels.

### Step 5 — Pack INT4 into bytes (5 min)

NumPy and PyTorch have no 4-bit storage type for integers, so kernels pack two 4-bit codes per byte. Offset symmetric codes from $[-7, 7]$ to unsigned nibbles $[1, 15]$, then combine pairs: `low | (high << 4)`.

```text
codes=[-7, 3, 0, 7, -1, 5] -> packed bytes=['0xb1', '0xf8', '0xd7'] (3 bytes, not 6)
```

Unpack with `& 0x0F` and `>> 4`, subtract 8 and assert you get the codes back. On Day 103 you'll see the exact same trick inside GGUF's Q4_K blocks.

### Step 6 — Run the tests (4 min)

```bash
uv run pytest labs/week_21/test_numerics.py -q
```

```text
............                                                             [100%]
12 passed
```

The tests check the hand decoder against PyTorch for every FP8 bit pattern, that symmetric INT8 uses the range $[-127, 127]$, that rounding error never exceeds half a step, that finer granularity never increases error, and that bits-per-weight accounting includes the scales.

## Reflect (15 min)

### Check your understanding

1. Why can BF16 represent 70,000 when FP16 can't, and what does BF16 give up in exchange?
2. A weight tensor ranges from −0.8 to 0.2. Compute the INT8 asymmetric scale and zero-point. Would symmetric quantization waste codes here?
3. You quantize a model to INT4 with groups of 128 and FP16 scales and zero-points. What's the true bits per weight, and how big is a 7-billion-parameter model's weight file?
4. Your FP8 E4M3 weights come out as NaN after conversion. What happened, and what is the fix?
5. INT8 per-channel and FP8 per-tensor take the same storage. Which had lower error on SmolLM2's `down_proj`, and why might the answer differ for activations?
6. Why does weight-only INT4 speed up decode on a GPU but barely help prefill?

<details>
<summary>Answers</summary>

1. BF16 has 8 exponent bits, the same as FP32, so its range reaches about $3.4 \times 10^{38}$. FP16 has 5 exponent bits and tops out at 65,504. BF16 pays with precision: 7 mantissa bits (epsilon 0.0078) vs FP16's 10 (epsilon 0.00098).
2. $s = (0.2 - (-0.8)) / 255 \approx 0.00392$ and $z = \operatorname{round}(0.8 / 0.00392) = 204$. Symmetric would use $s = 0.8/127 \approx 0.0063$: codes above $0.2/0.0063 \approx 32$ would never be used, so about 37% of the codes are wasted and the step is 60% larger.
3. $4 + 32/128 = 4.25$ bits per weight, so $7 \times 10^9 \times 4.25 / 8 \approx 3.7$ GB, plus whatever is kept at higher precision (embeddings, norms).
4. Values outside ±448 were cast without scaling. Depending on the conversion path, E4M3fn either saturates or turns them into NaN because it has no infinity. The fix is to compute a scale (for example $\max|W| / 448$) per tensor or per channel, divide by it before casting and keep it to multiply back.
5. INT8 per-channel had lower error (40.7 dB vs 31.5 dB) because each row gets its own scale. For activations, per-channel scales are often impractical (the outlier channels change with every input and the matmul wants one scale per row of activations), so FP8's wide dynamic range per tensor is attractive there. That's one reason FP8 W8A8 took over on GPUs.
6. Decode is memory-bandwidth bound: fewer bytes per weight means fewer bytes to stream per token. Prefill processes many tokens per weight read, so it's compute bound. Weight-only INT4 still does the matrix multiply in BF16 after dequantizing, so it adds work and saves no compute.

</details>

### Journal prompt

Pick a model your team uses or might use (an open model, or an embedding model). Write down its parameter count, the precision it's served in, and the GPU or CPU it runs on. Estimate its weight memory and its single-stream decode ceiling (bandwidth ÷ bytes) in BF16, FP8 and 4-bit. Which constraint binds first for your use case: memory capacity, bandwidth or quality?

### Study with NotebookLM

Create a **Week 21** notebook. Add: this session file; Micikevicius et al., [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433); the [OCP Microscaling Formats (MX) v1.0 specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf); Gholami et al., [A Survey of Quantization Methods for Efficient Neural Network Inference](https://arxiv.org/abs/2103.13630).

Prompts:

- "Quiz me: give me five real numbers and a format (FP16, BF16, FP8 E4M3 or E5M2) and ask me for the stored value or whether it overflows."
- "Explain per-tensor vs per-channel vs per-group quantization with a container-registry analogy, then tell me where the analogy breaks."
- "Using the survey, list the main sources of quantization error and which technique each of GPTQ, AWQ and SmoothQuant targets."

## Stretch goals (optional)

1. **MXFP4 by hand.** Implement MXFP4 fake quantization: blocks of 32, a shared power-of-two scale $2^{\lfloor \log_2 \max|x| \rfloor - 2}$, and E2M1 values (cast with `torch.float4_e2m1fn_x2` or round to the 8-value grid yourself). Compare its SQNR on `down_proj` with INT4 g32.
2. **Clipping search.** Instead of $s = \max|x|/7$, try $s = \alpha \max|x| / 7$ for $\alpha \in [0.5, 1]$ per group and keep the $\alpha$ with the lowest MSE. How many dB does it gain at INT4 g32? (This is the core of several real PTQ methods.)
3. **Layer survey.** Run the scheme comparison over all 30 layers' `q_proj`, `k_proj`, `gate_proj` and `down_proj`. Which layer types have the worst outliers?

## Further reading

- Micikevicius et al., [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) (2022): the E4M3/E5M2 definitions.
- Open Compute Project, [OCP Microscaling Formats (MX) Specification v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) (2023).
- Gholami et al., [A Survey of Quantization Methods for Efficient Neural Network Inference](https://arxiv.org/abs/2103.13630) (2021): affine quantization, granularity and calibration in depth.
- Jacob et al., [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877) (2017): the scale/zero-point scheme used by most INT8 runtimes.
- PyTorch, [torch.finfo and float8 dtypes](https://docs.pytorch.org/docs/stable/type_info.html).
- Maarten Grootendorst, [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization): a well-illustrated walk-through.

## New terms

quantization, bit layout (sign, exponent, mantissa), exponent bias, subnormal number, machine epsilon, BF16, FP8 E4M3 / E5M2, FP4 (E2M1), microscaling (MXFP4, NVFP4), affine quantization, scale, zero-point, symmetric quantization, asymmetric quantization, dequantization, quantization error, per-tensor quantization, per-channel quantization, per-group (block-wise) quantization, outlier, bits per weight (BPW), weight-only quantization, W8A8 / W4A16, fake (simulated) quantization, signal-to-quantization-noise ratio (SQNR)
