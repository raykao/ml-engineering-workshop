# Day 44 — Graph optimization and INT8 quantization with ONNX Runtime; benchmarking size, latency, accuracy

> **Month 3 · Week 9 · Session 44 of 120** · ~2 hours
> **Prerequisites:** Day 43 (ONNX Runtime sessions, parity policy)
> **You will leave with:** an understanding of what the ONNX Runtime graph optimiser does at each level, dynamic and static **INT8 quantization** applied to a real model, a benchmark harness that reports size, latency percentiles and accuracy together, and an **accuracy gate** for quantized models. You will also have seen a case where quantization does *not* help.

## Learning objectives

- **Describe** ONNX Runtime's graph optimisation levels and verify their effect by saving and reading the optimised graph.
- **Explain** what quantization is (mapping floats to 8-bit integers with a scale and zero point) and when it speeds up inference.
- **Distinguish** dynamic from static quantization, and the QDQ from the QOperator representation.
- **Apply** `onnxruntime.quantization` to a model and **measure** size, latency (p50 and tail) and accuracy against the fp32 original.
- **Decide**, with data, whether a model should be quantized, and gate it in CI.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:50 | Learn | Graph optimisation levels, quantization math, dynamic vs static, QDQ, hardware, accuracy |
| 0:50–1:45 | Build | Optimise, quantize two ways, benchmark three metrics, gate |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Yesterday a gradient-boosted tree model failed the strict parity test while the MLP passed. In one sentence, why?
2. Your service shows `get_providers() == ['CPUExecutionProvider']` on a GPU node. Name one cause.
3. What would you compare in a parity test when the candidate is *intentionally* lossy (for example, 8-bit)?

<details>
<summary>Answers</summary>

1. Trees compare inputs with stored thresholds, so float32 rounding can flip a comparison and send a row down a different branch; MLPs are continuous, so a tiny input change gives a tiny output change.
2. The image has the CPU `onnxruntime` wheel instead of `onnxruntime-gpu`, the CUDA/cuDNN libraries do not match the build, or the driver is too old. (Any of these causes a silent fallback.)
3. Decisions and metrics: label agreement at the operating threshold, the change in AUC and a bound on the tail of per-row differences, rather than a tight per-value tolerance.

</details>

## Learn (40 min)

Two separate ideas, often confused: **graph optimisation** rewrites the computation without changing the numbers (except for floating-point re-association), and **quantization** changes the numbers on purpose, trading precision for speed and size. Optimisation is "free"; quantization is a trade that you must measure.

### Graph optimisation: semantics-preserving rewrites

When ORT loads a model it can rewrite the graph before running it. Per the ORT documentation the optimisations come in levels, each applied after the previous one, and **all are enabled by default**:

| Level (`GraphOptimizationLevel`) | What it does | Examples |
| --- | --- | --- |
| `ORT_DISABLE_ALL` | Nothing | For debugging, or when you need the exact graph you exported |
| `ORT_ENABLE_BASIC` | Semantics-preserving rewrites that apply to every provider: constant folding, redundant-node elimination, simple fusions | Fold a subgraph of constants into one constant; remove `Identity` and `Dropout` nodes; fuse Conv + Add |
| `ORT_ENABLE_EXTENDED` | Complex fusions applied *after* provider assignment, for nodes on the CPU, CUDA or ROCm providers | `Gemm` + activation fusion, `MatMul` + `Add`, GELU and attention fusions for transformers |
| `ORT_ENABLE_LAYOUT` / `ORT_ENABLE_ALL` | Data-layout changes (for example, reordering convolution data to a blocked layout for the CPU) on top of everything above | Hardware-specific; matters for convolution networks |

An infrastructure analogy: it is a **compiler's optimisation level** (`-O0` to `-O3`) applied at load time to a program in an intermediate representation. The same caveats apply as with a compiler: what is fast on this CPU may not be on another, and the optimiser's output is a build artifact, not source.

In the lab, you save the graph ORT produces at each level and look at it:

```text
level                  nodes  operators
ORT_DISABLE_ALL            7  {'Gemm': 3, 'Relu': 2, 'Squeeze': 1, 'Sigmoid': 1}
ORT_ENABLE_BASIC           7  {'Gemm': 3, 'Relu': 2, 'Squeeze': 1, 'Sigmoid': 1}
ORT_ENABLE_EXTENDED        5  {'FusedGemm': 2, 'Gemm': 1, 'Squeeze': 1, 'Sigmoid': 1}
ORT_ENABLE_ALL             5  {'FusedGemm': 2, 'Gemm': 1, 'Squeeze': 1, 'Sigmoid': 1}
```

Basic changes nothing here (there are no constants to fold and no identities to remove). Extended fuses each `Gemm` + `Relu` pair into a `FusedGemm`, which saves a pass over memory per layer. For an MLP that is all there is to find. The "all" level adds nothing, because there are no convolutions to re-layout.

**Online versus offline.** By default optimisation happens every time a session is created. You can instead *save* the optimised graph (`SessionOptions.optimized_model_filepath`) and load it later with optimisation disabled, which shortens start-up for large models. The documentation's warning is the important part: an offline-optimised model **must be used on the same hardware, execution providers and options** it was produced for, because the optimiser may have chosen CPU-specific or provider-specific operators. In the lab, saving at a level above `EXTENDED` makes ORT warn that the result may be hardware-specific. For a portable artifact ship the original ONNX model and let the runtime optimise on the target.

### Quantization: the idea

A trained network's weights are float32: 4 bytes per number. **Quantization** stores and computes with lower-precision numbers, most commonly **INT8** (8-bit integers: 256 distinct values). The mapping from a float `x` to an integer `q` is **affine**:

```text
x ≈ scale × (q − zero_point)         q = round(x / scale) + zero_point,  clipped to [-128, 127] or [0, 255]
```

In words: pick a step size (`scale`), choose which integer stands for zero (`zero_point`), and snap every value to the nearest step. Values outside the representable range are clipped. For a tensor whose values lie in `[min, max]`, an asymmetric 8-bit scale is `(max − min) / 255`, so the **error per value is at most half a step**. A tensor with one huge outlier wastes the range on the outlier and has coarse steps for everything else. That is the root of most quantization accuracy problems.

Why bother?

| Benefit | Why it happens |
| --- | --- |
| **Size** about 4× smaller | 1 byte instead of 4 per weight |
| **Memory bandwidth** | Less data to move; inference of small batches is often bandwidth-bound |
| **Speed**, *if the hardware has fast integer paths* | CPUs with AVX2, AVX-512 VNNI (Vector Neural Network Instructions) or AMX, Arm's dot-product instructions, GPUs with INT8 tensor cores, and NPUs compute 8-bit multiply-accumulate faster than float32 |

The costs: **accuracy loss** (rounding error that you must measure), extra conversion steps (quantize inputs, dequantize outputs), and, if the hardware lacks fast integer instructions, no speed-up at all.

### Dynamic versus static quantization

Both quantize the **weights offline** (weights are known). They differ in how they handle **activations** (the values flowing between layers, which depend on the input):

| | **Dynamic** | **Static** (post-training quantization, PTQ) |
| --- | --- | --- |
| Activation scale and zero point | Computed **at run time**, per batch, from the actual values | Computed **offline** from **calibration data** you provide, then stored as constants |
| Extra input needed | None | A representative calibration set (hundreds to thousands of examples) |
| Accuracy | Usually higher: it adapts to each input | Lower if the calibration data is unrepresentative |
| Speed | Pays for computing min/max on every call | Faster: all scales are constants, and adjacent operators can stay in int8 |
| ORT guidance | Recommended for recurrent networks and transformers | Recommended for convolutional networks |

(The ORT docs also say that if neither method meets your accuracy goal, the next step is quantization-aware training, **QAT**, which simulates quantization during training so the weights adapt. ORT does not retrain, so you do that in PyTorch and export.)

Static calibration involves choosing a method: **MinMax** (use the observed extremes), **Entropy** (choose the range that minimises information loss) and **Percentile** (ignore the most extreme values). The lab uses MinMax. Calibration data must resemble production: calibrating on a week that has no Windows runners gives you scales that clip Windows inputs.

### How the quantized graph looks: QOperator versus QDQ

There are two ways to write a quantized model in ONNX:

- **QOperator**: operators that are quantized themselves (`MatMulInteger`, `QLinearConv`, `QGemm`). Compact, but each operator needs its own definition.
- **QDQ** (Quantize–DeQuantize): the original operators stay, with `QuantizeLinear` and `DequantizeLinear` nodes around them. The runtime recognises the pattern and substitutes integer kernels where it can. The ORT docs recommend QDQ with signed 8-bit for both weights and activations ("S8S8") as the default that balances speed and accuracy on CPU; QDQ is also what quantization-aware training and other frameworks emit, and what accelerators such as TensorRT consume.

The lab shows both shapes in the graph:

```text
wide dynamic  {'DynamicQuantizeLinear': 3, 'Mul': 6, 'MatMulInteger': 3, 'Cast': 3, 'Add': 3, 'Relu': 2, 'Squeeze': 1, 'Sigmoid': 1}
wide static   {'QuantizeLinear': 6, 'DequantizeLinear': 12, 'Gemm': 3, 'Squeeze': 1, 'Sigmoid': 1}
```

Dynamic quantization turned each `Gemm` into `DynamicQuantizeLinear` (computes scale on the fly) → `MatMulInteger` → cast and rescale. Static QDQ left the three `Gemm` nodes in place with Q/DQ pairs around them; ORT turns that pattern into integer kernels at load time (this is why the node count looks "bigger" than the dynamic graph but runs a similar amount of work).

A detail from the documentation that matters on x86: on CPUs with AVX2 and AVX-512 but **without VNNI**, ORT's unsigned-activation, signed-weight (U8S8) kernels use an instruction (`VPMADDUBSW`) that can *saturate* (clamp) intermediate sums, which can cost accuracy. The lab uses U8S8 on a CPU of exactly that kind, so you can watch the accuracy gate do its job. If you see a large accuracy drop, the documented remedies are `reduce_range` or the U8U8 format.

### When quantization helps, and when it does not

Whether it helps depends on how much *arithmetic and memory traffic* the model does relative to the fixed overheads of running a model at all.

- **Large dense or convolutional models, large batches:** most likely to benefit, *if* the hardware has fast integer instructions.
- **Large language models:** weight-only quantization (4-bit and lower) is the main tool; Month 6 covers it in depth.
- **Tiny models, tabular models:** the arithmetic is negligible. Quantize/dequantize overhead can exceed the saving. The lab includes one, to show it.
- **Tree models:** INT8 quantization is a matrix-multiplication technique; it does not apply to tree ensembles such as the `hgb` model.

Your decision rule is the one you apply to any optimisation: **measure on the target hardware, with the real batch sizes, and keep it only if it pays for its risk.**

### Benchmarking properly

A benchmark that reports "inference takes 0.3 ms" is not enough. Report:

- **Size** on disk (affects image size, pull time, cold start).
- **Latency at several batch sizes**, including 1 (interactive) and a large batch (throughput), as **percentiles** (p50, p95, p99) because tail latency drives SLOs (service-level objectives; Day 46). Use many iterations, discard warm-up, and pin threads.
- **Throughput** (rows per second) at the large batch.
- **Accuracy** on the same evaluation set: the headline metric *and* the decision agreement.
- **Environment**: CPU model, ORT version, thread count. Numbers do not transfer across machines.

Noise is real. Single runs on a shared machine vary by tens of percent; the lab repeats and reports medians, and you should treat differences smaller than the run-to-run spread as "no difference".

## Build (55 min)

Run [`labs/week_09/day_044_optimize_quantize.py`](../../../labs/week_09/day_044_optimize_quantize.py). Helpers: [`quantize.py`](../../../labs/week_09/quantize.py) and [`bench.py`](../../../labs/week_09/bench.py). The script trains two MLPs, exports both, and runs four sections. It takes about a minute.

```bash
uv run python labs/week_09/day_044_optimize_quantize.py 2>&1 | grep -v "^\[torch.onnx\]"
```

The two networks:

- **tiny**: the Month 3 reference network (4,737 parameters).
- **wide**: two hidden layers of 512 units (284,161 parameters), trained for 3 epochs. It exists only so that there is some arithmetic to quantize. It is not a better model (AUC about 0.703). Your Month 2 network can replace either.

### Step 1 — Optimisation levels (10 min)

The output is the table shown in the Learn section. Open `labs/week_09/output/day44/wide_ort_enable_all.onnx` next to `wide.onnx` in Netron and find the fused node. ORT may print a warning about saving a model "with Graph Optimization level greater than ORT_ENABLE_EXTENDED"; that is the hardware-specificity caveat above.

### Step 2 — Quantize (10 min)

Two calls into `onnxruntime.quantization`:

```python
quantize_dynamic(src, dst, weight_type=QuantType.QInt8)

quantize_static(src, dst, ArrayReader(calibration_matrix),   # calibration: 2,048 training rows
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax)
```

`ArrayReader` is a `CalibrationDataReader`: ORT calls `get_next()` repeatedly to receive input batches until it returns `None`. Calibration uses **training** rows, never test rows.

### Step 3 — The benchmark (15 min)

A reference run on the lab host (AMD Ryzen 7 PRO 5850U, AVX2, no VNNI; your numbers will differ and vary between runs):

```text
model           size KB  p50 b=1  p50 b=32  p50 b=1024  rows/s@1024     AUC  agree@0.2
wide fp32          1122   0.107ms   0.577ms     14.44ms       70,899  0.7034     1.0000
tiny fp32            30   0.018ms   0.025ms      0.30ms    3,466,717  0.7052     1.0000
wide dynamic        290   0.047ms   0.277ms     13.81ms       74,151  0.7040     0.9878
wide static         293   0.033ms   0.322ms     13.94ms       73,464  0.7036     0.9860
tiny dynamic         15   0.037ms   0.059ms      0.67ms    1,531,647  0.7056     0.9930
```

Read it carefully. This table is the lesson:

1. **Size** falls from 1,122 KB to about 290 KB (3.9×) for the wide model and from 30 KB to 15 KB for the tiny one (the tiny model has a lot of fixed overhead, so it does not shrink by 4×).
2. **Accuracy** barely moves. AUC changes by +0.0006 or less (quantization noise sometimes *helps* by chance; it does not mean the quantized model is better) and label agreement at the 0.2 threshold is 98.6–98.8%, so about one row in 80 gets a different decision.
3. **Latency**: at batch size 1 the wide model is about 2–3× faster (0.107 → 0.033–0.047 ms), but at batch 1024 the gain is small, 14.4 → about 13.9 ms. Earlier runs on this host showed bigger gains at 1,024 (down to about 9 ms), so treat the throughput difference as *unproven* and repeat the benchmark before you believe it. This CPU has no VNNI instructions, so integer matrix multiplication is not much faster than float32 here.
4. **The tiny model gets worse.** Quantizing it saves 15 KB but makes batch-1024 inference slower (0.30 → 0.67 ms), because the quantize and dequantize steps cost more than the arithmetic they save. The right decision for the tiny model is *do not quantize*.

If you have a CPU with VNNI or AMX (recent Intel Xeon, some AMD Zen 4/5 server parts), or an Arm machine with dot-product instructions, rerun the script: the large-batch gain should be much larger. That is the point of benchmarking on the *target* hardware.

> **Not executed in the reference run:** INT8 on GPU (TensorRT provider with calibration) and on CPUs with VNNI/AMX, because the reference host has neither. Expected behaviour per the ORT [quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) page: GPU INT8 requires hardware with INT8 tensor cores, and the TensorRT provider takes an fp32 model plus a calibration result and decides how to quantize.

### Step 4 — An accuracy gate (10 min)

Treat a quantized model like any other release candidate. The script compares both quantized models with their fp32 original on the same test data and a *budget*:

```text
wide dynamic: dAUC +0.0005, label agreement 0.9878, p99 |d| 0.0133 -> PASS
wide static: dAUC +0.0002, label agreement 0.9860, p99 |d| 0.0153 -> PASS
```

The budget is in `compare_probabilities(...)`: AUC may drop by at most 0.003, at least 97% of labels must agree, and at most 5% of rows may differ by more than 0.05. These numbers are a *choice*: derive yours from the business cost of a flipped decision, not from what happens to pass. Now break it on purpose:

1. Re-run static quantization with calibration data from only the *first 50 rows* of the training set. What happens to label agreement?
2. Change the calibration method to `CalibrationMethod.Percentile` or `Entropy`.
3. Quantize with `per_channel=True`.

Record each result in your journal. For each, note whether the gate still passes; a gate is only worth having if you have seen it fail.

### Step 5 — Wire it into CI (10 min, reading)

The gate is a function with a boolean result, so it fits into the Month 1 eval gate (Day 19): the workflow exports the model, quantizes it, runs the gate against the fp32 model on the held-out set, and uploads the report. Day 45 will add packaging and attestation after the gate passes.

## Reflect (15 min)

### Check your understanding

1. Why does ORT fuse `Gemm` + `Relu`, and why does the fused model produce the same numbers (up to rounding)?
2. A colleague saved the ORT-optimised graph on a developer laptop and ships it to production nodes with a different CPU. What can go wrong, and what should be shipped instead?
3. Quantize the weights of a layer whose values are all within `[-0.5, 0.5]` except for one outlier at 40. What happens to the rest of the weights, and what are two ways to mitigate it?
4. When would you choose dynamic over static quantization, and what does static quantization need that dynamic does not?
5. The wide model's AUC went *up* by 0.0005 after quantization. Should you celebrate?
6. Your quantized model passes the accuracy gate on the aggregate test set. What else would you check before shipping, given what Week 11 will teach about slices?

<details>
<summary>Answers</summary>

1. Fusing avoids writing the intermediate result to memory and reading it back, saving memory traffic and a kernel launch. The arithmetic is identical; only the order of memory operations changes, so any difference is floating-point rounding.
2. The optimiser may have chosen hardware-specific rewrites (layout changes, CPU-specific kernels) that are invalid or slow on a different CPU or provider; the ORT docs warn that offline-optimised models must be used on the same hardware, providers and options. Ship the original ONNX model and let the runtime optimise at load, or produce the optimised artifact per target in CI.
3. With one outlier, the range is about `[-0.5, 40]`, so the step is about 0.16, which is bigger than most of the weights. Most weights round to the same one or two integers. Mitigations: per-channel quantization (one scale per output channel limits the outlier's damage to one row), clipping with a percentile or entropy calibration, or keeping that layer in float32 (selective quantization).
4. Dynamic: when you have no representative calibration data, when activation ranges vary a lot between inputs (as in transformers and recurrent networks), or when you want the simplest process. Static needs a calibration dataset representative of production, plus a decision about the calibration method; in return it is faster.
5. No. It is within the noise of the evaluation (the Day 17 bootstrap suggested a difference of a few thousandths is noise on 4,000 rows). The right reading is "no measurable loss", not "improvement".
6. Per-slice quality (runner OS, repository, new authors): an average can hide that the quantized model loses accuracy on a rare group. Also check calibration of the probabilities (Brier score) if the probability itself is shown to people, and the tail of per-row differences.

</details>

### Journal prompt

In `ml-lab/journal/day-044.md`: *"For the model I will ship, which of these applies: it is too slow, too big, too expensive, or none of them? What would 'good enough' look like in numbers, and would quantization move me toward it on my target hardware?"*

### Study with NotebookLM

Add to your Week 9 notebook:

- this session file,
- [`quantize.py`](../../../labs/week_09/quantize.py), [`bench.py`](../../../labs/week_09/bench.py) and [`day_044_optimize_quantize.py`](../../../labs/week_09/day_044_optimize_quantize.py) (upload the files),
- the ORT [graph optimizations](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html) and [quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) pages (as URLs).

Prompts to run:

1. "Explain the affine quantization formula with a numeric example for a tensor with min −1.2 and max 3.4, for both uint8 and int8."
2. "Summarise the ORT guidance on QDQ versus QOperator, U8S8 versus S8S8, and the AVX2 saturation caveat as a decision table."
3. "Design a benchmark protocol for an inference service: warm-up, iterations, percentiles, thread pinning and noise control. What would invalidate the results?"

## Stretch goals (optional)

- Use `onnxruntime.quantization.shape_inference.quant_pre_process` before quantizing, as the docs recommend. Does the quantized graph change?
- Switch `quantize_static_int8` to `QuantFormat.QOperator` and list the operators. Which operators appear? (In a trial run the graph contained `QGemm` and `QLinearSigmoid` nodes.)
- Try `reduce_range=True` and U8U8 activations and weights. Which combination gives the best label agreement on your CPU?
- Use `onnxruntime.quantization.qdq_loss_debug` to find the layer that contributes most error.
- Run the benchmark with `intra_op_num_threads=1`, 2, 4 and plot batch-1024 latency. Which quantization variant scales with threads?

## Further reading

- ONNX Runtime, [Graph optimizations](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html) and [Quantize ONNX models](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
- B. Jacob et al., [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877) (CVPR 2018), the paper behind the affine scheme.
- H. Wu et al., [Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation](https://arxiv.org/abs/2004.09602) (NVIDIA, 2020), a practical comparison of calibration methods.
- ONNX Runtime, [Tune performance](https://onnxruntime.ai/docs/performance/tune-performance/).
- Hugging Face, [Quantization concepts](https://huggingface.co/docs/optimum/concept_guides/quantization). Optimum is not installed in this course (it pins an older `transformers`), but its concept guide is a good read.

## New terms

**Graph optimization**, operator fusion, constant folding, **quantization**, **INT8**, scale and zero point, **dynamic quantization**, **static quantization** (post-training quantization, PTQ), **calibration**, QDQ (Quantize–DeQuantize), QOperator, quantization-aware training (QAT), VNNI, tail latency (p50/p95/p99)
