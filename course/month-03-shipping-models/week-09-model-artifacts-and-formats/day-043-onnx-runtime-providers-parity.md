# Day 43 — ONNX Runtime: execution providers (CPU, CUDA, TensorRT, DirectML), output-parity testing

> **Month 3 · Week 9 · Session 43 of 120** · ~2 hours
> **Prerequisites:** Day 42 (ONNX export; `logreg.onnx`, `hgb.onnx`, `mlp_full.onnx`)
> **You will leave with:** a clear model of how ONNX Runtime (ORT) assigns graph nodes to hardware back ends, a startup check that stops a service silently falling back to the CPU, and a **parity test** with an explicit tolerance policy, including the case where a perfectly good tree model *fails* a strict test for a reason you can explain.

## Learning objectives

- **Explain** what an **execution provider** (EP) is, how ORT partitions a graph across providers, and what happens when a requested provider is missing.
- **Select** and configure providers in Python, and write a startup assertion for the provider you expect in production.
- **Describe** accurately what the CUDA, TensorRT, DirectML and CPU providers are for, and the main operational differences (engine build time, precision, platform, packaging).
- **Tune** a CPU session (threads, execution mode), profile it, and read the profile.
- **Design** a parity test between a reference implementation and an ONNX Runtime model, with tolerances that mean something.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:50 | Learn | The runtime, execution providers, the provider matrix, session options, parity testing |
| 0:50–1:45 | Build | Inspect providers, force a fallback, profile, stamp metadata, parity-test three models |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Yesterday `mlp_full.onnx` matched PyTorch to about `1.2e-7`. Why is that the *expected* size of the difference between two correct implementations, and not zero?
2. What is the difference between the ONNX **IR version** and an **opset**?
3. Name two things in Day 42's export that would make a parity test fail even though the model is "the same".

<details>
<summary>Answers</summary>

1. Both compute in float32, which has about 7 significant decimal digits (relative step about `1.2e-7`). Different libraries accumulate sums in a different order, and floating-point addition is not associative. The results differ in the last bit or two.
2. The IR version is the version of the file structure. The opset versions the operators' semantics and signatures; they are separate numbers.
3. A static batch dimension (only the export-time shape works), forgetting `model.eval()` so dropout is active, or different preprocessing between training and the graph (for example, an indicator column added during training but missing at conversion).

</details>

## Learn (40 min)

### The runtime in one picture

**ONNX Runtime** (ORT) is Microsoft's open-source engine for executing ONNX models. You give it a file; it returns an `InferenceSession` you call with a dictionary of input arrays. Inside, it does what a compiler and a scheduler do:

1. **Load and validate** the graph (IR and opset check).
2. **Optimise** the graph (Day 44): constant folding, node fusion.
3. **Partition** the graph among **execution providers** in the priority order you gave.
4. **Prepare kernels** for each node on its provider and allocate memory.
5. **Run**: execute the nodes in dependency order (sequentially, or in parallel across independent branches).

An **execution provider** is a pluggable back end that knows how to run a set of operators on one kind of hardware. The CPU provider is always built in; others are separate libraries. ORT asks each provider, in priority order, "which of these nodes can you run?" (the C++ method is `GetCapability`), assigns those nodes, and hands what is left to the next provider. Because the CPU provider supports the full operator set, it is the **universal fallback**: this is why a session still works when an accelerator lacks one operator.

Your analogies: providers are like **container runtimes behind the CRI** (runc, gVisor, Kata) or **device plugins**: one API for the caller, different back ends with different capabilities. They break at one point: nobody tells you when `runc` quietly runs your workload with fewer features. ORT *will*, as you are about to see, quietly run on the CPU.

### The provider matrix

What a provider is and when you would use it. ORT's documentation lists many; these are the ones you will meet.

| Provider (name string) | Hardware | What it does | Operational notes |
| --- | --- | --- | --- |
| **CPU** (`CPUExecutionProvider`) | Any CPU | Reference kernels, using SIMD (single instruction, multiple data) instructions such as AVX2 and AVX-512 where available, multi-threaded | Always available. Often the right answer for small and tabular models, and for latency-insensitive batch work |
| **CUDA** (`CUDAExecutionProvider`) | NVIDIA GPUs | Per-operator kernels on the GPU through CUDA and cuDNN (the CUDA Deep Neural Network library) | Needs the `onnxruntime-gpu` package, a matching CUDA and cuDNN major version, and a recent driver. Inputs must be copied to GPU memory unless you use **IO binding** to keep them there. The ORT docs give a version table; check it before you build an image |
| **TensorRT** (`TensorrtExecutionProvider`) | NVIDIA GPUs | Hands whole *subgraphs* to NVIDIA TensorRT, which builds an optimised **engine** for your exact GPU, with options for FP16 and INT8 | The first session build can take minutes, so enable the **engine cache** (and a timing cache) and ship it, or warm it at startup. Engines are tied to the GPU architecture and TensorRT version. Register CUDA after TensorRT so unsupported nodes land on CUDA rather than the CPU |
| **DirectML** (`DmlExecutionProvider`) | Any DirectX 12 GPU on **Windows** (NVIDIA, AMD, Intel, Qualcomm) | Runs operators on the GPU via Microsoft's DirectML library | Windows only. The docs say DirectML is in *sustained engineering*: supported, but new Windows development moved to Windows ML. It supports up to ONNX opset 20 (per its docs), so it is not the target for models exported at newer opsets |
| **OpenVINO**, **CoreML**, **QNN**, **XNNPACK**, **WebGPU**, **MIGraphX** | Intel CPU/GPU/NPU, Apple devices, Qualcomm NPUs, mobile and ARM CPUs, browsers, AMD GPUs | Same pattern: hand sub-graphs to a vendor library | Mostly edge and client deployments. AMD's older ROCm provider is marked deprecated in the docs in favour of MIGraphX |

Two points for an infrastructure engineer:

- **Packaging is the real constraint.** `pip install onnxruntime` is the CPU wheel. `onnxruntime-gpu` is a *different package*, and a different CUDA major version needs a different build. In this lab's CPU wheel, `ort.get_available_providers()` returns `['AzureExecutionProvider', 'CPUExecutionProvider']`, even though `ort.get_all_providers()` lists 19 names, including CUDA, TensorRT and DirectML. "Known to the library" is not "built into this binary". Install the wrong wheel and you do not get an error; you get the CPU.
- **A GPU in the pod is not enough.** The container needs the CUDA libraries that match the ORT build, and the node needs a compatible driver. This is the same dependency matrix as for any CUDA container, but ORT adds its own version table.

### Silent fallback and the startup assertion

Ask for a provider that is not available and ORT prints a warning and carries on:

```text
asked for [CUDA, CPU] -> session uses: ['CPUExecutionProvider']
```

A warning in a log is easy to miss; the service passes its health checks and runs at CPU speed. The remedy is the same habit as asserting a feature flag at startup:

```python
def assert_providers(session, expected_first):
    actual = session.get_providers()
    if actual[0] != expected_first:
        raise RuntimeError(f"expected {expected_first}, got {actual}")
```

Run it at startup and again as a readiness-probe precondition. Better still, *log the providers and the ORT version* in every service and export them as a metric label, so a fleet can be queried for "which pods are running on the CPU?".

Partial placement is a second silent failure. A GPU session can place most nodes on the GPU and a few on the CPU; each boundary adds a memory copy. ORT logs these assignments at verbose level. Use the profiler and the verbose log when GPU performance disappoints.

### Session options

`onnxruntime.SessionOptions` controls the runtime. The ones that matter on the CPU:

| Option | What it does | Guidance |
| --- | --- | --- |
| `intra_op_num_threads` | Threads used *inside* one operator (for example, a large matrix multiply). Default `0` means ORT chooses (about the number of physical cores) | In a container, set it explicitly to the CPU *limit*, or ORT may start more threads than your cgroup quota allows and be throttled |
| `inter_op_num_threads` | Threads that run independent graph branches in parallel; only used with `ExecutionMode.ORT_PARALLEL` | Leave at the default for sequential execution, which is right for most small graphs |
| `execution_mode` | `ORT_SEQUENTIAL` (default) or `ORT_PARALLEL` | Parallel helps only for graphs with many independent branches |
| `graph_optimization_level` | How aggressively to rewrite the graph (Day 44) | Defaults to `ORT_ENABLE_ALL` |
| `enable_profiling` | Writes a JSON trace of every node's time | Use it for investigation, not production |

The container point is the one that bites: Linux reports all host cores to a process in a pod, but the cgroup CPU quota throttles it. A thread pool sized to 64 cores in a pod limited to 2 gives you context-switch overhead and latency spikes.

### Profiling

With `enable_profiling = True`, ORT produces a Chrome-trace-format JSON file (open it in `chrome://tracing` or Perfetto). In the lab you will sum kernel time per operator. For the fused MLP graph, the interesting rows are the preprocessing operators (`Concat`, `Scaler`, `OneHotEncoder`) taking about as long as the neural network itself (`FusedGemm`): the model is so small that *input handling dominates*. This is a general lesson. Measure before optimising the part that sounds important.

### Parity testing: "same model, different runtime"

Whenever a model crosses a boundary (exporter, runtime, precision, hardware), test that it still computes the same function. The principles:

1. **Compare outputs, on real data, not random noise.** Use the held-out test set so the test also covers realistic categories, missing values and the extremes.
2. **Use tolerances sized to the source of difference.** Same precision, different library: `atol` around `1e-5` to `1e-6` on probabilities. Lower precision (FP16, INT8): much larger, and then compare *decisions and metrics* rather than values (Day 44).
3. **Test at several batch sizes.** Kernels are often specialised by size (Day 42).
4. **Compare what the user sees.** Two layers: the raw probability, and the thresholded label (the decision), plus the change in the headline metric (AUC, area under the ROC curve).
5. **Make the policy explicit and code-reviewed.** A tolerance is a contract. The lab's `compare_probabilities` returns a report with the maximum and 99th-percentile absolute difference, the share of rows beyond tolerance, label agreement and the AUC change, and a pass/fail with a reason.

A subtle point: **a parity test can fail without anyone having made a mistake**. That is the next section.

### Why the tree model fails a strict test

When you run the three models through the strict policy (`atol=1e-5` on every row; labels must agree 100%), two pass and one fails:

```text
model       max|d|    p99|d|  rows>1e-5  labels agree      dAUC  verdict
logreg    1.14e-07  7.45e-08      0.00%        1.0000  +0.0e+00  PASS
hgb       6.99e-02  2.33e-02     15.32%        0.9988  -3.5e-04  FAIL
mlp       1.19e-07  7.45e-08      0.00%        1.0000  +0.0e+00  PASS
```

The histogram gradient-boosting model (`hgb`) differs by as much as 0.07 on some rows, and 15% of rows differ by more than `1e-5`. Is the converter wrong? The lab proves it is not, by running scikit-learn **against itself**: feed scikit-learn's own `predict_proba` the *same inputs rounded to float32*, which is exactly what ONNX does with `FLOAT` inputs, and you get the same gap (max `6.99e-02`, 14.85% of rows).

The explanation is the **thresholds**. A decision tree compares a feature to a stored threshold (`lines_added <= 41`). Histogram gradient boosting chooses thresholds *at observed data values*. If a data value is exactly the threshold in float64 but gets rounded to float32 (or the threshold itself is rounded), the comparison can flip, and the row falls into a different leaf. In the lab, 2 of the 39 thresholds for `lines_added` sit exactly on observed values; the same happens for `lines_deleted`, `author_tenure_days` and the derived `log_churn`. Linear models and MLPs are *continuous* functions of their inputs, so rounding moves their outputs by `1e-7`; trees are *step functions*, so a rounding error can move a row to a different step.

What to do about it is a policy decision, not a bug fix:

- Recognise the cause: the difference is float32 input rounding on discontinuities, not conversion error.
- Use a policy suited to trees: allow a small fraction of rows to differ, require nearly all labels to agree, and require the AUC change to be negligible. In the lab, `max_frac_over_atol=0.20`, `min_label_agreement=0.995` and `max_auc_drop=0.001` pass (labels agree on 99.88% of rows; AUC moves by −0.00035).
- Or try to avoid the problem: train the tree model on features already rounded to float32, so that thresholds and inputs live in the same number system. This is a stretch goal below; check that it works before relying on it.

> **In production:** write the parity policy per model *type* and keep it in the repository next to the model. "Strict for continuous models, statistical for trees and quantised models" is a reasonable default, and the policy change should be reviewed like any other threshold change.

## Build (55 min)

Run [`labs/week_09/day_043_onnxruntime.py`](../../../labs/week_09/day_043_onnxruntime.py). It trains and exports the three models (about a minute) and then walks through four sections. Helpers: [`parity.py`](../../../labs/week_09/parity.py), [`bench.py`](../../../labs/week_09/bench.py).

```bash
uv run python labs/week_09/day_043_onnxruntime.py 2>&1 | grep -v "^\[torch.onnx\]"
```

### Step 1 — Providers: what is installed, what you asked for, what you got (10 min)

```text
device: CPU
available providers: ['AzureExecutionProvider', 'CPUExecutionProvider']
all providers this ORT knows about: 19
asked for [CUDA, CPU] -> session uses: ['CPUExecutionProvider']
startup check fired: expected CUDAExecutionProvider, got ['CPUExecutionProvider']
```

Note what is *not* there: no error was raised for asking for CUDA. Your host has no GPU, so this is the situation your service will be in if someone deploys a GPU image's configuration onto a CPU node. The assertion helper turns that silent fallback into a crash at start-up, where it belongs.

> **Not executed in the reference run:** CUDA, TensorRT and DirectML execution require an NVIDIA GPU (CUDA, TensorRT) or Windows with a DirectX 12 GPU (DirectML), plus the `onnxruntime-gpu` or DirectML builds. The reference host has none of these. Expected behaviour is per the ORT docs for [CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html), [TensorRT](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html) and [DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html). The lab runs the *fallback and assertion* path for real. For GPU work, try a free Google Colab or Kaggle GPU notebook with `pip install onnxruntime-gpu`, and re-run Step 1 expecting `CUDAExecutionProvider` first.

On a GPU machine, the provider list with options looks like this (taken from the TensorRT provider docs):

```python
providers = [
    ("TensorrtExecutionProvider", {"trt_fp16_enable": True, "trt_engine_cache_enable": True,
                                   "trt_engine_cache_path": "/models/trt_cache"}),
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]
sess = ort.InferenceSession("model.onnx", providers=providers)
```

### Step 2 — Session options and profiling (10 min)

```text
defaults: intra_op threads = 0 (0 = ORT chooses), execution_mode = ORT_SEQUENTIAL , graph_optimization_level = ORT_ENABLE_ALL
profile: total kernel time per op across 20 runs of 4,000 rows (ms):
  FusedGemm             21.9
  Concat                13.3
  Scaler                12.7
  OneHotEncoder         10.2
  Gemm                   2.2
  ...
```

The three preprocessing operators together (about 36 ms) cost more than the neural network (about 24 ms). `FusedGemm` is ORT's graph optimiser at work: it merged `Gemm` + `Relu` into one kernel. You will see the optimiser at work on Day 44. Open the profile JSON the script leaves in `labs/week_09/output/day43/` in Perfetto (`ui.perfetto.dev`) if you want to see the timeline.

Experiment: set `intra_op_num_threads` to 1 and then to 8 in the script and rerun the timing at batch sizes 32 and 4,000. Write down where thread count helps and where it does not; with a 4,737-parameter network, expect the answer to be 'not much'.

### Step 3 — Provenance inside the file (5 min)

The script writes four key-value pairs into the model's `metadata_props` and reads them back through ORT:

```text
read back through ORT: {'feature_contract': 'labs.week_09.features.MODEL_INPUTS', 'training_data': '...', 'model_version': '0.3.0', 'model_name': 'build-failure-predictor'}
```

The metadata travels with the file, so a service can log *which model* it loaded. Day 45 uses this for packaging.

### Step 4 — Parity (25 min)

This produces the table in the Learn section. Work through it:

1. **`logreg` and `mlp` pass strictly**, with maximum differences near `1.1e-7`.
2. **`hgb` fails the strict policy** with the reason spelled out in the report:
   `15.32% of rows differ by more than 1e-05 (allowed 0.00%); label agreement 0.9988 < 1.0`.
3. The script then runs **scikit-learn on float32-rounded features** to show that scikit-learn disagrees with *itself* by the same amount. This is the evidence that the converter is not at fault.
4. Under the tree policy the same comparison passes: `tree policy : ok -> passed = True`.

Now be the reviewer. Open [`parity.py`](../../../labs/week_09/parity.py) and answer: if the tolerance were `atol=1e-1`, would the test still catch a *useful* bug, such as ONNX computing the wrong class? What other signal in the report would catch it? (Label agreement and AUC change.)

Finally, change one thing deliberately, for example re-export `mlp` with `model.train()` (dropout on), and watch the strict policy catch it. Parity tests are only worth having if you have seen them fail.

## Reflect (15 min)

### Check your understanding

1. Your service starts on a GPU node but latency is 20× worse than in staging. List three checks, in order, to find out whether it is running on the GPU.
2. Why register `CUDAExecutionProvider` *after* `TensorrtExecutionProvider` rather than omitting it?
3. A pod limited to 2 CPUs runs on a 64-core node. What is the risk of leaving `intra_op_num_threads` at its default, and what do you set it to?
4. Why can a tree model fail a strict parity test with no conversion error, and why do linear models and MLPs not?
5. Choose tolerances (value tolerance, label agreement, metric change) for: (a) an FP32 MLP exported to ONNX, (b) the same MLP quantised to INT8, (c) a gradient-boosted tree model. Justify each in one line.
6. The TensorRT provider's first request takes 90 seconds. Is that a bug? What would you change in the deployment?

<details>
<summary>Answers</summary>

1. (a) Log `session.get_providers()` at startup and check it lists CUDA/TensorRT first, with the ORT version. (b) Verify the image has `onnxruntime-gpu` (not `onnxruntime`) and CUDA and cuDNN libraries matching that build; check the driver. (c) Look at node placement with verbose logging or the profiler for nodes falling back to CPU, and for host-to-device copies per request (use IO binding).
2. TensorRT only takes the subgraphs it supports. Nodes it rejects fall to the next provider in the list; if there is no CUDA provider they land on the CPU, adding copies. CUDA catches the remainder on the GPU.
3. ORT sizes its thread pool from the CPUs it detects, and a pod normally sees all of the node's cores. Whether the detected count respects your cgroup quota depends on the version, so do not rely on it: an oversubscribed pool gets throttled by the quota and causes latency spikes. Set `intra_op_num_threads` to the CPU limit (or just below it), and test.
4. A tree is a step function: it compares an input to a stored threshold. Float32 rounding of inputs (or thresholds) can flip a comparison for rows that lie on a threshold, and the row takes a different path, changing its probability by a whole leaf value. Linear models and MLPs are continuous, so a `1e-7` input change produces roughly a `1e-7` output change.
5. (a) `atol` about `1e-5`, 100% label agreement, AUC change 0: same precision, only accumulation order differs. (b) Value tolerance is meaningless; use label agreement of at least 98%, AUC change within a small bound (for example 0.002), and inspect the tail of per-row differences. (c) Allow a small fraction of rows (a few percent to 20%) over a loose `atol`, label agreement of at least 99.5%, AUC change at most 0.001.
6. Not a bug. TensorRT builds an engine for your GPU on first use. Enable the engine cache and timing cache, pre-populate the cache in the image (or on a persistent volume) for a known GPU type, and warm the session before marking the pod ready. Remember that engines are specific to the GPU architecture and TensorRT version.

</details>

### Journal prompt

In `ml-lab/journal/day-043.md`: *"Which execution provider would I choose for the model I plan to ship, and why? Write the startup assertion, the readiness condition and the metric that would alert me if production silently fell back to the CPU."*

### Study with NotebookLM

Add to your Week 9 notebook:

- this session file,
- [`parity.py`](../../../labs/week_09/parity.py) and [`day_043_onnxruntime.py`](../../../labs/week_09/day_043_onnxruntime.py) (upload the files),
- the ORT [execution providers](https://onnxruntime.ai/docs/execution-providers/), [CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) and [TensorRT](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html) pages (as URLs).

Prompts to run:

1. "From these ORT docs, produce a checklist for deploying an ONNX model on a CUDA node pool in Kubernetes: image contents, driver, ORT package, provider options, warm-up, and health checks."
2. "Explain IO binding and when it matters, with a worked example of the copies avoided."
3. "Quiz me on the TensorRT provider: engine cache, timing cache, FP16 and INT8 options, dynamic shape ranges. Mark my answers against the docs."

## Stretch goals (optional)

- Make `parity.py` also accept a `rtol` and compare using `numpy.allclose` semantics. When is relative tolerance wrong for probabilities near zero?
- Re-train `hgb` on features rounded to float32 (`X.astype("float32").astype("float64")`) and re-run the parity test with the strict policy. Does it pass? What have you changed about training?
- Run the profile with `ExecutionMode.ORT_PARALLEL` and `inter_op_num_threads=4`. Does a linear chain of `Gemm`s benefit?
- On a Colab GPU, install `onnxruntime-gpu`, re-run Step 1, and time `mlp_full.onnx` on CUDA vs CPU for a batch of 1 and a batch of 4,096. At what batch size does the GPU win for *this* tiny model?

## Further reading

- ONNX Runtime, [Execution providers](https://onnxruntime.ai/docs/execution-providers/) and the [CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html), [TensorRT](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html) and [DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) pages.
- ONNX Runtime, [Tune performance](https://onnxruntime.ai/docs/performance/tune-performance/) (threads, IO binding, profiling).
- ONNX Runtime, [Profiling tools](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html).
- ONNX Runtime, [Python API reference](https://onnxruntime.ai/docs/api/python/api_summary.html) (`InferenceSession`, `SessionOptions`).
- D. Goldberg, [What every computer scientist should know about floating-point arithmetic](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) (1991).

## New terms

**ONNX Runtime (ORT)**, **execution provider (EP)**, graph partitioning, **fallback**, CUDA, **TensorRT**, DirectML, IO binding, engine cache, intra-op and inter-op threads, profiling, **parity test**, tolerance (`atol`/`rtol`), float32 rounding, step function (tree threshold)
