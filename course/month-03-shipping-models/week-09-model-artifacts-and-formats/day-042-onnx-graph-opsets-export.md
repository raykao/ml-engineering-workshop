# Day 42 — ONNX: the graph intermediate representation (IR), opsets, exporting from PyTorch and scikit-learn

> **Month 3 · Week 9 · Session 42 of 120** · ~2 hours
> **Prerequisites:** Day 41 (what is in a model file; pickle risk)
> **You will leave with:** a PyTorch network and a scikit-learn pipeline (with categorical features) exported to **ONNX** (Open Neural Network Exchange), a fused "raw columns in, probability out" graph, and a verified numerical match against the originals (about 1e-7).

## Learning objectives

- **Describe** an ONNX model as a protobuf: graph, nodes, initializers, inputs and outputs, opset imports, IR version and metadata.
- **Distinguish** the IR version from the operator-set (opset) version, and explain what an opset domain is.
- **Export** a PyTorch model with the current default (dynamo-based) exporter, make the batch dimension dynamic, and compare it with the deprecated TorchScript exporter.
- **Convert** a scikit-learn pipeline that has one-hot encoding with `skl2onnx`, and explain what the converter refuses and why.
- **Verify** that the exported graph agrees numerically with the source model.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:50 | Learn | What ONNX is, IR vs opset, exporters, dynamic shapes, converters and their limits |
| 0:50–1:45 | Build | Export, break, and fix: static vs dynamic batch, legacy vs dynamo, skl2onnx, merge pipeline |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Yesterday's `torch.load(weights_only=True)` succeeded on a tensor checkpoint. What was still missing before you could run the model in another process?
2. Why is "the model" in a scikit-learn pipeline harder to move to another language than a PyTorch `state_dict`?
3. In one sentence each: what are the weights, the architecture and the preprocessing for the Month 3 network?

<details>
<summary>Answers</summary>

1. The architecture: Python code that defines the module (plus the preprocessing that produces its inputs and the Python environment to run it).
2. The pipeline is a pickled Python object graph; there is no declarative description of the computation and no separate weights file. Every consumer needs Python and the same library versions.
3. Weights: the six tensors (4,737 numbers). Architecture: Linear 40→64, ReLU, Linear 64→32, ReLU, Linear 32→1 (dropout in training only). Preprocessing: one-hot encode four categoricals, impute and scale sixteen numerics, giving the 40 inputs.

</details>

## Learn (40 min)

### Why an interchange format?

A trained model is a *computation*: a directed graph of mathematical operations on tensors. PyTorch, TensorFlow and scikit-learn each describe that computation in their own Python objects. If you want to run it somewhere else (a C++ service, a phone, a browser, a GPU inference server, a CPU-only sidecar with no Python), you need a **portable, declarative description of the computation**, and a runtime that executes it.

**ONNX** (Open Neural Network Exchange) is that description. It is an open specification, governed under the Linux Foundation, for:

1. a **file format** (a Protocol Buffers message), and
2. a **standard operator library**: `Gemm`, `Relu`, `Conv`, `Softmax`, `OneHotEncoder`, … with exact semantics.

The analogy for you: ONNX is to models what **OCI image and runtime specs** are to containers, or what WebAssembly is to programs. Many producers (PyTorch, scikit-learn, TensorFlow, XGBoost), many consumers (ONNX Runtime, TensorRT, OpenVINO, CoreML converters, browsers). The contract in the middle is the graph plus operator semantics. Where the analogy breaks: unlike an OCI image, an ONNX file contains no code and no filesystem. It cannot "do" anything beyond the operators it names, which is exactly why it is safe to load (Day 41).

### What is inside an `.onnx` file

An ONNX file is a serialised `ModelProto`. Conceptually:

```text
ModelProto
├── ir_version            # version of the *file format* (e.g. 10)
├── opset_import[]        # (domain, version) pairs: which operator-set versions the graph uses
├── producer_name/version # who wrote it, e.g. "pytorch 2.16.0+cpu"
├── metadata_props[]      # free-form key/value strings (we use them on Day 43 and 45)
└── graph (GraphProto)
    ├── input[]  / output[]     # named, typed, shaped values (shape dims can be symbolic: "batch")
    ├── initializer[]           # the weights and other constants
    └── node[]                  # operator applications in topological order: op_type, inputs, outputs, attributes
```

There is no control flow you have to interpret as code; the graph is a dataflow DAG (directed acyclic graph) of tensor operations (with a few structured operators such as `If` and `Loop`). To a Kubernetes person it resembles a manifest more than a program: it says *what*, the runtime decides *how*.

### IR version vs opset: two different version numbers

This confuses everyone once.

| Version | What it versions | Who cares |
| --- | --- | --- |
| **IR version** (`ir_version`) | The structure of the protobuf itself (how graphs, tensors, attributes and functions are encoded) | The ONNX parser in your runtime |
| **Opset version** (`opset_import`) | The semantics and signatures of the **operators** (e.g. `Softmax` changed behaviour between opset 11 and 13) | The runtime's kernel implementations, and any converter |

Operators live in **domains**. The default domain `ai.onnx` holds the neural-network operators; `ai.onnx.ml` holds classical-ML operators (`OneHotEncoder`, `LinearClassifier`, `TreeEnsembleClassifier`, `Scaler`, …). Vendors add domains such as `com.microsoft` for operators ONNX Runtime has fused or added. A model declares which version of each domain it needs, and a runtime refuses a model whose opset is newer than it supports. Think of it as API versioning with the operator as the endpoint: a graph at opset 20 is a client written against v20 of the API.

Choose the opset by what your *runtime* supports and what your operators need; later opsets give you newer operators and more precise semantics, older ones run on more runtimes. In this month's lab the PyTorch exporter writes **IR 10, opset 20**, the scikit-learn converter writes `ai.onnx` opset 11 plus `ai.onnx.ml` opset 1, and ONNX Runtime 1.32 happily runs both.

### Exporting from PyTorch: two exporters

PyTorch has to *capture* the computation, because a `nn.Module` is arbitrary Python. There are two ways:

| | **TorchScript exporter** (legacy) | **dynamo exporter** (current default) |
| --- | --- | --- |
| API | `torch.onnx.export(model, args, path, dynamo=False)` | `torch.onnx.export(model, args, path)`; same function with `dynamo=True`, the default in torch 2.16 |
| Capture mechanism | `torch.jit.trace`/`script` | `torch.export` (graph capture with PyTorch's compiler stack, "Dynamo") |
| Dynamic dimensions | `dynamic_axes={"x": {0: "batch"}}` | `dynamic_shapes={"x": {0: "batch"}}` (the `torch.export` API) |
| Status in torch 2.16 | **Deprecated**: warns "will be removed", still works | Maintained; returns an `ONNXProgram` |
| Output | writes the file | writes the file *and* returns an object you can optimise, save, or run for verification |

Two behaviours in the lab are worth knowing before you hit them in a pipeline:

1. **The default is `external_data=True`.** `torch.onnx.export(..., "model.onnx")` writes `model.onnx` *and* a sidecar `model.onnx.data` that holds the weights, even for a 19 KB network. The reason is the protobuf 2 GB limit on a single message; for big models you must use external data. For small models it is a trap: if you copy only the `.onnx`, the model fails to load. Pass `external_data=False` to get one self-contained file, as the lab helper does.
2. **Shapes are baked in unless you say otherwise.** Export with an example batch of 8 and you get a graph whose input is `[8, 40]`. The lab shows ONNX Runtime rejecting a batch of 3: `Got invalid dimensions for input: features ... Expected: 8`. Declare the batch axis dynamic with `dynamic_shapes`. The key is the *name of the `forward` argument* (`x` for our module), not the ONNX input name.

> **In production:** export with a dynamic batch dimension, then test with a batch size you did not export with (1, an odd number, and your largest). A model that only works at the exact export-time shape is the commonest "works in the notebook, fails in the pod" bug.

The dynamo exporter also runs graph optimisations by default (`optimize=True`) and supports `verify=True` for an inline numerical check. As a rule: use the default exporter for new work, and reach for `dynamo=False` only when you have a model it cannot yet capture, knowing the legacy path is on its way out.

What the exporter can fail on: data-dependent Python control flow (an `if tensor.sum() > 0:`), unsupported operators, and dynamic shapes that the model's code constrains in ways `torch.export` cannot prove. Fixes are the same as for `torch.compile`: remove the data-dependent branch, or provide custom translations for operators the exporter does not know.

### Exporting from scikit-learn: `skl2onnx`

Classical-ML models convert with `skl2onnx` (the sklearn-onnx project). Unlike PyTorch capture, it works by **translating a fitted estimator into operators**: `StandardScaler` becomes `Scaler`, `OneHotEncoder` becomes `OneHotEncoder`, `LogisticRegression` becomes `LinearClassifier`, a histogram gradient-boosting model becomes `TreeEnsembleClassifier`. You must tell it the **input signature**: each input's name, element type and shape.

For our dataset that signature is twenty `(N, 1)` inputs: four `string` columns (`repo`, `language`, `runner_os`, `branch_type`) and sixteen `float` columns. The result is a *pipeline in one file*: raw columns in, `label` and `probabilities` out. A client does not need scikit-learn, pandas or Python.

Limits you will meet, all demonstrated in the lab:

- **Arbitrary Python has no operator.** `FunctionTransformer(lambda a: a * 2)` is refused (`FunctionTransformer is not supported unless the transform function is None`). The fix is to move that logic *out* of the model and treat it as a documented feature contract (below), or to express it as supported transformers.
- **Some transformer options are not supported.** `SimpleImputer(add_indicator=True)` appends indicator columns, and the converter's shape accounting fails (`Mismatch between expected shape [None, 2] and model (., 4)`). The Month 1 pipeline used this option; the Month 3 pipeline makes the indicator an explicit feature (`cache_hit_missing`) instead.
- **The converter version matters.** `skl2onnx` supports a specific range of scikit-learn versions, so treat the pair as a pinned dependency and *test the conversion in CI*. Conversion failure is a build failure, not a deployment surprise.
- **Floating-point differences are real.** ONNX models evaluate in `float32` (the lab shows this matters for tree models on Day 43).
- **Output format.** By default, classifiers' probabilities come back as a list of dictionaries (ZipMap). The lab sets `zipmap=False` so you receive a plain `(N, 2)` tensor.

### The feature contract: what is inside the graph and what is not

The Month 1 pipeline created four engineered features (`log_churn`, `big_change_no_tests`, and others) in a pandas function before the scikit-learn pipeline. Pandas code cannot become ONNX operators. Rather than lose it, the Month 3 lab implements those features once, in NumPy only, in [`features.py`](../../../labs/week_09/features.py), and **both training and serving import that same file**. The ONNX graph starts at the 20 model inputs. This is the classic **training–serving skew** defence: one implementation, imported twice, rather than two that drift apart.

Three boundaries to draw explicitly for every model you ship:

| Boundary | In this lab | Alternative |
| --- | --- | --- |
| Raw request → engineered columns | Python/NumPy `featurize_frame`, shared by training and serving | Compile into the graph (works for simple arithmetic) or move into a feature store |
| Engineered columns → probability | **Inside the ONNX graph** (impute, one-hot, scale, model) | Keep preprocessing out and ship it separately (risks skew) |
| Probability → decision | Application code, using the threshold from the model card | Embed in the graph (rarely worth it) |

### Merging two graphs

For the PyTorch model, the exported graph starts *after* preprocessing (it takes the 40-wide dense matrix). To have "raw columns in, probability out" like the scikit-learn pipeline, convert the preprocessing separately with `skl2onnx` and **compose** the two graphs with `onnx.compose.merge_models`. The lab's `merge_preprocessing_and_mlp` helper does this; two subtleties are handled for you (the two models must agree on `ir_version`, and the converter's opset must be upgraded to match the torch graph's opset 20 using `onnx.version_converter`).

## Build (55 min)

Everything below is [`labs/week_09/day_042_export_onnx.py`](../../../labs/week_09/day_042_export_onnx.py), with helpers in [`onnx_tools.py`](../../../labs/week_09/onnx_tools.py). Run it end to end first, then work through the sections.

```bash
uv run python labs/week_09/day_042_export_onnx.py 2>&1 | grep -v "^\[torch.onnx\]"
```

The `grep` hides the exporter's progress lines. (Your versions of `torch`, `onnx` and `onnxruntime` print on the first line: the reference run used torch 2.16.0, onnx 1.24.0 and onnxruntime 1.32.0.)

### Step 1 — Export the MLP and break it (15 min)

The script wraps the MLP in a `ProbabilityHead` (so the graph returns probabilities, not logits), exports with a static and then a dynamic batch, and runs both in ONNX Runtime:

```text
mlp_static.onnx -> ['features: FLOAT[8, 40]'] ['probability: FLOAT[8]']
mlp_dynamic.onnx -> ['features: FLOAT[batch, 40]'] ['probability: FLOAT[batch]']
static graph, batch of 3: [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input: features for | Expected: 8
dynamic graph, batch of 3 -> (3,)
```

Read the two input shapes. The only difference between the files is the symbolic `batch` dimension. Then:

```text
external_data=True  -> ['mlp_sidecar.onnx', 'mlp_sidecar.onnx.data']
external_data=False -> ['mlp_dynamic.onnx']
```

Check it yourself: `ls -l labs/week_09/output/day42/`. Try loading only `mlp_sidecar.onnx` from another directory and see what ONNX Runtime says.

### Step 2 — Dynamo versus the legacy exporter (10 min)

```text
mlp_dynamic.onnx   IR 10 opset {'ai.onnx': 20} producer 'pytorch 2.16.0+cpu' ops {'Gemm': 3, 'Relu': 2, 'Squeeze': 1, 'Sigmoid': 1}
mlp_legacy.onnx    IR 9 opset {'ai.onnx': 20} producer 'pytorch 2.16.0' ops {'Gemm': 3, 'Relu': 2, 'Constant': 1, 'Squeeze': 1, 'Sigmoid': 1}
```

Both graphs are the same size in spirit: three `Gemm` (general matrix multiply: `a·W + b`, which is `nn.Linear`), two `Relu`, a `Squeeze` (our `forward` drops the trailing axis) and the final `Sigmoid`. The legacy export prints a warning that it will be removed, uses an older IR, and leaves an extra `Constant` node. Dropout is absent from both: `model.eval()` turns it off, so it never enters the graph. If you forget `eval()`, you export a model with dropout *behaviour* baked in. It is a classic mistake worth testing for.

### Step 3 — Convert scikit-learn pipelines (10 min)

```text
logreg.onnx: 3,061 bytes, opsets {'ai.onnx.ml': 1, 'ai.onnx': 11}
  ops: {'Concat': 3, 'OneHotEncoder': 4, 'Imputer': 1, 'Reshape': 1, 'Scaler': 1, 'LinearClassifier': 1}
  outputs: ['label: INT64[?]', 'probabilities: FLOAT[?, 2]']

hgb.onnx: 120,264 bytes, opsets {'ai.onnx.ml': 1, 'ai.onnx': 11}
  ops: {... 'TreeEnsembleClassifier': 1}
inputs (first 4 of 20 ): ['repo: STRING[?, 1]', 'language: STRING[?, 1]', 'runner_os: STRING[?, 1]', 'branch_type: STRING[?, 1]']
```

The whole pipeline, one-hot encoders included, is three kilobytes. The tree model is 120 KB because the trees *are* the weights. Notice the four `OneHotEncoder` operators: one per categorical column, and the string inputs. Strings are legal ONNX tensors, which is why a client can send `"ubuntu"` directly.

### Step 4 — Provoke the two converter errors (5 min)

```text
FunctionTransformer(lambda): RuntimeError - FunctionTransformer is not supported unless the transform function is None ...
SimpleImputer(add_indicator=True): RuntimeError - Unable Mismatch between expected shape [None, 2] and model (., 4) ...
```

Both fail loudly at conversion time. That is the good outcome: an error in CI beats a wrong prediction in production. Write the failing patterns down; you will meet them again with your own pipelines.

### Step 5 — Fuse preprocessing and network (10 min)

```text
mlp_full.onnx: 33,145 bytes, opsets {'ai.onnx.ml': 1, 'ai.onnx': 20}
ops: {'Concat': 3, 'OneHotEncoder': 4, 'Imputer': 1, 'Reshape': 1, 'Scaler': 1, 'Gemm': 3, 'Relu': 2, 'Squeeze': 1, 'Sigmoid': 1}
first inputs: ['repo: STRING[?, 1]', ...] ... outputs: ['probability: FLOAT[batch]']
MLP   max |onnx - torch|     = 1.19e-07
logreg max |onnx - sklearn|  = 1.14e-07
```

One file, raw columns in, probability out, and it agrees with PyTorch/scikit-learn to about `1e-7`. That is `float32` rounding: the smallest relative step in float32 is about `1.2e-7`. A difference of this size means "same model".

### Step 6 — Read the graph (5 min)

```text
Gemm    (features, model.net.0.weight, model.net.0.bias) -> linear
Relu    (linear) -> relu
Gemm    (relu, model.net.3.weight, model.net.3.bias) -> linear_1
...
Sigmoid (squeeze) -> probability
```

This is the whole model. Open the file in [Netron](https://netron.app) (a graph viewer; the web app opens the file locally in your browser) and compare it with what you just read. The weights' names (`model.net.0.weight`) are the same ones you saw in Day 41's `state_dict` table.

If you have a Month 2 network, re-run Step 1 with it: change the example tensor and the module, keep the rest.

## Reflect (15 min)

### Check your understanding

1. A model exported at opset 20 fails to load in an older runtime, which complains that the opset is not supported. Is this an IR version or an opset problem, and what are your options?
2. You exported with a batch of 1 and `dynamic_shapes` unset. Production sends batches of 1–64. What breaks, and where would a test catch it?
3. Why does `skl2onnx` need you to declare input types and shapes, when PyTorch export infers them from an example?
4. What is `ZipMap` and why might you turn it off?
5. A data scientist adds `FunctionTransformer(np.log1p)` to the pipeline and conversion fails. Give two ways to fix it, with the trade-off for each.
6. What does a `1e-7` difference between PyTorch and ONNX Runtime tell you, and what would `1e-2` tell you?

<details>
<summary>Answers</summary>

1. An opset problem: the *operator semantics* the graph relies on are newer than the runtime knows (IR version is the file structure). Options: upgrade the runtime, re-export targeting a lower opset (`opset_version=` for torch; `target_opset` for skl2onnx) if the operators you use exist there, or run `onnx.version_converter.convert_version` for simple cases. Then re-run parity tests.
2. The exported graph accepts only batch size 1; ONNX Runtime rejects every other size at runtime with an invalid-dimensions error. A parity test that runs batches of different sizes (1, 7, 64) catches it in CI.
3. scikit-learn estimators are not typed graphs: a fitted `Pipeline` has no declared input schema (it takes whatever array you pass), so the converter cannot know whether a column is a string or a float, or whether it can be missing. You declare the contract; PyTorch's tracer observes it from the example you give.
4. ZipMap converts the probability tensor into a list of `{class: probability}` dictionaries. It is convenient in Python and awkward everywhere else (and slower). Turning it off gives an `(N, 2)` float tensor, which is also what a batching server wants.
5. (a) Use a supported transformer for the same math, or write that math as a tiny custom operator (more work; the runtime must support it). (b) Move `log1p` into the shared feature code that both training and serving call, and document it in the feature contract; the trade-off is that the ONNX graph no longer contains the whole pipeline, so skew protection depends on the discipline of sharing that code (and on testing it).
6. `1e-7` is float32 rounding noise: same model. `1e-2` means something differs: different preprocessing, an operator with different numerics, dropout left on, a wrong opset, or float32 vs float64 behaviour near a decision boundary (Day 43 shows the last one for trees).

</details>

### Journal prompt

In `ml-lab/journal/day-042.md`: *"For the model I plan to ship (Month 1 pipeline or Month 2 network), list every step between raw request and probability. Which steps are inside the ONNX graph, which are Python, and what is my plan to prove the Python part is identical in training and serving?"*

### Study with NotebookLM

Add to your Week 9 notebook:

- this session file,
- [`onnx_tools.py`](../../../labs/week_09/onnx_tools.py) and [`features.py`](../../../labs/week_09/features.py) (upload the files),
- the ONNX [introduction](https://onnx.ai/onnx/intro/), the [PyTorch ONNX export docs](https://docs.pytorch.org/docs/stable/onnx.html) and the [sklearn-onnx documentation](https://onnx.ai/sklearn-onnx/) (as URLs).

Prompts to run:

1. "Explain the difference between ONNX IR version and opset version, with one concrete example of a semantic change between opsets."
2. "List the situations where `torch.export`-based capture fails and the idiomatic fix for each."
3. "Quiz me on which scikit-learn transformers have ONNX equivalents and which do not, using the sklearn-onnx supported-converters list."

## Stretch goals (optional)

- Export the **hgb** model and inspect the `TreeEnsembleClassifier` attributes with `onnx.load`: how are tree splits stored?
- Use `torch.onnx.export(..., report=True)` and read the generated report. Which step of capture takes the longest?
- Call `onnx.checker.check_model` and `onnx.shape_inference.infer_shapes` on `mlp_full.onnx`. What does shape inference add?
- Export with `opset_version=18` and check which operators change.
- Write a pytest that exports your Month 2 model and asserts the output shape and parity for batches of 1, 7 and 64.

## Further reading

- ONNX, [Introduction to ONNX](https://onnx.ai/onnx/intro/), [operators](https://onnx.ai/onnx/operators/) and [versioning](https://onnx.ai/onnx/repo-docs/Versioning.html).
- PyTorch docs, [`torch.onnx`](https://docs.pytorch.org/docs/stable/onnx.html) and the [dynamo-based exporter guide](https://docs.pytorch.org/docs/stable/onnx_export.html).
- `sklearn-onnx`, [documentation](https://onnx.ai/sklearn-onnx/) and the list of [supported converters](https://onnx.ai/sklearn-onnx/supported.html).
- ONNX, [External data](https://onnx.ai/onnx/repo-docs/ExternalData.html), on the 2 GB protobuf limit.
- [Netron](https://netron.app), a viewer for ONNX and other model formats.

## New terms

**ONNX**, **intermediate representation (IR)**, **operator**, **opset** (operator set), opset domain (`ai.onnx`, `ai.onnx.ml`), **initializer**, graph node, dynamic axis / dynamic shape, external data, exporter, **dynamo exporter**, TorchScript exporter, skl2onnx, ZipMap, feature contract, **training–serving skew**, model composition
