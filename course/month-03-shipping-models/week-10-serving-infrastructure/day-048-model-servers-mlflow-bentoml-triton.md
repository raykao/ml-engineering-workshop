# Day 48 — Model servers: MLflow serving, BentoML, NVIDIA Triton Inference Server, dynamic batching

> **Month 3 · Week 10 · Session 48 of 120** · ~2 hours
> **Prerequisites:** Day 46 (dynamic batching, queues), Day 47 (the hand-written FastAPI service)
> **You will leave with:** a clear view of what a dedicated **model server** gives you over a hand-written API, the same model served by MLflow (executed and compared with yesterday's service), a BentoML service with adaptive batching (executed in a throwaway environment), and a generated NVIDIA Triton model repository with a `config.pbtxt` and a dynamic-batching configuration you can run on a machine that has the image.

## Learning objectives

- **Explain** what a model server adds (multi-model hosting, batching, protocol standardisation, framework backends, metrics) and what it costs.
- **Serve** a model with MLflow's built-in server and **explain** how the signature and pyfunc wrapper shape the API.
- **Read and write** a BentoML 1.4 service that uses adaptive batching, and name its batching knobs.
- **Lay out** a Triton model repository and **write** a `config.pbtxt` with dynamic batching; **describe** the KServe v2 inference protocol request format.
- **Choose** a serving stack for a stated workload and justify it.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:50 | Learn | What a model server is; MLflow, BentoML, Triton; the inference protocol |
| 0:50–1:45 | Build | Serve with MLflow and BentoML; generate and inspect a Triton repository |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Yesterday's profile showed 0.25 ms of model time inside a multi-millisecond request. Name two things a *dedicated* model server could do about the rest.
2. In Day 46's simulation, what are the two knobs of a dynamic batcher and what does each trade?
3. Why did we log the MLflow model with `python_model=<path to a .py file>` rather than an object? (Day 41 gives the hint.)

<details>
<summary>Answers</summary>

1. Examples: use a faster transport (gRPC or shared memory instead of JSON over HTTP), move batching and queueing out of Python into a compiled server, avoid per-request pandas conversion, and serve many models from one process. (A server cannot make an unnecessary Python-side featurisation step cheaper, which is why the model's own graph should contain the preprocessing.)
2. Maximum batch size (the capacity ceiling versus the memory and tail cost of large batches) and maximum wait, or queue delay (how long the oldest request may be held to let others join: latency now versus throughput later).
3. Loading a pickled or cloudpickled class instance executes arbitrary code. Code-based logging stores the Python file, so loading the model never unpickles code.

</details>

## Learn (40 min)

### What a model server is for

You can serve any model with a web framework, as you did yesterday. A **model server** is a ready-made serving runtime that knows about models: it loads them from a *repository* or *registry*, exposes them through a standard **inference protocol**, batches requests, runs different frameworks behind one API, and emits metrics. It is a purpose-built application server, in the sense that nginx or Envoy is a purpose-built proxy: you configure it rather than program it.

| You get | You give up |
| --- | --- |
| Batching, queueing and concurrency control implemented once, usually in compiled code | Custom pre- and post-processing must fit the server's extension points |
| A standard API that lets a platform (KServe, a gateway, a client library) treat all models alike | Another system to operate, upgrade and debug |
| Multi-model hosting and model lifecycle (load, unload, version) | A heavier container and a steeper learning curve |
| Framework backends and hardware support tuned by the vendor | Less visibility into what happens in the request path |

Three servers, three philosophies:

- **MLflow** serves *the format you already track*. Zero additional work, a Python process per model, not tuned for throughput.
- **BentoML** is *Python-first*: you write a service class, decorate methods, and it handles packaging (into a "bento"), containerisation and adaptive batching. A good middle ground when you need custom logic around the model.
- **NVIDIA Triton Inference Server** is *config-first and framework-agnostic*: a C++ server with backends for ONNX Runtime, TensorRT, PyTorch, TensorFlow, OpenVINO, Python and tree models, driven by a model repository on disk. Strongest on GPUs and on throughput; least friendly for custom Python logic.

### The inference protocol

If every server invented its own JSON, every client would be bespoke. The **KServe v2 inference protocol** (now maintained as the **Open Inference Protocol**) defines a shared HTTP/REST and gRPC API: health endpoints (`/v2/health/live`, `/v2/health/ready`), model metadata (`/v2/models/<name>`) and inference (`POST /v2/models/<name>/infer`). A request lists **named tensors** with shape, datatype and flat data:

```json
{
  "inputs": [
    {"name": "repo",         "shape": [2, 1], "datatype": "BYTES", "data": ["svc-auth", "svc-web"]},
    {"name": "lines_added",  "shape": [2, 1], "datatype": "FP32",  "data": [120, 30]}
  ]
}
```

(This is the shape of the request, abbreviated: our model has 20 input tensors.) The protocol is *tensor-level*: it knows nothing about "CI runs", only tensors. That is why servers that speak it can host any model, and why a feature-to-tensor step has to live somewhere: in the client, in a transformer container (KServe has a "transformer" component for exactly this), or inside the model graph. Because Triton, KServe's built-in runtimes and several others speak it, you can swap servers without changing clients, a property you will use on Day 49.

### MLflow serving

MLflow's model format (**MLmodel** plus the artifacts) has "flavours"; the generic one is **pyfunc**, a Python function from a pandas `DataFrame` to predictions. `mlflow models serve` reads any logged model and exposes it at `/invocations` (plus `/ping`, `/health` and `/version`).

Our wrapper ([`mlflow_pyfunc_model.py`](../../../labs/week_10/mlflow_pyfunc_model.py)) has two methods: `load_context` builds a `ModelRuntime` from the bundle that was logged as an **artifact**, and `predict` converts the DataFrame to records and returns probabilities and a decision. It is logged with a **signature**, the declared input columns and types and output schema:

```python
info = mlflow.pyfunc.log_model(
    name="model",
    python_model="labs/week_10/mlflow_pyfunc_model.py",   # code-based logging: no pickled instance
    artifacts={"bundle": str(bundle)},                    # the Day 45 bundle travels with the model
    signature=signature,                                  # inferred from a sample, then reviewed
    input_example=sample,
    pip_requirements=[...],
)
```

In MLflow 3, the logged model gets its own identifier and URI (`models:/m-<id>`), distinct from a registered-model version; Day 54 uses the registry and its **aliases**. The lab output shows the whole path:

```text
model uri: models:/m-c2afa110861c49ccbd9db073b6ee65c8
signature inputs: 15 columns; outputs: ['failure_probability', 'will_fail']
/ping -> 200 after 12.1 s
/health -> 200
/version -> 200 3.18.2
status 200 | response keys: ['predictions']
max |served - direct| = 0.0
bad columns -> 400 INVALID_PARAMETER_VALUE | Failed to predict data ...
```

Three observations. The server took about 12 s to be ready (it loads the environment and the model). The prediction matched a direct ORT call exactly (the wrapper calls the same runtime). And a request with the wrong column names got a `400`: the **signature is enforced**, which is MLflow's version of the schema validation you wrote by hand yesterday, though less specific (it checks column names and types, not value ranges or categories).

The lab then compares sequential single-row round trips (200 measured requests after 20 warm-up, a new connection each, run back to back on the same loaded host):

```text
MLflow /invocations    p50  20.81 ms   p95  39.34 ms
FastAPI /v1/predict    p50   6.25 ms   p95  12.58 ms
```

MLflow is about three times slower per request. We did not profile why (plausible contributors are building a pandas DataFrame per request and signature enforcement), and the host was heavily loaded, so treat it as indicative. The point is not that MLflow is bad. It is that **MLflow's server is for convenience**: handing a model to a colleague, a smoke test in CI, a first deployment. MLflow can also build a container (`mlflow models build-docker`) and has deployment integrations, but for a latency-sensitive service most teams serve the *same* MLflow-registered artifact with a dedicated runtime.

> **Where it breaks:** `mlflow models serve` with `--env-manager local` uses your current Python environment; with `virtualenv`, `uv` or `conda` it rebuilds one from the model's requirements, which is slow and needs network. The model's logged requirements must be complete, or it works in the notebook and fails in the container. Open the logged model's `requirements.txt` and check it before you trust it.

### BentoML

**BentoML** (we use the 1.4 API) packages a model service as code. The whole service is ten lines ([`bento_service.py`](../../../labs/week_10/bento_service.py)):

```python
@bentoml.service(resources={"cpu": "1"}, traffic={"timeout": 30, "max_concurrency": 64})
class FailurePredictor:
    def __init__(self) -> None:
        self.runtime = ModelRuntime(os.environ.get("MODEL_BUNDLE", "/model"))
        self.runtime.warm_up()

    @bentoml.api(batchable=True, max_batch_size=64, max_latency_ms=50)
    def predict(self, instances: list[CIRun]) -> list[float]:
        return self.runtime.predict_proba([i.model_dump() for i in instances]).tolist()
```

What to know:

- `@bentoml.service` declares the deployment unit: the resources (`cpu`, `gpu`, `memory`) a runner needs and **traffic** policy (timeout, maximum concurrent requests). `bentoml build` produces a versioned, self-describing **bento**; `bentoml containerize` produces an image.
- **Adaptive batching is off by default.** `batchable=True` turns it on for an API: BentoML's dispatcher merges concurrent calls into one list before your function runs and splits the results afterwards. `max_batch_size` and `max_latency_ms` are the two knobs from Day 46; `batch_dim` says which tensor axis is the batch. A batchable API takes one data parameter (plus an optional `Context`), and the method must accept and return *lists* (or arrays).
- A synchronous endpoint that calls a batchable one needs `threads=N` on the service to send concurrent calls, or the batcher never sees more than one at a time.
- The service exposes `/healthz`, `/livez` and `/readyz` and a `/metrics` endpoint out of the box.

**Executed, in a scratch environment.** BentoML is not a course dependency (it would add a large dependency tree to a project that already has plenty), so the lab ran it in a throwaway virtual environment:

```bash
uv venv labs/week_10/output/bento-venv
uv pip install --python labs/week_10/output/bento-venv/bin/python bentoml onnxruntime pandas numpy pydantic
MODEL_BUNDLE=labs/week_10/output/bundle PYTHONPATH=. \
  labs/week_10/output/bento-venv/bin/bentoml serve labs.week_10.bento_service:FailurePredictor --port 18322
```

With BentoML 1.4.40 the server started, `/readyz`, `/livez` and `/healthz` returned 200, and `POST /predict` with `{"instances": [<ci run>, <ci run>]}` returned `[0.2327, 0.2327]`, the same probability as the FastAPI service for the same input. (The request key is the argument name, `instances`.) We did not benchmark BentoML's batcher in this reference run; Day 46's simulator tells you what to expect, and you can test it with the Locust file by pointing `--host` at port 18322 and changing the path.

### NVIDIA Triton Inference Server

**Triton** is the production workhorse for GPU inference. Its design is a **model repository**: a directory (or object-store prefix) in a fixed layout, which the server watches and loads:

```text
repo/
└── failure_predictor/          # the model name
    ├── config.pbtxt            # what the model is and how to run it
    └── 1/                      # a numeric version directory
        └── model.onnx
```

[`triton_repo.py`](../../../labs/week_10/triton_repo.py) builds this layout from the bundle and **generates `config.pbtxt` from the ONNX graph's own input and output signature**, so the config cannot disagree with the model. The key parts of the output:

```text
name: "failure_predictor"
backend: "onnxruntime"
max_batch_size: 64
input [
  { name: "repo" data_type: TYPE_STRING dims: [ 1 ] },
  { name: "language" data_type: TYPE_STRING dims: [ 1 ] },
  ...
  { name: "cache_hit_missing" data_type: TYPE_FP32 dims: [ 1 ] }
]
output [
  { name: "probabilities" data_type: TYPE_FP32 dims: [ 2 ] }
]
dynamic_batching {
  max_queue_delay_microseconds: 5000
}
instance_group [ { count: 1 kind: KIND_CPU } ]
```

Reading it, with the Triton documentation open:

- **`max_batch_size: 64`** means the model supports batching, up to 64. Triton then treats the first dimension as the batch, so `dims` *omit it*: our ONNX input is `[N, 1]`, the config says `dims: [ 1 ]`. With `max_batch_size: 0` the dims would be the full shape. Mismatching these two is the most common first error.
- **`dynamic_batching { }`** enables the batcher. By default it forms the largest batch it can from queued requests and does **not** wait. Adding **`max_queue_delay_microseconds`** lets the oldest request wait up to that long for company, which is Day 46's `max_wait`. NVIDIA's guidance is to start with defaults, measure with the Performance Analyzer, then raise the delay until the latency budget is spent. They also say `preferred_batch_size` should *not* be used for most models (it matters mainly for TensorRT models with profiles tuned to particular batch sizes), so the generated config omits it.
- **`instance_group`** controls how many copies of the model run, on which device (`KIND_CPU`, `KIND_GPU`). Two instances on one GPU can overlap one request's data transfer with another's compute.
- The config *auto-completes*: for ONNX, TensorRT and some other backends, a model directory with only `model.onnx` works because Triton reads inputs, outputs and a default batch size from the model itself (disable with `--disable-auto-complete-config`). For the ONNX Runtime and TensorRT backends the auto-completed config also turns on the dynamic batcher when `max_batch_size > 1`, with a default max batch size of 4. Production setups write the config explicitly so it is reviewable and versioned.
- We exposed only `probabilities`. The ONNX model's other output, `label`, has shape `[N]`, a scalar per row; we leave it out because the service thresholds the probability itself. (We did not run Triton, so we have not tested whether it accepts a config that declares only a subset of the model's outputs.)
- Triton listens on three ports by default: **8000** (HTTP, the v2 protocol), **8001** (gRPC) and **8002** (Prometheus metrics at `/metrics`). It also has an HTTP statistics endpoint, `/v2/models/<name>/stats`, which reports inference counts versus execution counts: the ratio is your average batch size.
- It also offers **ensembles** (a server-side pipeline: tokenizer, model, post-processor), a Python backend for custom logic, **Model Analyzer** (searches batcher and instance settings), and the `perf_analyzer` load tool in its SDK image.

> **Not executed in the reference run:** the Triton server image (`nvcr.io/nvidia/tritonserver:26.11-py3`, the 2.75.0 release) is about 9.8 GB compressed and pulling it over this host's link was impractical. The repository builder and the config generator *are* tested (the tests check that the config names, types and dims match the ONNX graph). Expected behaviour per [the Triton model configuration docs](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_configuration.md): the model loads on CPU with the ONNX Runtime backend, and `GET /v2/models/failure_predictor/config` returns the config you wrote, completed with defaults.

On your own machine you would run:

```bash
uv run python -c "from pathlib import Path; from labs.week_10.artifacts import ensure_bundle; from labs.week_10.triton_repo import build_repo; build_repo(Path('repo'), ensure_bundle() / 'model.onnx')"
docker run --rm --name mlw-m03-triton -p 127.0.0.1:18323:8000 -p 127.0.0.1:18325:8002 \
  -v "$PWD/repo:/models:ro" nvcr.io/nvidia/tritonserver:26.11-py3 \
  tritonserver --model-repository=/models
curl -s localhost:18323/v2/health/ready
curl -s localhost:18323/v2/models/failure_predictor/config
```

(There is no CPU-only Triton tag in the 26.11 line: the standard `-py3` image runs on CPU if there is no GPU, but it is large.) Then fire 200 concurrent requests and read `/v2/models/failure_predictor/stats`: `inference_count` should exceed `execution_count`, and `batch_stats` shows how many executions ran at each batch size.

### Choosing

| Situation | Reach for |
| --- | --- |
| "Give my colleague a model to call", a CI smoke test | MLflow `models serve` |
| Custom pre/post-processing in Python, one or a few models, you want a packaged artifact | BentoML (or your own FastAPI service, as on Day 47) |
| GPU inference, many models, high throughput, strict latency, multi-framework | Triton |
| A cluster where platform teams want one operational model for all models | KServe, with Triton, MLServer or a custom container as its runtime (Day 49) |
| A 0.25 ms model that needs 200 requests per second | Yesterday's service. Anything heavier is overkill |

> **In production:** the model server rarely sits alone. Clients call a gateway; the gateway calls the server; Prometheus scrapes it; a registry feeds it models. The servers differ in how much of that they bring with them, and most of the choice is about *operational fit* (who runs it, what the team already knows) rather than raw speed.

## Build (55 min)

### Step 1: MLflow serving

```bash
MLFLOW_DISABLE_AGENT_HINT=1 uv run python labs/week_10/day_048_mlflow_serving.py
```

(The environment variable only silences a hint banner that MLflow 3.18 prints for AI-agent users.) The script logs the model, serves it on `127.0.0.1:18320`, calls `/invocations` with the `dataframe_split` input format, sends a request with wrong column names, and then compares round-trip latency with the FastAPI service. Read the script around `log_model`. Which of the arguments would you have to change for your own model?

### Step 2: BentoML in a scratch environment

Run the commands above. Then send a request:

```bash
curl -s -X POST localhost:18322/predict -H 'content-type: application/json' \
  -d '{"instances": [{"repo":"svc-auth","language":"python","runner_os":"ubuntu","branch_type":"feature","lines_added":120,"lines_deleted":30,"files_changed":6,"tests_changed":1,"dependency_update":false,"author_tenure_days":400,"author_recent_failures":1,"hour_of_day":14,"day_of_week":2,"repo_flaky_tests":3,"cache_hit":1.0}]}'
```

Delete the scratch environment afterwards (`rm -rf labs/week_10/output/bento-venv`). It is git-ignored.

### Step 3: generate the Triton repository and inspect it

Run the `build_repo` one-liner above, open `repo/failure_predictor/config.pbtxt`, and answer: (a) which line makes the first dimension of `[N, 1]` disappear from `dims`? (b) what would change if you set `max_batch_size: 0`? (c) which two settings together reproduce Day 46's "batch ≤ 64, wait ≤ 2 ms" policy? If you have the image and bandwidth, run it and do the concurrency experiment.

```bash
uv run pytest labs/week_10/test_triton_repo.py -q
```

### Step 4: a decision memo

In `ml-lab/journal/day-048.md`, write six lines: your model, expected requests per second, latency budget, hardware, who will operate it, and your serving choice from the table with one reason. Then name the one fact that would change your mind.

### Extension tasks

1. Read the MLflow docs on serving with MLServer (`--enable-mlserver`) and list what would change in the model packaging to speak the v2 protocol.
2. Add OpenTelemetry tracing to the Bento service by following BentoML's observability docs, and compare with the approach you will see on Day 50.
3. Write a `config.pbtxt` for a model with a variable-length input (`dims: [ -1 ]`) and explain what "ragged" batching needs.

## Reflect (15 min)

### Check your understanding

1. A Triton config says `max_batch_size: 8` and an input with `dims: [ 3, 224, 224 ]`. What full tensor shape does the client send for four images?
2. Why is adaptive batching *off* by default in BentoML?
3. After a load test the Triton stats show `inference_count: 10000` and `execution_count: 2500`. What is the average batch size, and what does it say about your `max_queue_delay_microseconds`?
4. Your preprocessing (tokenizing, scaling, one-hot encoding) is in Python, but you want Triton. List three places the preprocessing can live and one downside of each.
5. When would you *not* use a dedicated model server?

<details>
<summary>Answers</summary>

1. `[4, 3, 224, 224]`: with `max_batch_size` above zero the leading batch dimension is added by the protocol to `dims`.
2. Batching changes latency (a request may wait for others) and requires the function to accept and return batches, so it is a behavioural contract the author must opt into. Turning it on silently would break functions that expect one item and would add delay for low-traffic services.
3. 10000 ÷ 2500 = 4 requests per execution. If your maximum is 64 and the latency budget has room, the delay is too short or the traffic is too light for batching to help; raise the delay in steps, re-measure, and stop at the latency budget. If traffic is genuinely low, batching will not help at any delay.
4. In the client: duplicates logic across consumers, so skew risk. In a transformer or ensemble step: another hop and another component to operate. In the model graph (as with our ONNX pipeline): the cleanest for skew, but limited to operations ONNX can express.
5. When one model with modest traffic is already served well by your application framework, when the model needs heavy custom Python logic around every call, or when the operational cost of another runtime exceeds its benefits. Day 47's service is a legitimate answer.

</details>

### Journal prompt

In `ml-lab/journal/day-048.md` (after the decision memo): *"Which part of the serving stack would I least want to be paged for at 3 a.m., and which of these servers reduces that part and which adds to it?"*

### Study with NotebookLM

Add to your Week 10 notebook:

- this session file,
- [`mlflow_pyfunc_model.py`](../../../labs/week_10/mlflow_pyfunc_model.py), [`bento_service.py`](../../../labs/week_10/bento_service.py) and [`triton_repo.py`](../../../labs/week_10/triton_repo.py) (upload the files),
- the Triton [model configuration](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_configuration.md) and [batcher](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/batcher.md) docs, and BentoML's [adaptive batching](https://docs.bentoml.com/en/latest/get-started/adaptive-batching.html) page (as URLs).

Prompts to run:

1. "Compare MLflow serving, BentoML and Triton on: framework support, batching, GPU support, observability, packaging, and learning curve, in a table."
2. "Explain Triton's `max_batch_size`, `dims` and the implicit batch dimension with three worked examples, including `max_batch_size: 0`."
3. "What are the KServe v2 / Open Inference Protocol endpoints and how do tensors of strings (BYTES) get encoded in JSON?"

## Stretch goals (optional)

- Add a `/v2/health/ready`-style endpoint to yesterday's FastAPI service. What would it take for it to speak the v2 `infer` protocol for this model?
- Use `perf_analyzer` (from the Triton SDK image) to sweep concurrency against your Triton server and plot throughput versus p99.
- Serve the INT8 model from Day 44 with Triton's ONNX backend and compare with the fp32 model on a GPU or on a CPU with VNNI support.
- Wrap the model in an MLServer (Seldon) runtime and compare its protocol with Triton's.

## Further reading

- MLflow, [Model deployment](https://mlflow.org/docs/latest/ml/deployment/) and [Models from code](https://mlflow.org/docs/latest/ml/model/models-from-code/).
- BentoML, [Adaptive batching](https://docs.bentoml.com/en/latest/get-started/adaptive-batching.html) and the [documentation home](https://docs.bentoml.com/).
- NVIDIA, [Triton Inference Server user guide](https://github.com/triton-inference-server/server/tree/main/docs/user_guide), especially *model configuration*, *batchers* and *model repository*.
- KServe, [Open Inference Protocol / v2 data plane](https://kserve.github.io/website/docs/concepts/architecture/data-plane/v2-protocol).
- Open Inference Protocol, [specification](https://github.com/kserve/open-inference-protocol).

## New terms

**Model server**, model repository, **inference protocol** (KServe v2, Open Inference Protocol), **MLmodel**, flavour, pyfunc, model **signature**, code-based logging, **adaptive batching**, bento, `config.pbtxt`, **instance group**, ensemble, auto-complete (model config)
