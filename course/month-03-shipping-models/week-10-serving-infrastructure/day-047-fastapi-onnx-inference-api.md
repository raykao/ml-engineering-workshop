# Day 47 — Building an inference API: FastAPI + ONNX Runtime, schemas, health checks, load testing

> **Month 3 · Week 10 · Session 47 of 120** · ~2 hours
> **Prerequisites:** Day 43 (ONNX Runtime sessions), Day 45 (the bundle), Day 46 (latency, batching, SLOs)
> **You will leave with:** a working HTTP inference service (FastAPI + ONNX Runtime) with a validated request contract, liveness and readiness probes that understand model loading, checksum-verified model loading, a locked-down container image that you built and ran, and a load-test report that tells you where the time goes.

## Learning objectives

- **Design** a model API contract: request and response schemas, input validation that runs before the model, and error semantics (4xx versus 5xx).
- **Implement** load-time integrity checks, warm-up and readiness so a pod never serves from a half-loaded or tampered model.
- **Explain** why a CPU-bound inference endpoint is a sync `def` in FastAPI and how threads, workers and replicas relate to ONNX Runtime's own thread pool.
- **Build** a container image for the service and run it with a read-only filesystem, no capabilities and a memory limit.
- **Load-test** the service with Locust, and **interpret** the result (closed-loop versus open-loop load, where the time goes).

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:50 | Learn | Contract, probes, threading model, container, load-test method |
| 0:50–1:45 | Build | Run the service, probe it, load-test it, containerise it |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Yesterday's model call cost about 0.1 ms at batch 1. Predict: will an HTTP request through a Python web framework cost closer to 0.1 ms, 1 ms or 10 ms?
2. What does ONNX Runtime do when you ask for `CUDAExecutionProvider` on a machine without CUDA? Why is that a problem in a service?
3. What does `runAsNonRoot: true` need from the image to work?

<details>
<summary>Answers</summary>

1. Commit to a guess (most people say 1 ms). Today's profile shows a few milliseconds of framework and client overhead around a 0.25 ms model call. The model is not the bottleneck; the plumbing is.
2. By default it warns and silently falls back to the next provider (CPU). A service then runs, but slowly, on an expensive GPU node. The service in today's lab refuses to start if a requested provider is not active.
3. A numeric `USER` (for example `10001`), because the kubelet cannot verify a user *name* is non-root without resolving it. The image's `USER 10001:10001` satisfies this.

</details>

## Learn (40 min)

### The contract is the product

An inference API is a function with a signature, and that signature is what every client depends on. Three principles:

1. **Validate at the edge, before the model.** A model will happily produce a number for garbage. Reject bad input with a precise `422` *before* featurisation. Here `CIRun` ([`service/schemas.py`](../../../labs/week_10/service/schemas.py)) declares 15 fields: four categoricals as `Literal` types built from the training data's category lists, constrained numerics (`ge=0`, `le=…`), an optional `cache_hit`, and `extra="forbid"` so a misspelt field is an error rather than silently ignored. A request is a list of `instances` (1 to 256), which makes batching a client choice from day one.
2. **Make "the model said no" and "the service broke" different status codes.** A schema violation is the caller's fault: `422`. An unloaded model is `503`. An exception in our code is `500`. This matters because Day 50's availability SLI counts only 5xx as bad; a client sending `language: "cobol"` must not burn your error budget.
3. **Echo identity.** Every response carries `model_name`, `model_version`, the decision `threshold` and a `request_id` (taken from `x-request-id` if the caller sent one, otherwise generated). When a prediction is disputed three weeks later, you need to know which model made it and to find its log line.

The lab shows the validation working on a running server:

```text
healthz: (200, {'status': 'ok'})
valid:   200 {'request_id': '16e14992d6…', 'model_name': 'build-failure-predictor', 'model_version': '0.3.0', 'threshold': 0.2, 'predictions': [{'failure_probability': 0.232681989…
invalid: 422 {"ctx": {"expected": "'python', 'go', 'typescript', 'java' or 'rust'"}, "input": "cobol", "loc": ["body", "instances", 0, "language"], "msg": "Input should be 'python', 'go', …
extra:   422 extra_forbidden ['body', 'instances', 0, 'extra']
```

**The training-serving skew test.** The biggest ML-specific risk in a serving path is that the service computes features differently from training. Day 42 showed how the ONNX graph encapsulates one-hot encoding and scaling, but the service still turns JSON into the graph's 20 named input tensors. [`test_service.py`](../../../labs/week_10/test_service.py) posts 60 real test rows through HTTP and compares the probabilities with a direct call on the same rows through the Day 43 feed. They must agree to float32 tolerance. Keep this test forever: it is the cheapest protection against skew you will ever own.

### Probes that understand models

Kubernetes already gives you the vocabulary; the ML twist is that start-up is slow and can *fail for data reasons*:

| Endpoint | Meaning | Returns |
| --- | --- | --- |
| `/healthz` | Liveness: the process is up and the event loop answers | Always `200` while the process runs |
| `/readyz` | Readiness: the model is loaded, verified and warmed up | `200`, or `503` with a reason |
| `/v1/model` | Which model is this? (name, version, threshold, sha256, providers) | For humans, dashboards and rollouts |

The service builds the model in the app's **lifespan** (start-up) hook: it verifies the bundle's `SHA256SUMS` before loading, creates the `InferenceSession`, and runs **warm-up** inferences (the first call to a session allocates buffers and may JIT-compile kernels, so it is slower and should not be paid by a user). If loading fails, for instance because a file was tampered with, the app **stays up but not ready**: liveness passes, readiness returns 503 with `{"status": "not ready", "detail": "BundleError: …"}`. The alternative, crashing, would put the pod in `CrashLoopBackOff` with the reason buried in logs. A test tampers a copy of the bundle to prove it.

Two Kubernetes details specific to model servers:

- **Use a `startupProbe`** (or a generous `initialDelaySeconds`) if loading takes a while. A multi-gigabyte model may take minutes; a liveness probe that fires during loading will kill the pod in a loop.
- **Graceful shutdown.** On SIGTERM the service flips readiness to 503 while in-flight requests drain. Kubernetes removes the pod from endpoints asynchronously, so a `preStop` sleep of a few seconds still helps.

### The threading model: sync `def`, ORT threads, workers, replicas

`session.run()` is a blocking, CPU-bound call. In FastAPI the choice between `def` and `async def` matters here:

- An `async def` endpoint runs *on the event loop*. If it calls `session.run`, the whole server stops accepting other work while the model computes.
- A plain `def` endpoint is run by FastAPI in a **worker thread pool**, and ONNX Runtime releases Python's global interpreter lock (GIL) while it computes, so several requests can be in the model concurrently.

So `/v1/predict` is a `def`. Then there are three layers of parallelism that multiply, and a Kubernetes engineer should know which is which:

| Layer | Knob | Notes |
| --- | --- | --- |
| Inside one model call | ORT `intra_op_num_threads` (a thread pool *per session*) | Set it explicitly (the lab uses 1). By default ORT sizes the pool from the machine's cores, which on a shared node can be far more than your container's CPU limit; match the thread count to the limit yourself |
| Across requests in one process | FastAPI's thread pool | Concurrency within the GIL; fine when the heavy work releases it |
| Across processes | `uvicorn --workers N` | Each worker loads its own copy of the model (memory ×N) |
| Across pods | `replicas` / HPA | The Kubernetes answer: prefer more small pods to more workers per pod |

> **In production:** with Kubernetes, prefer **one uvicorn worker per pod** and scale pods. Per-pod CPU requests and limits then match the thread pool, memory per pod is one model, and the HPA sees the real utilisation. Multiple workers only make sense when you need to use several cores of a single large pod (for example, a GPU node with one pod per GPU).

> **Where it breaks:** with no explicit thread setting, a CPU-limited container can end up with a thread pool larger than its quota, and the kernel's CFS quota then throttles it: p99 gets bad while average CPU looks fine. If latency is spiky under a CPU limit, check `container_cpu_cfs_throttled_periods_total` before blaming the model.

### Load testing honestly

A **load test** sends synthetic traffic to learn capacity and latency under load. Two kinds of generator behave very differently:

- **Closed loop** (what Locust does by default): *N* virtual users, each sending the next request when the previous one returns. If the server slows down, the generator automatically sends fewer requests. It cannot overload the server, and it under-reports tail latency during stalls (a problem known as *coordinated omission*).
- **Open loop**: requests are sent at a fixed rate regardless of responses, like real independent users. It is the right model for a public API; tools such as `wrk2` and `k6` (arrival-rate executors) do this.

Use closed loop to find *throughput at a given concurrency*, and open loop to find *the rate at which your SLO breaks*. The lab uses [Locust](https://docs.locust.io/) headless with `FastHttpUser` and a payload pool drawn from real CI-run data ([`locustfile.py`](../../../labs/week_10/locustfile.py)), so inputs vary like production traffic. Always run the generator on a different machine from the server; here they share one host, which is a flaw you must name in any report.

The results (10 s per row; the host's load average was above 20 on 16 cores, so treat as order-of-magnitude):

| Users | Rows per request | Requests/s | Rows/s | p50 / p95 / p99 (ms) | Failures |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 197 | 197 | 4 / 11 / 16 | 0 |
| 16 | 1 | 257 | 257 | 57 / 99 / 180 | 0 |
| 16 | 32 | 124 | 3,975 | 120 / 200 / 320 | 0 |

Three lessons. **One**: a single user gets 4 ms median; 16 users get only 30% more throughput and 14 times the latency. The server was already saturated at one process: extra concurrency just queues (Day 46's hockey stick, measured). **Two**: batching rows per request multiplies *rows per second* by about 15 (257 → 3,975) for a 2× increase in latency, because the fixed per-request cost is amortised. If clients can batch, let them. **Three**: where does a 4 ms request go? [`day_047_profile.py`](../../../labs/week_10/day_047_profile.py) times each layer:

```text
layer                                         ms per call
featurize + ONNX Runtime (1 row)                    0.252
pydantic validation of the request body             0.007
full stack, TestClient, no observability            6.945
full stack, TestClient, metrics middleware          6.974
```

The model is about 0.25 ms of a request that costs several milliseconds. (`TestClient` adds its own overhead, so the last rows overstate the server's share, but the conclusion holds: **framework and I/O overhead dominate a cheap model**.) Optimising the model, for instance by quantizing it as in Day 44, would not move this service's latency at all. That is why you profile before you optimise, and why Day 44's "should I quantize?" question must be answered with the whole request path in view.

## Build (55 min)

### Step 1: run the service and probe it

```bash
uv run python labs/week_10/day_047_serve_and_load_test.py
```

The script builds the bundle ([`artifacts.py`](../../../labs/week_10/artifacts.py): the Day 42 logistic-regression pipeline as ONNX, with a manifest and checksums), starts the service with `uvicorn` on `127.0.0.1:18310`, waits for `/readyz` (about 3 s here), runs the probes above, then drives the Locust matrix and prints the table. To run the pieces by hand:

```bash
export MODEL_BUNDLE=labs/week_10/output/bundle
uv run uvicorn labs.week_10.service.app:app_from_env --factory --port 18310
# in another terminal
curl -s localhost:18310/readyz
curl -s localhost:18310/docs        # the OpenAPI UI generated from the schemas
BATCH_SIZE=32 uv run locust -f labs/week_10/locustfile.py --headless -u 16 -r 16 -t 10s --host http://127.0.0.1:18310
```

(`--factory` tells uvicorn to call `app_from_env()` to build the app rather than import an app object. It reads `MODEL_BUNDLE` and, optionally, `PREDICTION_LOG_SAMPLE_RATE` and `OTEL_EXPORTER_OTLP_ENDPOINT`.)

Substituting your Month 2 model: export it to ONNX as on Day 42, produce a bundle with Day 45's `package.py`, point `MODEL_BUNDLE` at it, and change `schemas.py` to match your features. The structure of the service does not change.

### Step 2: read the service code

Read [`service/runtime.py`](../../../labs/week_10/service/runtime.py) and [`service/app.py`](../../../labs/week_10/service/app.py) (about 250 lines together). Find:

1. where the checksums are verified, and why `SHA256SUMS` itself must be required to cover `model.onnx` and `manifest.json` (a checker that only verifies the files the list *mentions* can be bypassed by deleting a line; a test pins this);
2. where it decides whether the requested providers are actually active (the same check as Day 43's, turned into a refusal);
3. why `featurize` and `run` are separate methods (Day 50 times them as separate spans);
4. the one line that makes `/readyz` return 503 during shutdown.

### Step 3: containerise it

```bash
uv run python labs/week_10/day_047_build_image.py
```

[`image.py`](../../../labs/week_10/image.py) assembles a minimal build context: a `requirements.txt` **pinned from the versions installed in this environment**, only the source modules the service imports, and the bundle. The Dockerfile ([`service/Dockerfile`](../../../labs/week_10/service/Dockerfile)) is short:

```dockerfile
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_BUNDLE=/model
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY labs/ labs/            # code
COPY bundle/ /model/        # the model: the layer most likely to change per release
USER 10001:10001
EXPOSE 8080
CMD ["uvicorn", "labs.week_10.service.app:app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8080", "--no-server-header"]
```

Layer order is ordinary Docker practice with an ML twist: dependencies change rarely, code changes often, and the model changes per release, so it goes last and you re-push only a small layer. The script then runs the image the way Kubernetes will:

```text
build exit code: 0
image size: 532 MB
run exit code: 0
readyz: 200 {"status":"ready"}
whoami: uid=10001 gid=10001 groups=10001
predict: 200 [{'failure_probability': 0.9897700548171997, 'will_fail': True}]
metrics: ['predictions_total{model_version="0.3.0",outcome="fail"} 1.0']
memory in use: 80.27MiB / 256MiB
```

using `--read-only --cap-drop=ALL --security-opt=no-new-privileges --memory=256m --cpus=1`, which map one-to-one to a pod's `readOnlyRootFilesystem`, `capabilities.drop: [ALL]`, `allowPrivilegeEscalation: false` and the `resources.limits`. The image is 532 MB, most of it Python, pandas and ONNX Runtime; that is the price of using pandas for feature handling. A leaner service would use NumPy only, or a distroless base. (One `pip install` step failed once on a transient network error in the reference run; re-running the build succeeded.)

### Step 4: tests

```bash
uv run pytest labs/week_10/test_service.py -q
```

Read the test names: probes, HTTP-versus-direct parity, optional field, parametrised invalid requests, batch-size limits, request-ID echo, tampered bundle (live but not ready), checksum file that does not cover the model, and refusal of an unavailable provider. Each pins one decision from today.

### Extension tasks

1. Add a `/v1/explain` endpoint stub that returns a 501. Why is a clearly-labelled stub better than omitting the route for clients?
2. Set `intra_op_threads=1` in `app_from_env` and repeat the 16-user batch-32 run. Does throughput rise or fall?
3. Run two uvicorn workers (`--workers 2`) and repeat the load test. What happens to memory, and to `/metrics` (each worker has its own registry; how would Prometheus see it)?

## Reflect (15 min)

### Check your understanding

1. A colleague makes `/v1/predict` an `async def` "for performance". What happens under load, and why?
2. The 16-user run had 30% more throughput than the 1-user run but 14× the p50. Explain with the idea of a bottleneck, in infrastructure terms.
3. Why does the service return 422 for `language: "cobol"` rather than passing it to the model, which would accept an unseen category?
4. Your load test shows 20,000 requests per second on a laptop with the generator on the same machine. What is wrong with that claim?
5. In the HTTP-versus-direct test, what *kind* of bug would it catch that a unit test of the ONNX model cannot?

<details>
<summary>Answers</summary>

1. The model call would run on the event loop and block it; while one request computes, no other request (not even `/healthz`) is served, so concurrency collapses to 1 and probes may time out. A plain `def` is dispatched to a thread pool where ORT can run concurrently.
2. Throughput is capped by the single slowest resource (here, the one process's CPU and Python overhead). Adding clients past that point only lengthens the queue, so latency scales with the number of waiting clients while throughput stays flat. It is the same behaviour as a single-threaded proxy or one connection-pool slot.
3. The one-hot encoder was fitted on five languages, and this pipeline uses `handle_unknown="ignore"`, so an unseen one is encoded as all zeros, which means "none of the above", producing a number that looks legitimate but has no basis. Rejecting is the honest behaviour until the model is retrained. (Day 52 tests exactly this behaviour.)
4. The generator and the server compete for the same CPU, so the numbers measure neither, and a closed-loop generator cannot overload the server. A valid claim needs a separate load generator, an open-loop arrival rate, a stated payload, and a stated latency target.
5. Training-serving skew in the *service*: wrong field order, a missing or mis-typed column, a mishandled optional value, a different category list. The ONNX graph can be perfect while the JSON-to-tensor layer is wrong.

</details>

### Journal prompt

In `ml-lab/journal/day-047.md`: *"Which part of my own model's request path is the bottleneck: validation, feature computation, the model, serialisation or the network? How would I find out without guessing?"*

### Study with NotebookLM

Add to your Week 10 notebook:

- this session file,
- [`service/app.py`](../../../labs/week_10/service/app.py), [`service/runtime.py`](../../../labs/week_10/service/runtime.py), [`service/schemas.py`](../../../labs/week_10/service/schemas.py) and [`locustfile.py`](../../../labs/week_10/locustfile.py) (upload the files),
- [FastAPI: Concurrency and async/await](https://fastapi.tiangolo.com/async/) and [Locust: writing a locustfile](https://docs.locust.io/en/stable/writing-a-locustfile.html) (as URLs).

Prompts to run:

1. "Explain when a FastAPI endpoint should be `def` versus `async def`, using a CPU-bound model call as the example, and what happens to the GIL when ONNX Runtime computes."
2. "Define coordinated omission and describe how an open-loop load generator avoids it."
3. "Produce a pre-production checklist for an inference service: contract, probes, security context, resources, graceful shutdown."

## Stretch goals (optional)

- Reproduce the profile with `py-spy record` against the running server and find the time spent in the event loop versus the thread pool.
- Rewrite the load test as open loop with `k6` (constant-arrival-rate) at 150 requests/s and compare tail latencies with the closed-loop numbers.
- Add request-size limits and a timeout at the ingress (`nginx.ingress.kubernetes.io/proxy-body-size`, or the Gateway API equivalent) and explain how they interact with `MAX_INSTANCES`.
- Add gRPC with `grpcio` and compare per-request overhead with JSON over HTTP for a batch of 64.

## Further reading

- FastAPI, [Concurrency and async / await](https://fastapi.tiangolo.com/async/) and [Settings and Environment Variables](https://fastapi.tiangolo.com/advanced/settings/).
- Pydantic, [Models](https://docs.pydantic.dev/latest/concepts/models/) and [Fields](https://docs.pydantic.dev/latest/concepts/fields/).
- ONNX Runtime, [Tune performance](https://onnxruntime.ai/docs/performance/tune-performance/) (thread settings and the execution-mode options).
- Locust, [Documentation](https://docs.locust.io/).
- Gil Tene, "How NOT to Measure Latency" (talk, 2015), the source of the term coordinated omission.
- Kubernetes, [Configure Liveness, Readiness and Startup Probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/).

## New terms

**Inference API**, request schema, input validation, **readiness probe** versus **liveness probe**, startup probe, **warm-up**, **load test**, closed-loop versus open-loop load, coordinated omission, thread pool, GIL (global interpreter lock), `--factory`, read-only root filesystem
