# Day 50 — Observability for models: metrics, logs, traces (OpenTelemetry), prediction logging + week project

> **Month 3 · Week 10 · Session 50 of 120** · ~2 hours (Friday: project and review day)
> **Prerequisites:** Days 46–49; the Day 47 service and Day 46's SLO arithmetic
> **You will leave with:** the three observability signals wired into the service and read from real output, a set of multi-window burn-rate alerts validated with `promtool`, a prediction-logging design with its privacy trade-offs, a label-free drift signal, and a short written serving runbook that closes Week 10.

## Learning objectives

- **Distinguish** what metrics, traces and logs are each good for, and which model-specific signals sit outside the standard "RED" (rate, errors, duration) set.
- **Instrument** a service with Prometheus metrics (bounded labels, histogram buckets chosen for the SLO) and OpenTelemetry traces that continue a caller's W3C trace context.
- **Design** prediction logging: what to log, join keys, sampling, retention and privacy.
- **Write** SLO alerts as multi-window, multi-burn-rate rules and **validate** them.
- **Explain** why latency and errors can be perfect while a model is failing, and name the signals that catch it.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:45 | Learn | Three signals, model-specific signals, burn-rate alerts, logging design |
| 0:45–1:40 | Build | Run the observability lab; validate the alert rules; Friday week project |
| 1:40–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Yesterday's HPA scaled on CPU. Which of the Day 46 quantities would be a better signal, and which metric would you export for it?
2. Your SLO is 99.9% availability over 30 days. What is the budget in minutes, and how fast is it consumed at a 14.4× burn rate?
3. Why must a metric label never contain a user id or a raw URL path?

<details>
<summary>Answers</summary>

1. In-flight requests (concurrency), via Little's law (λ·W), or queue wait. Export a gauge of in-flight requests or a histogram of queue time.
2. 43.2 minutes per 30 days. At 14.4× it is consumed at 14.4 times the sustainable rate: 2% of the budget in one hour, all of it in about 50 hours.
3. Each distinct label value creates a new time series. Unbounded values (the **cardinality** problem) blow up memory and cost in Prometheus. Use the route *template* (`/v1/predict`) and put ids in logs or traces.

</details>

## Learn (35 min)

### Three signals, three jobs

You know these from running services; the table is about *which question each one answers for a model*.

| Signal | Shape | Question it answers | Cost |
| --- | --- | --- | --- |
| **Metrics** | Numeric time series, aggregated in the process | "Is it healthy right now? Is it getting worse?" (dashboards, alerts, autoscaling) | Cheap; bounded by label cardinality |
| **Traces** | A tree of timed spans for one request | "Where did *this* slow request spend its time?" | Moderate; usually sampled |
| **Logs** | Individual events | "What exactly happened to this request?" | Grows with traffic; sampled and retained deliberately |

**OpenTelemetry** (OTel) is the vendor-neutral standard for producing traces, metrics and logs (an API and SDK per language, the OTLP wire protocol, and a Collector). **Prometheus** remains the de facto metrics store for Kubernetes; OTel and Prometheus coexist (the Collector can scrape or receive and forward either).

### What is different for a model

Standard service signals (rate, errors, duration) are necessary but not sufficient. A model can return `200` in 5 ms with a *wrong* answer, and nothing in a normal dashboard shows it. That adds three categories:

1. **Model identity.** Which model version produced this response? Without it, you cannot attribute a change in behaviour to a deployment. The lab exports a constant-1 gauge `model_info{name, version, sha256}` (the same pattern as Kubernetes' `kube_pod_info` and Prometheus's `build_info`), puts `model.version` on every server span, and `model_version` on every prediction log and counter.
2. **Output distribution.** The model's own outputs are a **label-free** health signal: the share of predictions above the decision threshold (`predictions_total{outcome}`), and a histogram of scores (`prediction_score`). If traffic drifts or an upstream pipeline breaks, outputs often shift before you have any ground truth.
3. **Input quality.** Missing-value rates, out-of-vocabulary categories, out-of-range values and schema-violation counts, per feature. Day 47's service rejects schema violations with a `422`, which is already a counter; unseen categories under `handle_unknown="ignore"` are silent, so count those explicitly.

Ground-truth-based quality (precision, recall) arrives late: for our build-failure model labels arrive minutes later, but for a loan default model they arrive months later. This delay is the central fact of ML monitoring (Day 53).

### Metrics: what the lab exports, and why

The service ([`service/observability.py`](../../../labs/week_10/service/observability.py)) exports:

| Metric | Type | Labels | Purpose |
| --- | --- | --- | --- |
| `http_requests_total` | counter | `route`, `method`, `status` (class: `2xx`/`4xx`/`5xx`) | Rate and error ratio |
| `http_request_duration_seconds` | histogram | `route`, `method` | Latency SLI |
| `inference_stage_duration_seconds` | histogram | `stage` (`featurize`, `onnx_run`) | Where the time goes |
| `predictions_total` | counter | `model_version`, `outcome` | Throughput in instances, output-rate drift |
| `prediction_score` | histogram | `model_version` | Output distribution |
| `predict_batch_size` | histogram | none | Batch sizes the callers actually send (Day 46) |
| `model_info` | gauge | `name`, `version`, `sha256` | Identity |

Design points worth copying:

- **Bounded labels.** The route is taken from the matched route template (and falls back to `unmatched`), never from the raw URL; the status is reduced to a class. A scanner hitting random paths cannot create new series.
- **Buckets chosen for the SLO.** A histogram's accuracy is limited by its bucket edges, and the SLO threshold must be a bucket edge to be exact. Our SLO is 100 ms, so `0.1` is an edge, and the slow-ratio rule uses `le="0.1"` directly. Prometheus's default buckets (5 ms to 10 s) would be too coarse for a service whose model takes 0.3 ms.
- **Count instances, not just requests.** A request may carry 1 or 64 rows; `predictions_total` counts rows so rates mean the same thing regardless of how callers batch.
- **Gauge for identity, counters for everything that accumulates.** Never export a "current accuracy" from the service: compute it where the labels are.

### Traces: following a request

A **trace** is a tree of **spans**. The service continues the caller's trace through the W3C **`traceparent`** header (`00-<trace id>-<parent span id>-<flags>`), so a request that came through a gateway, a feature service and then your model appears as one trace. The lab creates a server span in middleware and child spans for `featurize` and `onnx_run`. Real output from the lab (a caller sent `traceparent: 00-4bf92f35…-00f067aa…-01`):

```text
featurize          trace=4bf92f35… span=b6e02bd4… parent=dac2cffb   0.371 ms
onnx_run           trace=4bf92f35… span=105ae1f2… parent=dac2cffb   0.331 ms
POST /v1/predict   trace=4bf92f35… span=dac2cffb… parent=00f067aa   3.244 ms
continues caller's trace: True
server span attributes: {'http.route': '/v1/predict', 'http.response.status_code': 200, 'model.version': '0.3.0'}
```

All three share the caller's trace id; the two stage spans are children of the server span; and the server span's parent is the caller's span `00f067aa`. The server span took 3.2 ms in this in-process run, of which about 0.7 ms is the two stages; the remainder is outside the instrumented stages (framework, validation, serialisation). We did not break it down further. This is exactly the question traces answer: *where did the time go?*

Practical notes. Production tracing is **sampled** (head sampling at the edge, or tail sampling in the Collector so that slow and failed traces are kept). The exporter in the lab is built from the standard environment variable: when `OTEL_EXPORTER_OTLP_ENDPOINT` is set, the tracer uses the OTLP/HTTP exporter with a batch processor; otherwise spans stay in memory (which is how the tests read them). Use the semantic-convention attribute names (`http.route`, `http.response.status_code`) so that tools recognise them, and put model identity in your own namespace (`model.version`).

> **Not executed in the reference run:** export to a real OTLP Collector (and onward to Jaeger, Tempo or a vendor). The lab verifies span structure with the SDK's in-memory exporter. The OTLP exporter is a configuration path in `make_tracer`, which we did not exercise; expected behaviour per the [OpenTelemetry Python documentation](https://opentelemetry.io/docs/languages/python/).

### Prediction logging

A **prediction log** records what the model saw and said, so you can later (a) join with ground truth to compute quality, (b) build drift reference windows, (c) debug a specific complaint, and (d) retrain. Design decisions:

| Decision | The lab's choice | Why, and the alternative |
| --- | --- | --- |
| **Join key** | `request_id` (taken from the `x-request-id` header or generated) | Labels arrive later and must be attached to the right prediction. The key must be something the *label source* also knows, such as a CI run id. Pass a business id in the request if you have one. |
| **Input fingerprint** | `input_hash`: first 16 hex chars of SHA-256 over the canonicalised features | Detects duplicates and "same input, different answer after a deploy", without storing raw data. A hash is a **pseudonym**, not anonymisation: low-entropy inputs can be brute-forced, so treat it as personal data if the inputs are. |
| **Raw features** | Off by default (`log_inputs=False`) | Privacy and cost. Turn on for a sampled slice when you need drift or retraining data, to a store with access control and retention. |
| **Sampling** | Per-instance, at a configurable rate (`PREDICTION_LOG_SAMPLE_RATE`; 2% in the lab, 10% in the Day 49 manifest) | Full logging at high QPS is costly. Sample *uniformly* for statistics; keep 100% of low-confidence or error cases if you want hard examples. |
| **Model version** | On every entry | Required for attributing behaviour to a version, and for champion/challenger comparisons (Day 54). |
| **Format** | One JSON object per line to stdout, collected by the node's log agent | Lives with the platform's existing log pipeline. Use a schema and version it. |

One entry from the lab (2% sample):

```json
{"decision": "pass", "input_hash": "859b354f4747ecea", "model_version": "0.3.0", "probability": 0.158618, "request_id": "489328b6992745fdb2cd28e005270ab0", "ts": 1797736560.98654}
```

Seven entries came from about 364 scored instances. Keep logs separate from application diagnostics: prediction logs are a **data product** with their own schema, retention, access control and consumers.

> **In production:** the three things that sink prediction logging are (1) no stable join key, so labels cannot be attached; (2) logging raw inputs that include personal data into a general-purpose log index with a 365-day retention; and (3) logging only successes, so the requests that crashed the model are invisible.

### Alerting on SLOs, not on symptoms

Day 46 gave you the burn-rate table. [`k8s/prometheusrule.yaml`](../../../labs/week_10/k8s/prometheusrule.yaml) turns it into a `PrometheusRule` (a Prometheus Operator CRD):

- **Recording rules** compute the error ratio over 5 min, 30 min, 1 h and 6 h, and the share of requests slower than 100 ms. Errors are `5xx` only: a `422` means the client sent a bad request.
- **Fast burn** (page): error ratio over both 1 h and 5 min above 14.4 × 0.1%, for 2 minutes. The long window shows it matters; the short window makes the alert stop quickly after recovery.
- **Slow burn** (page): over 6 h and 30 min above 6 × 0.1%, for 15 minutes.
- **Latency SLO** (ticket): more than 5% of requests over 100 ms for 10 minutes.
- **No traffic** (ticket): `sum(rate(predictions_total[10m])) == 0` for 15 minutes. A silent upstream failure produces *no* errors; this is the alert for it.
- **Score distribution shift** (ticket): the predicted-failure share has moved more than 10 percentage points against the same hour one week earlier (`offset 1w`). That compares like with like, accounting for weekday patterns, and needs no labels.

The test file [`test_observability_rules.py`](../../../labs/week_10/test_observability_rules.py) validates the rules three ways: every metric the rules reference is actually exported by the service (or is a rule they record); the burn-rate multipliers match the policy table in `slo.py` (and the rules use the matching windows); and, if `promtool` is on the PATH, `promtool check rules` accepts the file (we ran it with v3.17.0). Rules that reference a metric that does not exist never fire, and nobody notices until the outage.

## Build (60 min)

### Step 1: run the observability lab

```bash
uv run python labs/week_10/day_050_observability.py 2>&1 | grep -v -i warn
```

It runs the real service in-process with a `TestClient` (no network), sends 30 requests of 10 rows each, six invalid requests (`language: "cobol"`), and one 64-row request, then reads each signal.

**Metrics.** What the endpoint reports after that traffic (abridged):

```text
http_requests_total{method="POST",route="/v1/predict",status="2xx"} 31.0
http_requests_total{method="POST",route="/v1/predict",status="4xx"} 6.0
predictions_total{model_version="0.3.0",outcome="fail"} 170.0
predictions_total{model_version="0.3.0",outcome="pass"} 194.0
predict_batch_size_count 31.0
model_info{name="build-failure-predictor",sha256="9b063c06b3bf",version="0.3.0"} 1.0
inference_stage_duration_seconds_count{stage="onnx_run"} 31.0
```

Check the arithmetic: 31 successful requests (30 of ten rows plus one of 64) score 364 instances, which is 170 + 194. The six rejected requests never reach the model, so they appear as `4xx` and nowhere in `predictions_total`. (The client library also emits `…_created` series; ignore them.)

**A label-free signal.** The script sends the last 1,500 runs of the normal dataset, then the last 1,500 of the drifted dataset (the one Day 53 studies: a shifted runner mix, more lines changed and a shift in branch types), in batches of 100, and reads only the change in `predictions_total`:

```text
predicted-failure rate, normal traffic :  47.5%
predicted-failure rate, drifted traffic:  64.5%
```

A 17-point rise is visible with no labels at all. It does not say *which* of "the world changed" and "the model is wrong" is true, only that something moved. That is the job of an alert: to start the investigation. (The absolute level depends on the decision threshold, 0.2 here, and on a synthetic dataset; only the movement matters.)

**Histograms to percentiles.** A Prometheus histogram stores cumulative bucket counts; `histogram_quantile` finds the bucket containing the quantile and interpolates linearly inside it. The script does it by hand on the in-process `http_request_duration_seconds` histogram:

```text
p50 ≈   7.00 ms (bucket-interpolated)
p90 ≈  19.20 ms (bucket-interpolated)
p99 ≈  66.00 ms (bucket-interpolated)
```

The answer can only be as precise as the bucket width: the p99 sits in the 50–100 ms bucket, and interpolation assumes the requests are spread evenly inside it. This is why you choose bucket edges around your SLO, and why an average of percentiles across replicas is wrong while a quantile over *summed* buckets is right. (These figures are TestClient timings on a heavily loaded host; a real server will look different.)

### Step 2: validate the alert rules

```bash
uv run pytest labs/week_10/test_observability_rules.py -q
```

If `promtool` is not installed the third test skips; you can download it from the [Prometheus releases](https://github.com/prometheus/prometheus/releases) (it is in the `prometheus-*.tar.gz` archive) and re-run. Then deliberately break the file (rename a metric in an expression) and watch the first test fail. That is the experiment that matters.

### Step 3: Friday project — "Serving runbook v1"

Consolidate Week 10 by turning the service into something a colleague could operate. Create `ml-lab/week-10/RUNBOOK.md` with these sections, each backed by something you ran this week:

1. **Service contract**: endpoints, request/response schema, an example, what `422` and `503` mean.
2. **SLOs**: the latency and availability targets, the error budget in minutes, and the alert names with their burn rates.
3. **Capacity**: from Day 46 and Day 47, the measured rows per second per replica, the batch size you recommend, the expected p99, and the number of replicas for a target load, with the assumptions.
4. **Deploy and roll back**: the image tag and digest, how a model version is promoted, how to roll back (and which of KServe's canary mechanisms applies in your mode).
5. **Dashboards**: list the six panels you would build (request rate, error ratio, p50/p95/p99, in-flight or queue depth, predicted-failure rate by model version, replica count versus HPA max) and the PromQL for each.
6. **Triage**: for each alert, the first three things to check, in order.
7. **Known gaps**: what you did not measure (for example, behaviour under a real network, GPU, or the KEDA trigger), copied honestly from the "not executed" notes this week.

Then run `uv run pytest labs/week_10 -q` and confirm green. If you substituted your own Month 2 model, note which parts of the service (schemas, featurisation) you had to change; that list is your real porting cost.

### Extension tasks

1. Add an `unseen_category_total{feature}` counter to the service for values the encoder has not seen, with a test that sends `language: "zig"` (if the schema permits) or an equivalent. Why is this a better drift signal than a PSI computed monthly?
2. Add exemplars (a trace id attached to a histogram observation) and explain how they link a latency spike to a trace.
3. Write the Collector configuration (receivers, processors, exporters) that receives OTLP from the service and exports to a local Jaeger container. Run it if you have time and document what you saw.

## Reflect (15 min)

### Check your understanding

1. Your service reports a perfect SLO for a week while the business complains the predictions are rubbish. Name three signals, none of which needs ground truth, that could have shown it.
2. Why does the fast-burn alert use two windows (1 h and 5 min)?
3. Why is `input_hash` not a safe replacement for the raw input when the data is personal?
4. A `histogram_quantile(0.99, …)` shows 100 ms exactly, for hours. What is probably happening?
5. A developer adds `user_id` as a metric label "just for debugging". What breaks, and where should that information go?

<details>
<summary>Answers</summary>

1. The predicted-positive rate and score distribution (`predictions_total`, `prediction_score`) versus the previous period; input-quality counters (missing or unseen values per feature); the distribution of a few key input features versus the training reference; agreement with a shadow or champion model.
2. The long window prevents paging on a brief blip; the short window makes the alert resolve soon after the problem ends instead of staying firing for an hour. Both must exceed the threshold.
3. A hash of a small, structured, low-entropy input can be reversed by hashing every candidate. It is a stable pseudonym useful for joins and de-duplication, but it is still derived from personal data.
4. If the quantile falls above the largest finite bucket, Prometheus returns that bucket's upper bound, so the value looks pinned. A pinned value at an edge is a sign that the buckets do not bracket the real latencies; add edges above your SLO.
5. Cardinality explosion: one time series per user per metric and label combination, which bloats memory and query cost. Put ids in logs and trace attributes, which are built for high cardinality.

</details>

### Journal prompt

In `ml-lab/journal/day-050.md`: *"If I were paged at 3 a.m. for this service, what would I wish I had measured this week? What is the one alert I would remove because it would only train me to ignore alerts?"* Add a Week 10 retrospective: which of the five days changed how you think about running models, and why.

### Study with NotebookLM

Add to your Week 10 notebook:

- this session file and your `RUNBOOK.md`,
- [`observability.py`](../../../labs/week_10/service/observability.py), [`prometheusrule.yaml`](../../../labs/week_10/k8s/prometheusrule.yaml) and [`day_050_observability.py`](../../../labs/week_10/day_050_observability.py) (upload the files),
- the Google SRE Workbook chapter [Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/) and the OpenTelemetry [Python getting-started](https://opentelemetry.io/docs/languages/python/getting-started/) page (as URLs).

Prompts to run:

1. "Explain multi-window, multi-burn-rate alerting using the numbers in my rules file. What would change for a 99.99% SLO?"
2. "What is metric cardinality, how does it hurt Prometheus, and how do I find my highest-cardinality metrics?"
3. "What is the difference between head and tail sampling in OpenTelemetry tracing, and which would I want for a model-serving service?"

## Stretch goals (optional)

- Install `kube-prometheus-stack` on a kind cluster, apply `prometheusrule.yaml`, and generate a 5xx burst (an environment variable that makes the service return `503`) to watch the fast-burn alert fire.
- Build a Grafana dashboard JSON for the six panels and keep it in the repo.
- Compute a population-stability-style comparison of `prediction_score` histograms between two windows, using only the bucket counts. Day 53 will formalise it.

## Further reading

- Google, [The Site Reliability Workbook, chapter 5: Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/).
- OpenTelemetry, [Python documentation](https://opentelemetry.io/docs/languages/python/) and the [HTTP semantic conventions](https://opentelemetry.io/docs/specs/semconv/http/http-spans/).
- W3C, [Trace Context](https://www.w3.org/TR/trace-context/).
- Prometheus, [Histograms and summaries](https://prometheus.io/docs/practices/histograms/) and [instrumentation best practices](https://prometheus.io/docs/practices/instrumentation/).
- Prometheus Operator, [`PrometheusRule` API](https://prometheus-operator.dev/docs/api-reference/api/#monitoring.coreos.com/v1.PrometheusRule).

## New terms

**Observability**, **cardinality**, **span**, **trace context** (`traceparent`), **OTLP**, **OpenTelemetry Collector**, head versus tail sampling, **prediction log**, join key, **burn rate**, multi-window alert, recording rule, **exemplar**, label-free monitoring
