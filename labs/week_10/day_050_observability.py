# %% [markdown]
# # Day 50 — Observability for models: metrics, logs, traces (OpenTelemetry), prediction logging
#
# Runs the real service in-process (FastAPI `TestClient`) with all three signals switched on:
#
# 1. **metrics**: send normal, invalid and batched traffic; read `/metrics`
# 2. **traces**: a caller's W3C `traceparent` is continued; print the span tree
# 3. **prediction logs**: sampled JSON lines with a join key, no raw features by default
# 4. **a model-specific signal**: the predicted-failure rate on this year's traffic versus a
#    drifted year, visible from `predictions_total` alone, with no labels
# 5. **histograms to percentiles**: do by hand what PromQL's `histogram_quantile` does
#
# No network, no containers. A real deployment adds a Prometheus scrape and an OTLP collector.

# %%
import json

from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client.parser import text_string_to_metric_families

from labs.common.data import load_ci_runs
from labs.week_10.artifacts import ensure_bundle
from labs.week_10.payloads import frame_to_payloads, payload_pool
from labs.week_10.service.app import create_app
from labs.week_10.service.observability import Observability, make_tracer
from labs.week_10.service.runtime import ModelRuntime

runtime = ModelRuntime(ensure_bundle())
runtime.warm_up()
spans = InMemorySpanExporter()
logs: list[dict] = []
obs = Observability(
    model_name=runtime.name,
    model_version=runtime.version,
    model_sha256=runtime.sha256,
    tracer=make_tracer(spans),
    prediction_sink=logs.append,
    sample_rate=0.02,
    seed=7,
)
client = TestClient(create_app(runtime=runtime, observability=obs))
client.__enter__()
pool = payload_pool(600)

# %% [markdown]
# ## 1. Metrics

# %%
for i in range(0, 300, 10):
    client.post("/v1/predict", json={"instances": pool[i : i + 10]})
for _ in range(6):
    client.post("/v1/predict", json={"instances": [{**pool[0], "language": "cobol"}]})  # 422
client.post("/v1/predict", json={"instances": pool[:64]}, headers={"x-request-id": "demo-1"})

text = client.get("/metrics").text
keep = ("http_requests_total", "predictions_total", "model_info", "predict_batch_size_count")
for line in text.splitlines():
    if line.startswith(keep) or 'stage="onnx_run"' in line and line.startswith("inference_stage"):
        print(line)

# %% [markdown]
# ## 2. Traces

# %%
spans.clear()
caller = "4bf92f3577b34da6a3ce929d0e0e4736"
client.post(
    "/v1/predict",
    json={"instances": pool[:5]},
    headers={"traceparent": f"00-{caller}-00f067aa0ba902b7-01", "x-request-id": "demo-2"},
)
for s in spans.get_finished_spans():
    parent = format(s.parent.span_id, "016x") if s.parent else "-"
    print(
        f"{s.name:22} trace={format(s.context.trace_id, '032x')[:8]}… "
        f"span={format(s.context.span_id, '016x')[:8]}… parent={parent[:8]:8} "
        f"{(s.end_time - s.start_time) / 1e6:7.3f} ms"
    )
print("continues caller's trace:", format(s.context.trace_id, "032x") == caller)
print("server span attributes:", dict(spans.get_finished_spans()[-1].attributes))

# %% [markdown]
# ## 3. Prediction logs (sampled at 2%)

# %%
print(f"{len(logs)} sampled entries so far; first two:")
for entry in logs[:2]:
    print(json.dumps(entry, sort_keys=True))

# %% [markdown]
# ## 4. A label-free model signal: the predicted-failure rate


# %%
def fail_rate(drifted: bool, n: int = 1500) -> float:
    rows = frame_to_payloads(load_ci_runs(drifted=drifted).tail(n))
    before = _counter("fail")
    for i in range(0, n, 100):
        client.post("/v1/predict", json={"instances": rows[i : i + 100]})
    return (_counter("fail") - before) / n


def _counter(outcome: str) -> float:
    for fam in text_string_to_metric_families(client.get("/metrics").text):
        for s in fam.samples:
            if s.name == "predictions_total" and s.labels["outcome"] == outcome:
                return s.value
    return 0.0


normal, drifted = fail_rate(False), fail_rate(True)
print(f"predicted-failure rate, normal traffic : {normal:6.1%}")
print(f"predicted-failure rate, drifted traffic: {drifted:6.1%}")

# %% [markdown]
# ## 5. From histogram buckets to a percentile (what `histogram_quantile` does)


# %%
def quantile_from_buckets(q: float, buckets: list[tuple[float, float]]) -> float:
    """Linear interpolation inside the bucket that contains the q-th observation."""
    total = buckets[-1][1]
    rank = q * total
    prev_le, prev_count = 0.0, 0.0
    for le, count in buckets:
        if count >= rank:
            if le == float("inf"):
                return prev_le
            return prev_le + (le - prev_le) * (rank - prev_count) / max(count - prev_count, 1e-12)
        prev_le, prev_count = le, count
    return prev_le


buckets = []
for fam in text_string_to_metric_families(client.get("/metrics").text):
    for s in fam.samples:
        if s.name == "http_request_duration_seconds_bucket" and s.labels["route"] == "/v1/predict":
            buckets.append((float(s.labels["le"]), s.value))
buckets.sort()
for q in (0.5, 0.9, 0.99):
    print(
        f"p{int(q * 100):<2} ≈ {quantile_from_buckets(q, buckets) * 1000:6.2f} ms (bucket-interpolated)"
    )
print("bucket edges (s):", [b for b, _ in buckets])
client.__exit__(None, None, None)
