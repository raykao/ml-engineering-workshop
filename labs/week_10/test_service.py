"""Tests for the inference service: contract, skew, readiness, observability."""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from labs.week_09.features import frame_to_onnx_feed
from labs.week_09.servable import get_splits
from labs.week_10.artifacts import ensure_bundle
from labs.week_10.service.app import create_app
from labs.week_10.service.observability import Observability, make_tracer
from labs.week_10.service.runtime import BundleError, ModelRuntime
from labs.week_10.service.schemas import CIRun

VALID = CIRun.model_config["json_schema_extra"]["examples"][0]


@pytest.fixture(scope="module")
def bundle():
    return ensure_bundle()


@pytest.fixture(scope="module")
def runtime(bundle):
    rt = ModelRuntime(bundle)
    rt.warm_up()
    return rt


@pytest.fixture
def client(runtime):
    with TestClient(create_app(runtime=runtime)) as c:
        yield c


def _records(df, n):
    cols = [c for c in CIRun.model_fields]
    out = df[cols].head(n).astype(object).where(df[cols].head(n).notna(), None)
    return [
        {k: (bool(v) if k == "dependency_update" else v) for k, v in row.items()}
        for row in out.to_dict("records")
    ]


def test_probes(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").status_code == 200


def test_http_prediction_matches_direct_onnx_call(client, runtime):
    """Training-serving skew test: the JSON path must produce the same numbers as the feed path."""
    raw = get_splits().test_raw
    n = 60
    records = [
        {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
        for r in _records(raw, n)
    ]
    body = client.post("/v1/predict", json={"instances": records}).json()
    served = np.array([p["failure_probability"] for p in body["predictions"]])
    direct = runtime.run(frame_to_onnx_feed(raw.head(n)))
    assert np.allclose(served, direct, atol=1e-6)
    assert body["model_name"] == "build-failure-predictor"
    assert all(
        p["will_fail"] == (p["failure_probability"] >= body["threshold"])
        for p in body["predictions"]
    )


def test_missing_cache_hit_is_accepted(client):
    r = client.post("/v1/predict", json={"instances": [{**VALID, "cache_hit": None}]})
    assert r.status_code == 200


@pytest.mark.parametrize(
    "mutation",
    [
        {"language": "cobol"},
        {"hour_of_day": 24},
        {"lines_added": -1},
        {"unexpected_field": 1},
        {"cache_hit": 2.0},
    ],
)
def test_invalid_requests_are_rejected_before_the_model(client, mutation):
    r = client.post("/v1/predict", json={"instances": [{**VALID, **mutation}]})
    assert r.status_code == 422


def test_batch_size_limits(client):
    assert client.post("/v1/predict", json={"instances": []}).status_code == 422
    assert client.post("/v1/predict", json={"instances": [VALID] * 257}).status_code == 422


def test_request_id_is_echoed(client):
    r = client.post("/v1/predict", json={"instances": [VALID]}, headers={"x-request-id": "abc-1"})
    assert r.headers["x-request-id"] == "abc-1" and r.json()["request_id"] == "abc-1"


def test_tampered_bundle_is_live_but_not_ready(bundle, tmp_path):
    copy = tmp_path / "bundle"
    shutil.copytree(bundle, copy)
    with open(copy / "model.onnx", "ab") as fh:
        fh.write(b"\0")
    with pytest.raises(BundleError):
        ModelRuntime(copy)
    with TestClient(create_app(bundle=copy)) as c:
        assert c.get("/healthz").status_code == 200
        r = c.get("/readyz")
        assert r.status_code == 503 and "checksum mismatch" in r.json()["detail"]
        assert c.post("/v1/predict", json={"instances": [VALID]}).status_code == 503


def test_checksum_file_must_cover_the_model(bundle, tmp_path):
    copy = tmp_path / "bundle"
    shutil.copytree(bundle, copy)
    lines = (copy / "SHA256SUMS").read_text().splitlines()
    (copy / "SHA256SUMS").write_text("\n".join(x for x in lines if "model.onnx" not in x) + "\n")
    with pytest.raises(BundleError, match="does not cover"):
        ModelRuntime(copy)


def test_cpu_provider_requested_but_cuda_is_refused(bundle):
    with pytest.raises(BundleError, match="providers not active"):
        ModelRuntime(bundle, providers=("CUDAExecutionProvider",))


@pytest.fixture
def observed(runtime):
    exporter = InMemorySpanExporter()
    logs: list[dict] = []
    obs = Observability(
        model_name=runtime.name,
        model_version=runtime.version,
        model_sha256=runtime.sha256,
        tracer=make_tracer(exporter),
        prediction_sink=logs.append,
        seed=0,
    )
    with TestClient(create_app(runtime=runtime, observability=obs)) as c:
        yield c, exporter, logs


def test_metrics_endpoint_counts_requests_and_predictions(observed):
    c, _, _ = observed
    c.post("/v1/predict", json={"instances": [VALID, VALID]})
    c.post("/v1/predict", json={"instances": [{**VALID, "language": "cobol"}]})
    text = c.get("/metrics").text
    assert 'http_requests_total{method="POST",route="/v1/predict",status="2xx"} 1.0' in text
    assert 'http_requests_total{method="POST",route="/v1/predict",status="4xx"} 1.0' in text
    assert "predict_batch_size_count 1.0" in text
    assert 'inference_stage_duration_seconds_count{stage="onnx_run"} 1.0' in text
    assert "model_info{" in text


def test_spans_form_a_tree_and_continue_the_callers_trace(observed):
    c, exporter, _ = observed
    caller_trace = "4bf92f3577b34da6a3ce929d0e0e4736"
    c.post(
        "/v1/predict",
        json={"instances": [VALID]},
        headers={"traceparent": f"00-{caller_trace}-00f067aa0ba902b7-01"},
    )
    spans = {s.name: s for s in exporter.get_finished_spans()}
    server = spans["POST /v1/predict"]
    assert format(server.context.trace_id, "032x") == caller_trace
    for child in ("featurize", "onnx_run"):
        assert spans[child].parent.span_id == server.context.span_id
    assert server.attributes["http.route"] == "/v1/predict"


def test_prediction_log_has_join_key_and_no_raw_features_by_default(observed):
    c, _, logs = observed
    c.post("/v1/predict", json={"instances": [VALID]}, headers={"x-request-id": "r-9"})
    assert len(logs) == 1
    entry = logs[0]
    assert entry["request_id"] == "r-9" and len(entry["input_hash"]) == 16
    assert "features" not in entry
