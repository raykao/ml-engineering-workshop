"""Metrics, traces and prediction logs for the service (Day 50).

Three signals, one object:

* **Metrics** (Prometheus): cheap aggregates; what dashboards and alerts read.
* **Traces** (OpenTelemetry): one request's path through the stages; what you read when a
  specific request was slow.
* **Prediction logs** (JSON lines): what the model saw and said; what you need to compute quality
  and drift later, once labels or a reference window exist.

Each ``Observability`` owns its own Prometheus registry, so tests can build many apps in one
process without "duplicated timeseries" errors.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import random
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import propagate, trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
SCORE_BUCKETS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
prediction_logger = logging.getLogger("prediction")


def make_tracer(exporter: SpanExporter | None = None, *, batch: bool = False) -> trace.Tracer:
    """A tracer from a private provider (no global state).

    Pass an exporter, or set ``OTEL_EXPORTER_OTLP_ENDPOINT`` and one is built for OTLP over HTTP.
    """
    import os

    provider = TracerProvider(resource=Resource.create({"service.name": "failure-predictor"}))
    if exporter is None and os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter, batch = OTLPSpanExporter(), True
    if exporter is not None:
        provider.add_span_processor(
            BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter)
        )
    return provider.get_tracer("labs.week_10.service")


def _log_to_stdout(record: dict[str, Any]) -> None:
    prediction_logger.info(json.dumps(record, separators=(",", ":"), sort_keys=True))


class Observability:
    def __init__(
        self,
        *,
        model_name: str,
        model_version: str,
        model_sha256: str,
        registry: CollectorRegistry | None = None,
        tracer: trace.Tracer | None = None,
        prediction_sink: Callable[[dict[str, Any]], None] | None = None,
        sample_rate: float = 1.0,
        log_inputs: bool = False,
        seed: int | None = None,
    ) -> None:
        self.registry = registry or CollectorRegistry()
        self.tracer = tracer
        self.prediction_sink = prediction_sink or _log_to_stdout
        self.sample_rate = sample_rate
        self.log_inputs = log_inputs
        self._rng = random.Random(seed)
        self.model_version = model_version

        self.http_requests = Counter(
            "http_requests_total",
            "HTTP requests by route, method and status class",
            ["route", "method", "status"],
            registry=self.registry,
        )
        self.http_duration = Histogram(
            "http_request_duration_seconds",
            "End-to-end request latency as seen by the server",
            ["route", "method"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.stage_duration = Histogram(
            "inference_stage_duration_seconds",
            "Time spent in each stage of a prediction",
            ["stage"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.predictions = Counter(
            "predictions_total",
            "Scored instances by outcome (decision at the manifest threshold)",
            ["model_version", "outcome"],
            registry=self.registry,
        )
        self.scores = Histogram(
            "prediction_score",
            "Distribution of predicted failure probability (the model's output drift signal)",
            ["model_version"],
            buckets=SCORE_BUCKETS,
            registry=self.registry,
        )
        self.batch_size = Histogram(
            "predict_batch_size",
            "Instances per /v1/predict call",
            buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256),
            registry=self.registry,
        )
        self.model_info = Gauge(
            "model_info",
            "Constant 1; labels identify the loaded model",
            ["name", "version", "sha256"],
            registry=self.registry,
        )
        self.model_info.labels(model_name, model_version, model_sha256[:12]).set(1)

    # --- metrics ---------------------------------------------------------------------------
    def metrics_payload(self) -> bytes:
        return generate_latest(self.registry)

    async def observe_request(self, request: Any, call_next: Callable[[Any], Any]) -> Any:
        """ASGI middleware body: one server span plus request count and latency."""
        ctx = propagate.extract(dict(request.headers))
        start = time.perf_counter()
        token = otel_context.attach(ctx) if self.tracer else None
        span_cm: contextlib.AbstractContextManager[Any] = (
            self.tracer.start_as_current_span(
                f"{request.method} {request.url.path}", kind=trace.SpanKind.SERVER
            )
            if self.tracer
            else contextlib.nullcontext()
        )
        try:
            with span_cm as span:
                response = await call_next(request)
                route_obj = request.scope.get("route")
                route = getattr(route_obj, "path", "unmatched")  # never the raw URL: cardinality
                if span is not None:
                    span.update_name(f"{request.method} {route}")
                    span.set_attribute("http.route", route)
                    span.set_attribute("http.response.status_code", response.status_code)
                    span.set_attribute("model.version", self.model_version)
                self.http_requests.labels(
                    route, request.method, f"{response.status_code // 100}xx"
                ).inc()
                self.http_duration.labels(route, request.method).observe(
                    time.perf_counter() - start
                )
                return response
        finally:
            if token is not None:
                otel_context.detach(token)

    @contextlib.contextmanager
    def stage(self, name: str, **attributes: Any) -> Iterator[None]:
        """Time a stage as a histogram observation and, when tracing is on, a child span."""
        start = time.perf_counter()
        span_cm = (
            self.tracer.start_as_current_span(name, attributes=attributes)
            if self.tracer
            else contextlib.nullcontext()
        )
        try:
            with span_cm:
                yield
        finally:
            self.stage_duration.labels(name).observe(time.perf_counter() - start)

    def record_predictions(
        self,
        *,
        request_id: str,
        threshold: float,
        records: Sequence[Mapping[str, Any]],
        probabilities: Sequence[float],
    ) -> None:
        """Update metrics for every instance and log a sampled subset."""
        self.batch_size.observe(len(probabilities))
        for rec, p in zip(records, probabilities, strict=True):
            outcome = "fail" if p >= threshold else "pass"
            self.predictions.labels(self.model_version, outcome).inc()
            self.scores.labels(self.model_version).observe(float(p))
            if self._rng.random() < self.sample_rate:
                entry: dict[str, Any] = {
                    "ts": time.time(),
                    "request_id": request_id,
                    "model_version": self.model_version,
                    "probability": round(float(p), 6),
                    "decision": outcome,
                    # A stable join key for later labels, without storing the raw features.
                    "input_hash": hashlib.sha256(
                        json.dumps(rec, sort_keys=True, default=str).encode()
                    ).hexdigest()[:16],
                }
                if self.log_inputs:
                    entry["features"] = dict(rec)
                self.prediction_sink(entry)
