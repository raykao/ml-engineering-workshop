"""FastAPI application factory for the Build Failure Predictor."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from labs.week_10.service.observability import Observability, make_tracer
from labs.week_10.service.runtime import BundleError, ModelRuntime
from labs.week_10.service.schemas import ModelInfo, Prediction, PredictRequest, PredictResponse


def create_app(
    bundle: Path | str | None = None,
    runtime: ModelRuntime | None = None,
    observability: Observability | None = None,
) -> FastAPI:
    """Build the app. ``runtime`` lets tests inject a model; otherwise load ``bundle``.

    The bundle path defaults to the ``MODEL_BUNDLE`` environment variable, which is how a container
    or a Kubernetes pod points the same image at a different model.
    """
    bundle_path = Path(bundle or os.environ.get("MODEL_BUNDLE", "/model"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = runtime
        app.state.load_error = None
        if runtime is None:
            try:
                loaded = ModelRuntime(bundle_path)
                loaded.warm_up()
                app.state.runtime = loaded
            except (BundleError, OSError, KeyError, ValueError) as exc:
                # Stay up but not ready: the liveness probe passes, readiness fails, and the
                # reason is visible. Crash-looping would hide it behind restart back-off.
                app.state.load_error = f"{type(exc).__name__}: {exc}"
        yield
        app.state.runtime = None  # readiness flips to 503 while in-flight requests drain

    app = FastAPI(title="Build Failure Predictor", version="0.3.0", lifespan=lifespan)
    obs = observability
    if obs is not None:
        app.middleware("http")(obs.observe_request)

        @app.get("/metrics", include_in_schema=False)
        def metrics() -> Response:
            return Response(obs.metrics_payload(), media_type="text/plain; version=0.0.4")

    @app.get("/healthz", summary="Liveness: the process is up")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", summary="Readiness: the model is loaded and warm")
    def readyz(request: Request) -> JSONResponse:
        if request.app.state.runtime is None:
            detail = request.app.state.load_error or "model not loaded"
            return JSONResponse({"status": "not ready", "detail": detail}, status_code=503)
        return JSONResponse({"status": "ready"})

    @app.get("/v1/model", response_model=ModelInfo)
    def model_info(request: Request) -> ModelInfo:
        rt = _require_runtime(request)
        return ModelInfo(
            name=rt.name,
            version=rt.version,
            threshold=rt.threshold,
            sha256=rt.sha256,
            providers=rt.session.get_providers(),
            onnx_inputs=rt.input_names,
        )

    # A plain `def`, not `async def`: FastAPI runs it in a worker thread, and ONNX Runtime releases
    # the GIL while it computes. An `async def` calling `session.run` would block the event loop.
    @app.post("/v1/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request, response: Response) -> PredictResponse:
        rt = _require_runtime(request)
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        response.headers["x-request-id"] = request_id
        records = [inst.model_dump() for inst in body.instances]
        if obs is None:
            probabilities = rt.predict_proba(records)
        else:
            with obs.stage("featurize", batch=len(records)):
                feed = rt.featurize(records)
            with obs.stage("onnx_run", batch=len(records)):
                probabilities = rt.run(feed)
            obs.record_predictions(
                request_id=request_id,
                threshold=rt.threshold,
                records=records,
                probabilities=probabilities,
            )
        return PredictResponse(
            request_id=request_id,
            model_name=rt.name,
            model_version=rt.version,
            threshold=rt.threshold,
            predictions=[
                Prediction(failure_probability=float(p), will_fail=bool(p >= rt.threshold))
                for p in probabilities
            ],
        )

    return app


def _require_runtime(request: Request) -> ModelRuntime:
    rt: ModelRuntime | None = request.app.state.runtime
    if rt is None:
        raise HTTPException(status_code=503, detail="model not ready")
    return rt


def app_from_env() -> FastAPI:
    """Entry point for ``uvicorn --factory`` in containers: metrics on, config from the environment."""
    bundle = Path(os.environ.get("MODEL_BUNDLE", "/model"))
    try:  # peek at the manifest so metric labels carry the real model identity
        manifest = json.loads((bundle / "manifest.json").read_text())
        name, version = manifest["name"], manifest["version"]
        sha = hashlib.sha256((bundle / "model.onnx").read_bytes()).hexdigest()
    except (OSError, KeyError, ValueError):
        name = version = sha = "unknown"  # /readyz will report why the model did not load
    obs = Observability(
        model_name=name,
        model_version=version,
        model_sha256=sha,
        tracer=make_tracer() if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") else None,
        sample_rate=float(os.environ.get("PREDICTION_LOG_SAMPLE_RATE", "1.0")),
    )
    return create_app(bundle=bundle, observability=obs)
