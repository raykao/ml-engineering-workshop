"""The same model as a BentoML 1.4 service, with server-side adaptive batching.

BentoML is **not** a course dependency. To try this file, use a scratch environment::

    uv venv .bento-venv && uv pip install --python .bento-venv/bin/python \
        bentoml onnxruntime pandas numpy pydantic
    MODEL_BUNDLE=labs/week_10/output/bundle PYTHONPATH=. \
        .bento-venv/bin/bentoml serve labs.week_10.bento_service:FailurePredictor --port 18322
"""

from __future__ import annotations

import os

import bentoml

from labs.week_10.service.runtime import ModelRuntime
from labs.week_10.service.schemas import CIRun


@bentoml.service(resources={"cpu": "1"}, traffic={"timeout": 30, "max_concurrency": 64})
class FailurePredictor:
    def __init__(self) -> None:
        self.runtime = ModelRuntime(os.environ.get("MODEL_BUNDLE", "/model"))
        self.runtime.warm_up()

    # batchable=True: BentoML's dispatcher merges concurrent calls into one list before this runs.
    @bentoml.api(batchable=True, max_batch_size=64, max_latency_ms=50)
    def predict(self, instances: list[CIRun]) -> list[float]:
        return self.runtime.predict_proba([i.model_dump() for i in instances]).tolist()
