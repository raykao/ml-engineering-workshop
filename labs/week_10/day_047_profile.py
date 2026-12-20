# %% [markdown]
# # Day 47 (continued) — Where does a single-row request spend its time?
#
# Times each layer of the service in isolation, in one process, with no network:
# the model call, request validation, and the full ASGI stack through FastAPI's `TestClient`
# (which adds its own overhead, so read the last two rows as an upper bound).

# %%
import time
from collections.abc import Callable

from fastapi.testclient import TestClient

from labs.week_10.artifacts import ensure_bundle
from labs.week_10.service.app import create_app
from labs.week_10.service.observability import Observability
from labs.week_10.service.runtime import ModelRuntime
from labs.week_10.service.schemas import CIRun, PredictRequest

EXAMPLE = CIRun.model_config["json_schema_extra"]["examples"][0]
runtime = ModelRuntime(ensure_bundle())
runtime.warm_up()


def per_call_ms(fn: Callable[[], object], n: int) -> float:
    fn()  # warm-up
    start = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - start) / n * 1000


print(f"{'layer':44} {'ms per call':>12}")
print(
    f"{'featurize + ONNX Runtime (1 row)':44} "
    f"{per_call_ms(lambda: runtime.predict_proba([EXAMPLE]), 1000):12.3f}"
)
print(
    f"{'pydantic validation of the request body':44} "
    f"{per_call_ms(lambda: PredictRequest.model_validate({'instances': [EXAMPLE]}), 1000):12.3f}"
)
for label, obs in (
    ("full stack, TestClient, no observability", None),
    (
        "full stack, TestClient, metrics middleware",
        Observability(model_name="m", model_version="v", model_sha256="0" * 64),
    ),
):
    with TestClient(create_app(runtime=runtime, observability=obs)) as client:
        ms = per_call_ms(lambda c=client: c.post("/v1/predict", json={"instances": [EXAMPLE]}), 300)
    print(f"{label:44} {ms:12.3f}")
