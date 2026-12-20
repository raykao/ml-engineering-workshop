# %% [markdown]
# # Day 48 — Model servers: MLflow serving
#
# 1. Log the bundle as an MLflow pyfunc model (code-based logging, with a signature).
# 2. Serve it with `mlflow models serve` and call `/invocations`.
# 3. Compare with the FastAPI service from Day 47: same numbers, different contract.
#
# Binds to 127.0.0.1:18320. Tracking data goes to labs/week_10/output/ (git-ignored).

# %%
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature

from labs.common.data import load_ci_runs
from labs.week_10.artifacts import ensure_bundle
from labs.week_10.service.runtime import ModelRuntime
from labs.week_10.service.schemas import CIRun

HERE = Path(__file__).parent
OUT = HERE / "output"
PORT = 18320
mlflow.set_tracking_uri(f"sqlite:///{OUT / 'mlflow.db'}")
mlflow.set_experiment("day-048-serving")

bundle = ensure_bundle()
sample = load_ci_runs().tail(5)[list(CIRun.model_fields)].reset_index(drop=True)
sample["dependency_update"] = sample["dependency_update"].astype(bool)
runtime = ModelRuntime(bundle)
direct = runtime.predict_proba(sample.astype(object).where(sample.notna(), None).to_dict("records"))
print(
    sample.dtypes.value_counts().to_dict(),
    "| missing cache_hit:",
    int(sample.cache_hit.isna().sum()),
)

# %% [markdown]
# ## 1. Log the model
#
# A **signature** records the input columns and types and the output schema. MLflow's server
# enforces it: a request with a missing column is rejected before your code runs.

# %%
output_example = pd.DataFrame({"failure_probability": direct, "will_fail": direct >= 0.2})
signature = infer_signature(sample, output_example)
with mlflow.start_run(run_name="pyfunc-onnx") as run:
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=str(HERE / "mlflow_pyfunc_model.py"),
        artifacts={"bundle": str(bundle)},
        signature=signature,
        input_example=sample.head(2),
        pip_requirements=["onnxruntime", "numpy", "pandas"],
    )
    mlflow.log_params({"format": "onnx", "bundle_sha256": runtime.sha256[:12]})
print("model uri:", info.model_uri)
print(
    "signature inputs:",
    len(signature.inputs.inputs),
    "columns; outputs:",
    [o.name for o in signature.outputs.inputs],
)

# %% [markdown]
# ## 2. Serve it
#
# `--env-manager local` reuses this virtualenv. The default (`virtualenv`) builds a fresh
# environment from the model's `requirements.txt`, which is how a container build would do it.

# %%
env = {
    **os.environ,
    "MLFLOW_DISABLE_AGENT_HINT": "1",
    "MLFLOW_TRACKING_URI": mlflow.get_tracking_uri(),
}
server = subprocess.Popen(
    [
        sys.executable, "-m", "mlflow", "models", "serve", "-m", info.model_uri,
        "--host", "127.0.0.1", "-p", str(PORT), "--env-manager", "local",
    ],
    env=env,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)  # fmt: skip


def post(payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/invocations",
        data=json.dumps(payload).encode(),
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


try:
    t0 = time.time()
    while time.time() - t0 < 90:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/ping", timeout=2) as r:
                print(f"/ping -> {r.status} after {time.time() - t0:.1f} s")
                break
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.3)
    for path in ("/health", "/version"):
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=5) as r:
            print(path, "->", r.status, r.read().decode()[:60])

    # %%
    payload = {"dataframe_split": json.loads(sample.to_json(orient="split", index=False))}
    status, body = post(payload)
    served = [p["failure_probability"] for p in body["predictions"]]
    print("status", status, "| response keys:", list(body))
    print("max |served - direct| =", max(abs(a - b) for a, b in zip(served, direct, strict=True)))

    # %%
    bad = {
        "dataframe_split": {**payload["dataframe_split"], "columns": ["x"] * len(sample.columns)}
    }
    status, body = post(bad)
    print("bad columns ->", status, body.get("error_code"), "|", str(body.get("message"))[:160])

    # %% [markdown]
    # ## 3. Same model, two servers: sequential single-row latency
    #
    # One client, 200 requests, no concurrency. Round-trip time including JSON, HTTP and the
    # model. (Your numbers depend on how busy the machine is.)

    # %%
    fastapi_port = 18321
    api = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "labs.week_10.service.app:app_from_env", "--factory",
            "--host", "127.0.0.1", "--port", str(fastapi_port), "--log-level", "warning",
        ],
        env={**os.environ, "MODEL_BUNDLE": str(bundle)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{fastapi_port}/readyz", timeout=2).close()
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.2)
        one_row = sample.head(1)
        mlflow_body = json.dumps(
            {"dataframe_split": json.loads(one_row.to_json(orient="split", index=False))}
        ).encode()
        api_row = json.loads(one_row.to_json(orient="records"))[0]
        api_row["cache_hit"] = None if pd.isna(api_row["cache_hit"]) else api_row["cache_hit"]
        api_body = json.dumps({"instances": [api_row]}).encode()
        targets = {
            "MLflow /invocations": (f"http://127.0.0.1:{PORT}/invocations", mlflow_body),
            "FastAPI /v1/predict": (f"http://127.0.0.1:{fastapi_port}/v1/predict", api_body),
        }
        for label, (url, body) in targets.items():
            times = []
            for i in range(220):
                req = urllib.request.Request(
                    url, data=body, headers={"content-type": "application/json"}
                )
                t0 = time.perf_counter()
                urllib.request.urlopen(req, timeout=10).read()
                if i >= 20:  # drop warm-up
                    times.append((time.perf_counter() - t0) * 1000)
            times.sort()
            print(f"{label:<22} p50 {times[100]:>6.2f} ms   p95 {times[190]:>6.2f} ms")
    finally:
        api.terminate()
        api.wait(timeout=15)
finally:
    server.terminate()
    server.wait(timeout=20)
    print("servers stopped")
