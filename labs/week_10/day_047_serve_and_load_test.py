# %% [markdown]
# # Day 47 — Building an inference API: FastAPI + ONNX Runtime, schemas, health checks, load testing
#
# 1. Build the model bundle (Day 45's layout) and start the real service with uvicorn.
# 2. Probe it: liveness, readiness, the OpenAPI schema, a valid and an invalid request.
# 3. Load-test it headless with Locust: single-row requests, then 32-row requests.
#
# Binds to 127.0.0.1:18310 only.

# %%
import csv
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from labs.week_10.artifacts import ensure_bundle

HERE = Path(__file__).parent
OUT = HERE / "output"
PORT = 18310
BASE = f"http://127.0.0.1:{PORT}"
bundle = ensure_bundle()
print("bundle:", sorted(p.name for p in bundle.iterdir()))


def call(method: str, path: str, body: dict | None = None) -> tuple[int, dict | str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        BASE + path, data=data, method=method, headers={"content-type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            text = resp.read().decode()
            return resp.status, json.loads(text) if text.startswith(("{", "[")) else text
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode())


# %% [markdown]
# ## 1. Start the service
#
# `--factory` tells uvicorn that `app_from_env` returns an app (configuration comes from the
# environment, like a container). We wait on `/readyz`, not on the port: the port opens before the
# model is loaded and warmed.

# %%
env = {**os.environ, "MODEL_BUNDLE": str(bundle)}
server = subprocess.Popen(
    [
        sys.executable,
        "-m",
        "uvicorn",
        "labs.week_10.service.app:app_from_env",
        "--factory",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--log-level",
        "warning",
    ],
    env=env,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
try:
    t0 = time.time()
    while time.time() - t0 < 60:
        try:
            if call("GET", "/readyz")[0] == 200:
                break
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.2)
    print(f"ready after {time.time() - t0:.1f} s")

    # %% [markdown]
    # ## 2. Probe it

    # %%
    print("healthz:", call("GET", "/healthz"))
    print("model:  ", call("GET", "/v1/model")[1])
    example = {
        "repo": "svc-auth", "language": "python", "runner_os": "ubuntu", "branch_type": "feature",
        "lines_added": 120, "lines_deleted": 30, "files_changed": 6, "tests_changed": 1,
        "dependency_update": False, "author_tenure_days": 400, "author_recent_failures": 1,
        "hour_of_day": 14, "day_of_week": 2, "repo_flaky_tests": 3, "cache_hit": 1.0,
    }  # fmt: skip
    status, body = call("POST", "/v1/predict", {"instances": [example]})
    print("valid:  ", status, body)
    status, body = call("POST", "/v1/predict", {"instances": [{**example, "language": "cobol"}]})
    print("invalid:", status, json.dumps(body["detail"][0], sort_keys=True)[:230])
    status, body = call("POST", "/v1/predict", {"instances": [{**example, "extra": 1}]})
    print("extra:  ", status, body["detail"][0]["type"], body["detail"][0]["loc"])

    # %% [markdown]
    # ## 3. Load test (Locust, headless)
    #
    # A closed loop of 1 or 16 users with no think time: the offered load adapts to the server, so this
    # measures *capacity*, not behaviour under a fixed arrival rate. Locust shares the machine with
    # the server, so treat the numbers as a floor.

    # %%
    def load(batch: int, seconds: int = 10, users: int = 16) -> dict[str, str]:
        prefix = OUT / f"locust_b{batch}_u{users}"
        subprocess.run(
            [
                sys.executable, "-m", "locust", "-f", str(HERE / "locustfile.py"), "--headless",
                "-u", str(users), "-r", str(users), "-t", f"{seconds}s", "--host", BASE,
                "--csv", str(prefix), "--only-summary", "--loglevel", "ERROR",
            ],
            env={**env, "BATCH_SIZE": str(batch)},
            capture_output=True,
            check=False,
        )  # fmt: skip
        with open(f"{prefix}_stats.csv") as fh:
            return next(r for r in csv.DictReader(fh) if r["Name"] != "Aggregated")

    print(
        f"{'users':>5} {'rows/req':>8} {'req/s':>8} {'rows/s':>9} {'p50 ms':>8} {'p95 ms':>8} {'p99 ms':>8} {'fail':>5}"
    )
    for batch, users in ((1, 1), (1, 16), (32, 16)):
        r = load(batch, users=users)
        rps = float(r["Requests/s"])
        print(
            f"{users:>5} {batch:>8} {rps:>8.0f} {rps * batch:>9.0f} {float(r['50%']):>8.0f} "
            f"{float(r['95%']):>8.0f} {float(r['99%']):>8.0f} {r['Failure Count']:>5}"
        )
finally:
    server.terminate()
    server.wait(timeout=15)
    print("server stopped, exit code", server.returncode)
