# %% [markdown]
# # Day 60 — Demo day and Phase 1 self-assessment
#
# The whole capstone in one run, the way you would demo it:
#
# 1. train, package and track a candidate (`pipeline.py`)
# 2. gate it against `evals.yaml` (`eval_gate.py`)
# 3. serve it with the real service on a local port and smoke-test it (`smoke.py`)
# 4. replay drifted traffic and let the monitor alert (`monitor.py`)
# 5. score the reference implementation against the rubric, honestly
#
# Docker, Kubernetes and GitHub Actions were exercised on Days 58 and 59; this script is the part
# you can always rerun in under two minutes on a laptop.

# %%
import shutil
import threading
import time
from pathlib import Path

import pandas as pd
import uvicorn

from labs.common.data import load_ci_runs
from labs.week_09.features import frame_to_onnx_feed
from labs.week_09.onnx_tools import positive_probability
from labs.week_10.payloads import frame_to_payloads
from labs.week_10.service.app import create_app
from labs.week_10.service.observability import Observability
from labs.week_10.service.runtime import ModelRuntime
from labs.week_11 import ml_test_score
from labs.week_12 import rubric
from labs.week_12.eval_gate import evaluate_candidate
from labs.week_12.monitor import check_window, render
from labs.week_12.pipeline import train_and_package
from labs.week_12.smoke import run_smoke
from labs.week_12.spec import load_spec

HERE = Path(__file__).parent
OUT = HERE / "output" / "day60"
shutil.rmtree(OUT, ignore_errors=True)
spec = load_spec()
PORT = 18303

# %% [markdown]
# ## 1–2. Train, package, track, gate

# %%
cand = train_and_package(OUT / "run", register=True)
report = evaluate_candidate(
    cand.bundle,
    spec,
    splits=cand.splits,
    reference_scores=cand.pipeline.predict_proba(cand.splits.X_test)[:, 1],
)
print(report.to_markdown())
assert report.passed, "the gate stops the demo here, as it should"

# %% [markdown]
# ## 3. Serve and smoke-test (a real HTTP server on a local port)

# %%
runtime = ModelRuntime(cand.bundle)
prediction_log: list[dict] = []
obs = Observability(
    model_name=runtime.name,
    model_version=runtime.version,
    model_sha256=runtime.sha256,
    prediction_sink=prediction_log.append,
    seed=0,
)
server = uvicorn.Server(
    uvicorn.Config(
        create_app(runtime=runtime, observability=obs),
        host="127.0.0.1",
        port=PORT,
        log_level="warning",
    )
)
thread = threading.Thread(target=server.run, daemon=True)
thread.start()
try:
    steps = run_smoke(
        f"http://127.0.0.1:{PORT}",
        expect_sha256=runtime.sha256,
        expect_name=spec.name,
        threshold=spec.threshold,
        wait_seconds=30,
    )
    for s in steps:
        print(f"{'PASS' if s.ok else 'FAIL'}  {s.name}: {s.detail}")
    assert all(s.ok for s in steps)

    # %% [markdown]
    # ## 4. Drifted traffic through the live server, then the monitor

    # %%
    import json
    import urllib.request

    def post(rows: list[dict]) -> None:
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/v1/predict",
            data=json.dumps({"instances": rows}).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=10).read()

    prediction_log.clear()
    payloads = frame_to_payloads(load_ci_runs(drifted=True).tail(1500))
    for i in range(0, len(payloads), 100):
        post(payloads[i : i + 100])
finally:
    server.should_exit = True
    thread.join(timeout=10)
    time.sleep(0.2)

reference = positive_probability(
    runtime.session.run(None, frame_to_onnx_feed(cand.splits.test_raw))
)
print(render(check_window(reference, pd.DataFrame(prediction_log), spec)))

# %% [markdown]
# ## 5. Score the reference implementation, honestly

# %%
SELF = {
    "evals_first": 3,  # spec before model, reasons per threshold, baseline, slices, behaviour
    "data": 2,  # validated and fingerprinted; the split is random, not time-based
    "training": 3,
    "packaging": 3,
    "serving": 2,  # load test lives in Week 10, not in the capstone's CI
    "kubernetes": 2,  # deployed and rolled back on kind; HPA never driven under load here
    "cicd": 2,  # lints clean and every step ran locally, but the workflow never ran on GitHub
    "monitoring": 2,  # the monitor is a script, not a scheduled job with paging
    "communication": 2,
}
result = rubric.score(SELF)
print(rubric.render())
print("\nreference self-score:", result)
print("artifacts present:", rubric.reference_artifacts())
print("\nML Test Score (workshop build-failure predictor):")
print({k: round(v, 1) for k, v in ml_test_score.section_scores().items()})
print(
    "final:", ml_test_score.final_score(), "-", ml_test_score.interpret(ml_test_score.final_score())
)
