# %% [markdown]
# # Day 59 — Build: CI/CD with eval gates, attestations, deployment, monitoring
#
# 1. the workflow's job graph, and actionlint on it (if installed)
# 2. the eval gate *as CI runs it*: the CLI, its exit code, and the report CI would publish
# 3. the supply chain you can check locally: bundle checksums, then what CI adds on GitHub
# 4. monitoring: serve the model in-process, replay normal then drifted traffic through the real
#    API, and let `monitor.py` judge the prediction log against thresholds from `evals.yaml`
#
# The workflow itself runs only on GitHub; this script exercises every piece it calls.

# %%
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from fastapi.testclient import TestClient

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from labs.week_09.features import frame_to_onnx_feed
from labs.week_09.onnx_tools import positive_probability
from labs.week_09.servable import get_splits
from labs.week_10.payloads import frame_to_payloads
from labs.week_10.service.app import create_app
from labs.week_10.service.observability import Observability
from labs.week_10.service.runtime import ModelRuntime
from labs.week_12.candidates import build_candidate
from labs.week_12.monitor import check_window, render
from labs.week_12.spec import load_spec

HERE = Path(__file__).parent
OUT = HERE / "output" / "day59"
shutil.rmtree(OUT, ignore_errors=True)
spec = load_spec()
splits = get_splits()

# %% [markdown]
# ## 1. The workflow's shape

# %%
wf = yaml.safe_load((HERE / "workflows" / "ci-cd.yml").read_text())
for name, job in wf["jobs"].items():
    needs = job.get("needs", [])
    perms = job.get("permissions", wf["permissions"])
    print(f"{name:18s} needs={needs!s:34s} permissions={perms}")
actionlint = shutil.which("actionlint") or str(Path.home() / "go/bin/actionlint")
if Path(actionlint).exists():
    done = subprocess.run([actionlint, str(HERE / "workflows" / "ci-cd.yml")], check=False)
    print("actionlint exit code:", done.returncode)

# %% [markdown]
# ## 2. The gate as a CI step: exit code 0 ships, exit code 1 stops

# %%
for kind in ("good", "shuffled"):
    bundle, reference = build_candidate(kind, OUT / kind / "bundle", splits, spec)
    np.save(OUT / kind / "parity_reference.npy", reference)
    done = subprocess.run(
        [sys.executable, "-m", "labs.week_12.eval_gate", "--bundle", str(bundle),
         "--reference", str(OUT / kind / "parity_reference.npy"),
         "--report", str(OUT / kind / "gate.json")],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    print(f"--- candidate '{kind}': exit code {done.returncode}")
    print("\n".join(line for line in done.stdout.splitlines() if "FAIL" in line or "###" in line))

# %% [markdown]
# ## 3. What can be verified without GitHub

# %%
good = OUT / "good" / "bundle"
print(
    subprocess.run(
        ["sha256sum", "-c", "SHA256SUMS"], cwd=good, capture_output=True, text=True, check=False
    ).stdout
)
print("Attestation (not executed here): in CI, `actions/attest` signs a SLSA provenance statement")
print("binding the image digest to this workflow run; `gh attestation verify` checks it.")

# %% [markdown]
# ## 4. Monitoring: replay normal, then drifted traffic through the real API

# %%
runtime = ModelRuntime(good)
reference = positive_probability(runtime.session.run(None, frame_to_onnx_feed(splits.test_raw)))


def replay(frame, n=1500):
    log: list[dict] = []
    obs = Observability(
        model_name=runtime.name, model_version=runtime.version, model_sha256=runtime.sha256,
        prediction_sink=log.append, log_inputs=True, seed=0,
    )  # fmt: skip
    client = TestClient(create_app(runtime=runtime, observability=obs))
    payloads = frame_to_payloads(frame.tail(n))
    with client:
        for i in range(0, len(payloads), 100):
            assert (
                client.post("/v1/predict", json={"instances": payloads[i : i + 100]}).status_code
                == 200
            )
    import pandas as pd

    return pd.DataFrame(log)


ref_features = splits.train_raw
for label, frame in (
    ("normal traffic", load_ci_runs()),
    ("drifted traffic", load_ci_runs(drifted=True)),
):
    log = replay(frame)
    report = check_window(reference, log, spec, reference_features=ref_features)
    print(f"\n== {label}: {len(log)} logged predictions")
    print(render(report))
    if report.features is not None:
        print(report.features.head(4)[["feature", "psi", "verdict"]].to_string(index=False))

print("\n== too little data")
print(render(check_window(reference, log.head(50), spec)))
print("\nfeature columns monitored:", len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES))
