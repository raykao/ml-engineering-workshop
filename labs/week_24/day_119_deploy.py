# %% [markdown]
# # Day 119 - Deploy with eval gates, monitoring and rollback (kind, CPU stand-in)
#
# The same sequence the capstone-deploy.yml workflow runs against AKS, on a local kind cluster:
# 1. verify the release signature (refuse to deploy an unsigned or modified release);
# 2. publish two model images: v1.0.0 (Day 118's release) and v1.1.0, a release where the
#    *base* model's GGUF was packaged by mistake - it loads, it is healthy, it is wrong;
# 3. deploy v1.0.0 pinned by digest, plus Prometheus with our recording and alert rules;
# 4. post-deploy gate against the live Service -> PASS; read the recording rules;
# 5. roll out v1.1.0: probes pass, the rollout "succeeds", the gate FAILS -> `rollout undo`
#    -> the gate passes again.
# Needs Day 118 output, Docker, kind, kubectl. ~5 minutes. KEEP=1 keeps the cluster.
# Run: uv run python labs/week_24/day_119_deploy.py

# %%
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

from labs.week_21.llamacpp import free_port
from labs.week_23 import k8s
from labs.week_24 import release

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = HERE / "output" / "capstone"
REL = OUT / "release"
DEPLOY = HERE / "deploy"
BAD_GGUF = HERE.parent / "week_21" / "output" / "smollm2-135m-instruct-Q4_K_M.gguf"
SERVER_IMAGE = "ghcr.io/ggml-org/llama.cpp:server-b13499"
PROM_IMAGE = "prom/prometheus:v3.17.0"
SIGNING = ["--from", "model-signing==1.1.1", "--with", "certifi", "--with", "pyopenssl"]
UVX = str(Path.home() / ".local" / "bin" / "uvx")
for needed in (REL / "model.gguf", OUT / "release.sig", BAD_GGUF):
    if not needed.exists():
        sys.exit(f"{needed} not found: run day_118_package.py (and week_21 day_104) first")
report: dict = {"gates": []}
t_start = time.perf_counter()

# %% [markdown]
# ## 1. Verify before you deploy

# %%
r = subprocess.run(
    [UVX, "--quiet", "--python", "3.12", *SIGNING, "model_signing", "verify", "key", str(REL),
     "--public_key", str(OUT / "keys" / "release-key.pub"), "--signature", str(OUT / "release.sig")],
    capture_output=True, text=True, check=False,
)  # fmt: skip
print("model_signing verify:", (r.stdout + r.stderr).strip().splitlines()[-1])
assert r.returncode == 0, "release signature does not verify: refusing to deploy"

# %% [markdown]
# ## 2. Publish two releases and create the cluster

# %%
ORAS = k8s.tool("oras")
k8s.ensure_registry()
images = {}
for version, gguf in (("v1.0.0", REL / "model.gguf"), ("v1.1.0", BAD_GGUF)):
    pushed = release.push_model_image(ORAS, f"{k8s.REG}/capstone/triage-model", version,
                                      gguf, OUT / f"image-{version}")  # fmt: skip
    images[version] = f"{k8s.REG}/capstone/triage-model@{pushed['digest']}"
    print(f"{version}: {images[version]}  ({gguf.name})")
report["images"] = images
signed_digest = json.loads((OUT / "package_report.json").read_text())["image"]["digest"]
assert images["v1.0.0"].endswith(signed_digest), "rebuilt image differs from Day 118's release"
print("v1.0.0 rebuilt from the release directory has Day 118's digest:", signed_digest[:19])
k8s.ensure_cluster()
for image in (SERVER_IMAGE, PROM_IMAGE):
    k8s.prepull(image)
print(f"cluster and images ready: {time.perf_counter() - t_start:.0f} s")


@contextmanager
def port_forward(target: str, remote: int):
    """kubectl port-forward to a Service; restart it after every rollout (it pins one pod)."""
    port = free_port()
    pf = subprocess.Popen(
        ["kubectl", "--context", k8s.CONTEXT, "port-forward", target, f"{port}:{remote}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                httpx.get(base, timeout=1)
                break
            except httpx.HTTPError:
                time.sleep(0.5)
        yield base
    finally:
        pf.terminate()
        pf.wait()


def gate(label: str) -> bool:
    """Run the post-deploy gate CLI exactly as CI does; True if it passed."""
    out = OUT / f"gate-{label}.json"
    with port_forward("svc/triage-server", 8080) as base:
        t0 = time.perf_counter()
        r = subprocess.run(
            [sys.executable, "-m", "labs.week_24.post_deploy_gate", "--base-url", base,
             "--json", str(out), "--title", f"Post-deploy gate ({label})"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )  # fmt: skip
    print(r.stdout.strip() or r.stderr[-2000:])
    res = json.loads(out.read_text())
    report["gates"].append({"label": label, "exit": r.returncode, "s": round(time.perf_counter() - t0, 1),
                            **{k: res["serving"][k] for k in ("accuracy", "format_compliance",
                                                              "p50_latency_ms", "p95_latency_ms",
                                                              "error_rate")}})  # fmt: skip
    return r.returncode == 0


def rollout(cause: str) -> float:
    k8s.kubectl("annotate", "deploy/triage-server", f"kubernetes.io/change-cause={cause}",
                "--overwrite")  # fmt: skip
    t0 = time.perf_counter()
    k8s.kubectl("rollout", "status", "deploy/triage-server", "--timeout=300s")
    return round(time.perf_counter() - t0, 1)


# %% [markdown]
# ## 3. Deploy v1.0.0 and Prometheus

# %%
cm = k8s.kubectl("create", "configmap", "prometheus-rules", "--from-file",
                 f"rules.yml={HERE / 'monitoring' / 'rules.yml'}", "--dry-run=client", "-o", "yaml")  # fmt: skip
k8s.kubectl("apply", "-f", "-", input=cm.stdout)
k8s.kubectl("apply", "-f", str(DEPLOY / "prometheus.yaml"))
manifest = (DEPLOY / "triage-server.yaml").read_text().replace("MODEL_IMAGE", images["v1.0.0"])
k8s.kubectl("apply", "-f", "-", input=manifest)
report["deploy_v1_s"] = rollout("v1.0.0 (Day 118 release)")
k8s.kubectl("rollout", "status", "deploy/prometheus", "--timeout=300s")
print(f"v1.0.0 ready in {report['deploy_v1_s']} s")

# %% [markdown]
# ## 4. Post-deploy gate, then what Prometheus sees

# %%
assert gate("v1.0.0"), "the release we just signed and tested failed in the cluster"


def prom_query(base: str, q: str) -> list:
    return httpx.get(f"{base}/api/v1/query", params={"query": q}, timeout=10).json()["data"][
        "result"
    ]


with port_forward("svc/prometheus", 9090) as prom:
    queries = ["up{job='triage-server'}", "triage:generated_tokens:rate5m",
               "triage:time_per_output_token_seconds:mean5m",
               "triage:prompt_seconds_per_token:mean5m", "triage:requests_deferred:max"]  # fmt: skip
    for _ in range(30):  # rate() needs two scrapes after the traffic
        results = {q: prom_query(prom, q) for q in queries}
        if all(results.values()):
            break
        time.sleep(5)
    report["prometheus"] = {q: [r["value"][1] for r in res] for q, res in results.items()}
    rule_groups = httpx.get(f"{prom}/api/v1/rules", timeout=10).json()["data"]["groups"]
    report["rule_health"] = {r["name"]: r["health"] for g in rule_groups for r in g["rules"]}
    alerts = httpx.get(f"{prom}/api/v1/alerts", timeout=10).json()["data"]["alerts"]
    report["alerts_firing"] = [a["labels"]["alertname"] for a in alerts if a["state"] == "firing"]
for q, v in report["prometheus"].items():
    print(f"{q:48s} {v}")
print("rule health:", set(report["rule_health"].values()), " firing:", report["alerts_firing"])

# %% [markdown]
# ## 5. Ship the wrong model, watch the gate catch it, roll back

# %%
patch = [{"op": "replace", "path": "/spec/template/spec/volumes/0/image/reference",
          "value": images["v1.1.0"]}]  # fmt: skip
t_bad = time.perf_counter()
k8s.kubectl("patch", "deploy/triage-server", "--type=json", "-p", json.dumps(patch))
report["deploy_v2_s"] = rollout("v1.1.0 (wrong GGUF packaged)")
print(f"v1.1.0 rollout 'succeeded' in {report['deploy_v2_s']} s: every probe is green")
bad_passed = gate("v1.1.0")
assert not bad_passed, "the gate should have caught the base model"
t0 = time.perf_counter()
k8s.kubectl("rollout", "undo", "deploy/triage-server")
k8s.kubectl("rollout", "status", "deploy/triage-server", "--timeout=300s")
report["undo_s"] = round(time.perf_counter() - t0, 1)
assert gate("after rollback"), "rollback did not restore a passing model"
report["bad_deploy_to_recovered_s"] = round(time.perf_counter() - t_bad, 1)
current = k8s.kubectl("get", "deploy/triage-server", "-o",
                      "jsonpath={.spec.template.spec.volumes[0].image.reference}").stdout  # fmt: skip
report["serving_after_undo"] = current
history = k8s.kubectl("rollout", "history", "deploy/triage-server").stdout
report["rollout_history"] = history.strip().splitlines()
print(history)
print(
    f"serving: {current}\nundo {report['undo_s']} s; bad deploy -> recovered "
    f"{report['bad_deploy_to_recovered_s']} s"
)
assert current == images["v1.0.0"]

# %%
report["total_s"] = round(time.perf_counter() - t_start, 1)
(OUT / "deploy_report.json").write_text(json.dumps(report, indent=2))
if not os.environ.get("KEEP"):
    k8s.delete_cluster()
    k8s.stop_registry()
print(f"total {report['total_s']:.0f} s; wrote {OUT / 'deploy_report.json'}")
