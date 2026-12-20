# %% [markdown]
# # Day 113 - LLM serving on Kubernetes: a CPU stand-in with queue-depth autoscaling
#
# On a kind cluster (Kubernetes 1.37):
# 1. serve the Week 21 Q4_K_M GGUF with llama-server, the model mounted from an OCI image volume;
# 2. call the OpenAI-compatible API and read the Prometheus metrics;
# 3. install KEDA and autoscale on `llamacpp:requests_deferred` (queue depth) under load;
# 4. server-side dry-run the Gateway API Inference Extension, llm-d and KServe
#    LLMInferenceService manifests against the real CRDs.
# Then delete the cluster. Needs Docker, kind, kubectl, helm; ~6 minutes on a laptop.
# Run: uv run python labs/week_23/day_113_kind_serving.py  (KEEP=1 keeps the cluster)

# %%
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
from openai import OpenAI

from labs.week_23 import k8s, oci

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
MANIFESTS = HERE / "manifests"
CACHE = Path.home() / ".cache" / "mlw-m06" / "manifests"
GGUF = HERE.parent / "week_21" / "output" / "smollm2-135m-instruct-Q4_K_M.gguf"
SERVER_IMAGE = "ghcr.io/ggml-org/llama.cpp:server-b13499"
MODEL_IMAGE = f"{k8s.REG}/models/smollm2-135m-instruct:q4_k_m-image"
PORT = 18660
DOWNLOADS = {
    "keda-2.21.2.yaml": "https://github.com/kedacore/keda/releases/download/v2.21.2/keda-2.21.2.yaml",
    "standard-install.yaml": "https://github.com/kubernetes-sigs/gateway-api/releases/download/v1.7.1/standard-install.yaml",
    "manifests.yaml": "https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/v1.6.2/manifests.yaml",
    "llm-d-router-manifests.yaml": "https://github.com/llm-d/llm-d-router/releases/download/v1.1.0/manifests.yaml",
    "helm-chart-kserve-llmisvc-crd-minimal-v0.21.0.tgz": "https://github.com/kserve/kserve/releases/download/v0.21.0/helm-chart-kserve-llmisvc-crd-minimal-v0.21.0.tgz",
}  # fmt: skip
if not GGUF.exists():
    sys.exit(f"{GGUF} not found: run labs/week_21/day_104_llama_cpp.py first")
report: dict = {}


def fetch(name: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    if not path.exists():
        k8s.run(["curl", "-fsSL", "-o", str(path), DOWNLOADS[name]])
    return path


def apply(*files: Path, server_side: bool = False) -> None:
    args = ["apply", *(["--server-side"] if server_side else [])]
    for f in files:
        args += ["-f", str(f)]
    k8s.kubectl(*args)


# %% [markdown]
# ## 1. Registry, model image, cluster

# %%
t_start = time.perf_counter()
k8s.ensure_registry()
oci.push_model_image(
    k8s.tool("oras"), MODEL_IMAGE, {f"models/{GGUF.name}": GGUF}, OUT / "modelcar",
    labels={"io.mlw.model": "smollm2-135m-instruct", "io.mlw.quantization": "Q4_K_M"},
)  # fmt: skip
k8s.ensure_cluster()
# Pre-pull the server image on the node, as a DaemonSet "image warmer" would on a GPU pool, so the
# timing below is the model's cold start rather than a 300 MB image download. (`kind load` is the
# other option, but it fails for multi-platform images under Docker's containerd image store.)
t0 = time.perf_counter()
k8s.prepull(SERVER_IMAGE)
report["server_image_pull_s"] = round(time.perf_counter() - t0, 1)
print(f"cluster + images ready in {time.perf_counter() - t_start:.0f} s")
report["server_version"] = json.loads(k8s.kubectl("version", "-o", "json").stdout)["serverVersion"][
    "gitVersion"
]
print("Kubernetes", report["server_version"])

# %% [markdown]
# ## 2. Deploy llama-server and time the cold start

# %%
t0 = time.perf_counter()
apply(MANIFESTS / "serving" / "llama-server.yaml")
k8s.kubectl("rollout", "status", "deploy/llama-server", "--timeout=300s")
report["first_ready_s"] = round(time.perf_counter() - t0, 1)
pod = k8s.kubectl(
    "get", "pod", "-l", "app=llama-server", "-o", "jsonpath={.items[0].metadata.name}"
).stdout
events = k8s.kubectl(
    "get",
    "events",
    "--field-selector",
    f"involvedObject.name={pod}",
    "-o",
    "jsonpath={range .items[*]}{.reason}{': '}{.message}{'\\n'}{end}",
).stdout
print(f"pod {pod} Ready after {report['first_ready_s']} s\n{events}")
report["pod_events"] = events.strip().splitlines()
load_log = [
    ln for ln in k8s.kubectl("logs", pod).stdout.splitlines()
    if "model loaded" in ln or "server is listening" in ln or "llama_model_loader: - type" in ln
]  # fmt: skip
print("\n".join(load_log))

# %% [markdown]
# ## 3. Call it (OpenAI client through a port-forward) and read /metrics

# %%
pf = subprocess.Popen(
    ["kubectl", "--context", k8s.CONTEXT, "port-forward", "svc/llama-server", f"{PORT}:8080"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)  # fmt: skip
try:
    base = f"http://127.0.0.1:{PORT}"
    for _ in range(30):
        try:
            if httpx.get(f"{base}/health", timeout=2).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(1)
    client = OpenAI(base_url=f"{base}/v1", api_key="none")
    t0 = time.perf_counter()
    reply = client.chat.completions.create(
        model="smollm2-135m-instruct",
        messages=[{"role": "user", "content": "In one sentence, what is a Kubernetes Pod?"}],
        max_tokens=48,
        temperature=0,
    )
    report["chat"] = {
        "text": reply.choices[0].message.content,
        "usage": reply.usage.model_dump(),
        "latency_s": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(report["chat"], indent=1))
    metrics = httpx.get(f"{base}/metrics", timeout=5).text
finally:
    pf.terminate()
report["metrics"] = [ln for ln in metrics.splitlines() if ln and not ln.startswith("#")]
print("\n".join(report["metrics"]))

# %% [markdown]
# ## 4. KEDA: scale on queue depth

# %%
apply(fetch("keda-2.21.2.yaml"), server_side=True)
k8s.kubectl("-n", "keda", "rollout", "status", "deploy/keda-operator", "--timeout=300s")
k8s.kubectl(
    "-n", "keda", "rollout", "status", "deploy/keda-metrics-apiserver", "--timeout=300s"
)  # fmt: skip
apply(MANIFESTS / "serving" / "keda-scaledobject.yaml")
for _ in range(60):
    if k8s.kubectl("get", "hpa", "keda-hpa-llama-server", check=False).returncode == 0:
        break
    time.sleep(2)
print(k8s.kubectl("get", "scaledobject,hpa").stdout)


def snapshot() -> dict:
    hpa = json.loads(k8s.kubectl("get", "hpa", "keda-hpa-llama-server", "-o", "json").stdout)
    dep = json.loads(k8s.kubectl("get", "deploy", "llama-server", "-o", "json").stdout)
    current = (hpa.get("status", {}).get("currentMetrics") or [{}])[0]
    value = current.get("external", {}).get("current", {}).get("averageValue")
    return {
        "desired": hpa["status"].get("desiredReplicas"),
        "replicas": dep["status"].get("replicas", 0),
        "ready": dep["status"].get("readyReplicas", 0),
        "metric_avg": value,
    }


timeline: list[dict] = []
stop = threading.Event()


def watch() -> None:
    t0 = time.perf_counter()
    while not stop.is_set():
        try:
            timeline.append({"t": round(time.perf_counter() - t0), **snapshot()})
            print(timeline[-1], flush=True)
        except (RuntimeError, KeyError, json.JSONDecodeError) as exc:
            print("watch:", exc)
        stop.wait(5)


watcher = threading.Thread(target=watch, daemon=True)
watcher.start()
k8s.kubectl("delete", "job", "loadgen", "--ignore-not-found")
apply(MANIFESTS / "serving" / "loadgen-job.yaml")
k8s.kubectl("wait", "job/loadgen", "--for=condition=complete", "--timeout=400s")
done_logs = k8s.kubectl("logs", "-l", "job-name=loadgen", "--tail=1").stdout
print(done_logs)
report["loadgen"] = done_logs.strip().splitlines()
time.sleep(int(os.environ.get("SCALE_DOWN_WAIT", "120")))  # cooldown + scale-down policy
stop.set()
watcher.join()
report["timeline"] = timeline
report["max_replicas_seen"] = max(s["replicas"] for s in timeline)
report["hpa_describe"] = k8s.kubectl("describe", "hpa", "keda-hpa-llama-server").stdout
print(report["hpa_describe"].split("Events:")[-1])

# %% [markdown]
# ## 5. Server-side dry runs: GAIE, llm-d, KServe LLMInferenceService
#
# Install only the CRDs (no controllers), then ask the API server to validate our manifests
# against their OpenAPI schemas and CEL rules, without persisting anything.

# %%
crds = CACHE / "llmisvc-crds.yaml"
if not crds.exists():
    crds.write_text(
        k8s.run(
            [
                "helm",
                "template",
                "llmisvc-crd",
                str(fetch("helm-chart-kserve-llmisvc-crd-minimal-v0.21.0.tgz")),
            ]
        ).stdout
    )
for f in (
    fetch("standard-install.yaml"),
    fetch("manifests.yaml"),
    fetch("llm-d-router-manifests.yaml"),
    crds,
):
    apply(f, server_side=True)
k8s.kubectl("wait", "--for=condition=Established", "crd", "--all", "--timeout=120s")
report["dry_run"] = {}
failed = False
for f in sorted((MANIFESTS / "gateway").glob("*.yaml")) + sorted(
    (MANIFESTS / "kserve").glob("*.yaml")
):
    r = k8s.kubectl("apply", "--dry-run=server", "-f", str(f), check=False)
    report["dry_run"][f.name] = (r.stdout + r.stderr).strip()
    print(f"{f.name}: exit {r.returncode}\n{(r.stdout + r.stderr).strip()}")
    failed = failed or r.returncode != 0
# A deliberately broken pool: the CRD schema catches the missing targetPorts.
bad = {
    "apiVersion": "inference.networking.k8s.io/v1",
    "kind": "InferencePool",
    "metadata": {"name": "broken"},
    "spec": {"selector": {"matchLabels": {"app": "x"}}},
}
r = k8s.kubectl("apply", "--dry-run=server", "-f", "-", input=json.dumps(bad), check=False)
report["dry_run"]["broken-pool"] = r.stderr.strip()
print("broken pool:", r.stderr.strip())

# %%
(OUT / "day113_kind.json").write_text(json.dumps(report, indent=2))
if not os.environ.get("KEEP"):
    k8s.delete_cluster()
    k8s.stop_registry()
print(f"total {time.perf_counter() - t_start:.0f} s; wrote {OUT / 'day113_kind.json'}")
assert not failed, "a manifest failed server-side validation (see above)"
