# %% [markdown]
# # Day 49 — Kubernetes for inference: KServe, autoscaling (HPA, KEDA, scale-to-zero), GPU, canaries
#
# Runs everything for real on a throwaway kind cluster named `ml-m03`:
#
# 1. create the cluster; install cert-manager and KServe v0.21.0 in **Standard** mode with Helm
# 2. side-load the Day 47 service image and apply an `InferenceService` with a custom container
# 3. see what KServe generated (Deployment, Service, HPA), call the model through the Service
# 4. install metrics-server and drive load from inside the cluster; watch the HPA scale out
# 5. install KEDA; apply the KEDA flavour of the manifest and read the `ScaledObject` it generates
# 6. server-side dry-run the manifests that need machinery we do not install (Knative, GPUs)
# 7. delete the cluster (unless KEEP_CLUSTER=1)
#
# Uses its own kubeconfig (`output/kubeconfig-ml-m03`) so your real `~/.kube/config` is untouched.
# Needs docker, kind, kubectl and helm on PATH, and network access for the image and chart pulls.

# %%
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from labs.week_10.artifacts import ensure_bundle
from labs.week_10.image import assemble_context
from labs.week_10.payloads import payload_pool

HERE = Path(__file__).parent
K8S = HERE / "k8s"
CLUSTER = "ml-m03"
NS = "ml-serving"
IMAGE = "mlw-m03-failure-predictor:0.3.0"
KUBECONFIG = HERE / "output" / "kubeconfig-ml-m03"
ENV = {**os.environ, "KUBECONFIG": str(KUBECONFIG)}

CERT_MANAGER = "v1.22.0"
KSERVE = "v0.21.0"
KEDA = "2.21.2"
METRICS_SERVER = "v0.9.2"


def sh(*cmd: str, check: bool = True, quiet: bool = False) -> str:
    done = subprocess.run(cmd, capture_output=True, text=True, check=False, env=ENV)
    if check and done.returncode != 0:
        sys.exit(f"FAILED: {' '.join(cmd)}\n{done.stdout[-800:]}\n{done.stderr[-1200:]}")
    if not quiet:
        print(f"$ {' '.join(cmd)}")
        print((done.stdout + done.stderr).strip())
    return done.stdout.strip()


def kubectl(*args: str, **kw) -> str:
    return sh("kubectl", *args, **kw)


for tool in ("docker", "kind", "kubectl", "helm"):
    if shutil.which(tool) is None:
        sys.exit(f"{tool} is required for this lab.")

# %% [markdown]
# ## 1. Cluster, cert-manager, KServe (Standard mode)

# %%
KUBECONFIG.parent.mkdir(exist_ok=True)
if CLUSTER not in sh("kind", "get", "clusters", quiet=True).split():
    sh("kind", "create", "cluster", "--name", CLUSTER, "--image", "kindest/node:v1.35.0",
       "--kubeconfig", str(KUBECONFIG), "--wait", "120s")  # fmt: skip
else:
    sh("kind", "export", "kubeconfig", "--name", CLUSTER, "--kubeconfig", str(KUBECONFIG))
print(kubectl("get", "nodes", quiet=True))

sh("helm", "upgrade", "--install", "cert-manager", "oci://quay.io/jetstack/charts/cert-manager",
   "--version", CERT_MANAGER, "-n", "cert-manager", "--create-namespace",
   "--set", "crds.enabled=true", "--wait", "--timeout", "8m", quiet=True)  # fmt: skip
sh("helm", "upgrade", "--install", "kserve-crd", "oci://ghcr.io/kserve/charts/kserve-crd",
   "--version", KSERVE, "-n", "kserve", "--create-namespace", "--wait", "--timeout", "8m",
   quiet=True)  # fmt: skip
sh("helm", "upgrade", "--install", "kserve-resources",
   "oci://ghcr.io/kserve/charts/kserve-resources", "--version", KSERVE, "-n", "kserve",
   "--set", "kserve.controller.deploymentMode=Standard", "--wait", "--timeout", "10m",
   quiet=True)  # fmt: skip
print(sh("helm", "list", "-A", quiet=True))
print(kubectl("get", "pods", "-n", "kserve", quiet=True))
print("default deploy config:", kubectl(
    "-n", "kserve", "get", "cm", "inferenceservice-config", "-o", "jsonpath={.data.deploy}",
    quiet=True))  # fmt: skip

# %% [markdown]
# ## 2. Build the image, side-load it, apply the InferenceService

# %%
ctx = assemble_context(HERE / "output" / "image_ctx", ensure_bundle())
sh("docker", "build", "-q", "-t", IMAGE, str(ctx), quiet=True)
sh("kind", "load", "docker-image", IMAGE, "--name", CLUSTER, quiet=True)
kubectl("create", "namespace", NS, check=False, quiet=True)
kubectl("apply", "-f", str(K8S / "inferenceservice.yaml"))
kubectl("-n", NS, "wait", "--for=condition=Ready", "inferenceservice/failure-predictor",
        "--timeout=240s")  # fmt: skip
print(kubectl("-n", NS, "get", "inferenceservice,deployment,service,hpa,pods", quiet=True))

# %% [markdown]
# ## 3. Call the model through the Service

# %%
pf = subprocess.Popen(
    ["kubectl", "-n", NS, "port-forward", "svc/failure-predictor-predictor", "18330:80",
     "--address", "127.0.0.1"],
    env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)  # fmt: skip
time.sleep(4)
try:
    import urllib.request

    def call(path: str, body: dict | None = None) -> str:
        req = urllib.request.Request(
            f"http://127.0.0.1:18330{path}",
            data=None if body is None else json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.read().decode()

    print("GET /v1/model ->", call("/v1/model"))
    out = json.loads(call("/v1/predict", {"instances": payload_pool(10)[:2]}))
    print("POST /v1/predict ->", json.dumps(out)[:300])
finally:
    pf.terminate()

# %% [markdown]
# ## 4. HPA in action: metrics-server, then load generated inside the cluster

# %%
kubectl("apply", "-f",
        f"https://github.com/kubernetes-sigs/metrics-server/releases/download/{METRICS_SERVER}/components.yaml",
        quiet=True)  # fmt: skip
# kind's kubelet serves a self-signed certificate; fine for a laptop, never for a real cluster.
kubectl("-n", "kube-system", "patch", "deployment", "metrics-server", "--type=json", "-p",
        '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]',
        quiet=True)  # fmt: skip
kubectl("-n", "kube-system", "rollout", "status", "deployment/metrics-server", "--timeout=180s",
        quiet=True)  # fmt: skip

LOADGEN = """
import http.client, json, os, threading, time
body = os.environ["PAYLOAD"]
stop = time.time() + float(os.environ["SECONDS"])
count = [0]
def worker():
    conn = http.client.HTTPConnection("failure-predictor-predictor.ml-serving.svc", 80)
    while time.time() < stop:
        conn.request("POST", "/v1/predict", body, {"content-type": "application/json"})
        conn.getresponse().read()
        count[0] += 1
ts = [threading.Thread(target=worker) for _ in range(int(os.environ["THREADS"]))]
[t.start() for t in ts]; [t.join() for t in ts]
print("requests sent:", count[0])
"""
payload = json.dumps({"instances": payload_pool(100)[:64]})
kubectl("-n", NS, "delete", "pod", "loadgen", "--ignore-not-found", quiet=True)
kubectl("-n", NS, "run", "loadgen", f"--image={IMAGE}", "--image-pull-policy=IfNotPresent",
        "--restart=Never", "--env", f"PAYLOAD={payload}", "--env", "SECONDS=150",
        "--env", "THREADS=6", "--command", "--", "python", "-c", LOADGEN, quiet=True)  # fmt: skip

print("t(s)  replicas  hpa-target")
start = time.time()
peak = 1
while time.time() - start < 170:
    hpa = json.loads(kubectl("-n", NS, "get", "hpa", "failure-predictor-predictor", "-o", "json",
                             quiet=True))  # fmt: skip
    cur = hpa["status"].get("currentReplicas", 0)
    metrics = hpa["status"].get("currentMetrics") or [{}]
    util = metrics[0].get("resource", {}).get("current", {}).get("averageUtilization", "?")
    peak = max(peak, cur)
    print(f"{time.time() - start:4.0f}  {cur:8}  cpu {util}% of request (target 60%)", flush=True)
    time.sleep(15)
print("peak replicas:", peak)
print(kubectl("-n", NS, "logs", "loadgen", quiet=True))
print(kubectl("-n", NS, "describe", "hpa", "failure-predictor-predictor", quiet=True)
      .split("Events:")[-1])  # fmt: skip
kubectl("-n", NS, "delete", "pod", "loadgen", "--ignore-not-found", quiet=True)

# %% [markdown]
# ## 5. KEDA: the same InferenceService with a Prometheus trigger

# %%
sh("helm", "repo", "add", "kedacore", "https://kedacore.github.io/charts", "--force-update",
   quiet=True)  # fmt: skip
sh("helm", "upgrade", "--install", "keda", "kedacore/keda", "--version", KEDA, "-n", "keda",
   "--create-namespace", "--wait", "--timeout", "6m", quiet=True)  # fmt: skip
kubectl("apply", "-f", str(K8S / "inferenceservice-keda.yaml"))
time.sleep(25)
print(kubectl("-n", NS, "get", "scaledobject,hpa", quiet=True))
kubectl("-n", NS, "delete", "-f", str(K8S / "inferenceservice-keda.yaml"), quiet=True)

# %% [markdown]
# ## 6. Dry-run what this cluster cannot run

# %%
for name in ("inferenceservice-knative-canary", "inferenceservice-gpu"):
    kubectl("apply", "--dry-run=server", "-f", str(K8S / f"{name}.yaml"))

# %% [markdown]
# ## 7. Tear down

# %%
if os.environ.get("KEEP_CLUSTER") != "1":
    sh("kind", "delete", "cluster", "--name", CLUSTER)
    KUBECONFIG.unlink(missing_ok=True)
    print("clusters left:", sh("kind", "get", "clusters", quiet=True) or "(none)")
