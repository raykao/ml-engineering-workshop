# %% [markdown]
# # Day 111 - GPUs on Kubernetes, without a GPU
#
# What you can learn about GPU scheduling on a laptop kind cluster (Kubernetes 1.37):
# 1. extended-resource accounting: advertise two fake `nvidia.com/gpu` on the node (what the
#    device plugin does) and watch the third pod go Pending;
# 2. server-side validation of the real GPU manifests (vLLM Deployment, time-slicing ConfigMap,
#    MIG pod, NVIDIA DRA claims) against the API server;
# 3. Dynamic Resource Allocation for real, with kubernetes-sigs/dra-example-driver's fake GPUs:
#    CEL selectors, a two-device constraint, and the extended-resource bridge.
# Needs Docker, kind, kubectl, helm. ~3 minutes. Run:
#   uv run python labs/week_23/day_111_gpu_k8s.py      (KEEP=1 keeps the cluster)

# %%
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from labs.week_23 import k8s

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
GPU = HERE / "manifests" / "gpu"
DRA_CHART = "oci://registry.k8s.io/dra-example-driver/charts/dra-example-driver"
report: dict = {}

t0 = time.perf_counter()
k8s.ensure_cluster()
node = k8s.run(["kind", "get", "nodes", "--name", k8s.CLUSTER]).stdout.split()[0]
version = json.loads(k8s.kubectl("version", "-o", "json").stdout)["serverVersion"]["gitVersion"]
report["server_version"] = version
print(f"cluster ready in {time.perf_counter() - t0:.0f} s; Kubernetes {version}; node {node}")
dra_api = k8s.kubectl("api-resources", "--api-group=resource.k8s.io").stdout
print(dra_api)
report["dra_api_resources"] = dra_api.strip().splitlines()


def pod(name: str, resources: dict, claims: list | None = None) -> dict:
    spec: dict = {
        "restartPolicy": "Never",
        "terminationGracePeriodSeconds": 0,
        "containers": [
            {
                "name": "ctr",
                "image": "busybox:1.37",
                "command": ["sh", "-c", "env | grep -i gpu | sort; sleep 3600"],
                "resources": resources,
            }
        ],
    }
    if claims:
        spec["resourceClaims"] = claims
    return {"apiVersion": "v1", "kind": "Pod", "metadata": {"name": name}, "spec": spec}


def phase(name: str, timeout: float = 90) -> str:
    """Wait until the pod runs or the scheduler gives up on it; return Running or Pending."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        p = json.loads(k8s.kubectl("get", "pod", name, "-o", "json").stdout)
        if p["status"].get("phase") == "Running":
            return "Running"
        conds = {c["type"]: c for c in p["status"].get("conditions", [])}
        if conds.get("PodScheduled", {}).get("reason") == "Unschedulable":
            return "Pending"
        time.sleep(1)
    return "Timeout"


def scheduling_message(name: str) -> str:
    p = json.loads(k8s.kubectl("get", "pod", name, "-o", "json").stdout)
    for c in p["status"].get("conditions", []):
        if c["type"] == "PodScheduled":
            return c.get("message", "")
    return ""


# %% [markdown]
# ## 1. Extended resources: what the device plugin does
#
# The NVIDIA device plugin tells the kubelet "this node has N nvidia.com/gpu" over a gRPC
# socket; the kubelet puts N into node.status.capacity. We fake that step by patching the node
# status directly (the documented way to advertise an extended resource by hand).

# %%
for _ in range(
    30
):  # a freshly started kubelet may overwrite the first patch; retry until it sticks
    k8s.kubectl(
        "patch", "node", node, "--subresource=status", "--type=json",
        "-p", '[{"op":"add","path":"/status/capacity/nvidia.com~1gpu","value":"2"}]',
    )  # fmt: skip
    time.sleep(2)
    status = json.loads(k8s.kubectl("get", "node", node, "-o", "json").stdout)["status"]
    if status["allocatable"].get("nvidia.com/gpu") == "2":
        break
print("capacity/allocatable nvidia.com/gpu:",
      status["capacity"].get("nvidia.com/gpu"), status["allocatable"].get("nvidia.com/gpu"))  # fmt: skip
report["extended_resource"] = {}
for i in range(3):
    name = f"gpu-pod-{i}"
    k8s.kubectl("delete", "pod", name, "--ignore-not-found", "--wait=true")
    k8s.kubectl(
        "apply", "-f", "-", input=json.dumps(pod(name, {"limits": {"nvidia.com/gpu": "1"}}))
    )
    state = phase(name)
    msg = scheduling_message(name) if state == "Pending" else ""
    report["extended_resource"][name] = {"phase": state, "message": msg}
    print(f"{name}: {state} {msg}")
for i in range(3):
    k8s.kubectl("delete", "pod", f"gpu-pod-{i}", "--wait=false")
k8s.kubectl(
    "patch", "node", node, "--subresource=status", "--type=json",
    "-p", '[{"op":"remove","path":"/status/capacity/nvidia.com~1gpu"}]',
)  # fmt: skip

# %% [markdown]
# ## 2. Server-side dry runs of the real GPU manifests
#
# The API server validates schema, defaults and CEL (the ResourceClaimTemplate selectors are
# compiled here) without persisting. It cannot tell you a GPU exists: that is the scheduler's job.

# %%
k8s.kubectl("create", "namespace", "gpu-operator", check=False)
report["dry_run"] = {}
failed = False
for f in sorted(GPU.glob("0[1-4]-*.yaml")):
    r = k8s.kubectl("apply", "--dry-run=server", "-f", str(f), check=False)
    out = (r.stdout + r.stderr).strip()
    report["dry_run"][f.name] = out
    failed = failed or r.returncode != 0
    print(f"{f.name}: exit {r.returncode}\n{out}")
bad_cel = {
    "apiVersion": "resource.k8s.io/v1",
    "kind": "ResourceClaimTemplate",
    "metadata": {"name": "typo"},
    "spec": {"spec": {"devices": {"requests": [{"name": "gpu", "exactly": {
        "deviceClassName": "gpu.nvidia.com",
        "selectors": [{"cel": {"expression": "device.capacity['gpu.nvidia.com'].memory > 40"}}],
    }}]}}},
}  # fmt: skip
r = k8s.kubectl("apply", "--dry-run=server", "-f", "-", input=json.dumps(bad_cel), check=False)
report["dry_run"]["bad-cel"] = r.stderr.strip()
print("a CEL type error is caught at admission:\n", r.stderr.strip())

# %% [markdown]
# ## 3. DRA, executed: dra-example-driver's fake GPUs

# %%
k8s.run([
    "helm", "--kube-context", k8s.CONTEXT, "upgrade", "-i", "--create-namespace",
    "-n", "dra-example-driver", "dra-example-driver", DRA_CHART, "--version", "0.5.0",
    "--set", "kubeletPlugin.numDevices=4",
    "--set", "deviceClass.extendedResourceName=example.com/gpu",
    "--set", "gpuPublishPCIeRoot=true",
    "--wait", "--timeout", "3m",
])  # fmt: skip
for _ in range(60):
    slices = json.loads(k8s.kubectl("get", "resourceslices", "-o", "json").stdout)["items"]
    if slices:
        break
    time.sleep(2)
devices = [d for s in slices for d in s["spec"]["devices"]]
print(f"{len(devices)} devices published; first one:")
print(json.dumps(devices[0], indent=1))
report["resourceslice_device"] = devices[0]
print(k8s.kubectl("get", "deviceclass", "gpu.example.com", "-o", "yaml").stdout)

manifest = (GPU / "05-dra-example-driver.yaml").read_text().split("\n---\n")
templates = [d for d in manifest if "kind: ResourceClaimTemplate" in d]
pods = [d for d in manifest if "kind: Pod" in d]
k8s.kubectl("apply", "-f", "-", input="\n---\n".join(templates))
report["dra"] = {}
for doc in pods:  # one at a time, so the outcome does not depend on scheduling order
    name = next(ln.split(":")[1].strip() for ln in doc.splitlines() if ln.startswith("  name:"))
    k8s.kubectl("apply", "-f", "-", input=doc)
    state = phase(name)
    time.sleep(1)
    env = k8s.kubectl("logs", name, check=False).stdout.strip() if state == "Running" else ""
    msg = scheduling_message(name) if state == "Pending" else ""
    report["dra"][name] = {"phase": state, "env": env.splitlines(), "message": msg}
    print(f"== {name}: {state} {msg}\n{env}")
claims = k8s.kubectl(
    "get", "resourceclaims", "-o",
    "custom-columns=CLAIM:.metadata.name,STATE:.status.allocation.devices.results[*].device,"
    "FOR:.status.reservedFor[*].name",
).stdout  # fmt: skip
print(claims)
report["claims"] = claims.strip().splitlines()

# %%
(OUT / "day111_gpu.json").write_text(json.dumps(report, indent=2))
if not os.environ.get("KEEP"):
    k8s.delete_cluster()
print(f"total {time.perf_counter() - t0:.0f} s; wrote {OUT / 'day111_gpu.json'}")
assert not failed, "a GPU manifest failed server-side validation (see above)"
