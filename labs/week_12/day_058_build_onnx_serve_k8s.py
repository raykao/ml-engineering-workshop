# %% [markdown]
# # Day 58 — Build: ONNX export, serving container, Kubernetes manifests
#
# 1. train + export + package a candidate bundle; gate it
# 2. build the serving image from that bundle; run it; smoke-test it; inspect the hardening
# 3. render the Kubernetes manifests with kustomize
# 4. deploy on a throwaway kind cluster `ml-m03` (restricted Pod Security enforced), smoke-test through
#    a port-forward, break a rollout on purpose and roll it back, then delete the cluster
#
# Needs docker for step 2 and docker + kind + kubectl for step 4; each skips itself if missing.
# SKIP_KIND=1 skips step 4. Uses its own kubeconfig so your real ~/.kube/config is untouched.

# %%
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from labs.week_10.image import assemble_context
from labs.week_12.eval_gate import evaluate_candidate
from labs.week_12.pipeline import train_and_package
from labs.week_12.smoke import run_smoke

HERE = Path(__file__).parent
OUT = HERE / "output" / "day58"
K8S = HERE / "k8s"
IMAGE = "mlw-m03-capstone:1.0.0"
PLACEHOLDER = "ghcr.io/example/failure-predictor:latest"
CONTAINER = "mlw-m03-capstone"
CLUSTER = "ml-m03"
KUBECONFIG = OUT / "kubeconfig"
ENV = {**os.environ, "KUBECONFIG": str(KUBECONFIG)}


def sh(*cmd: str, check: bool = True, env: dict | None = None, quiet: bool = False) -> str:
    done = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env or os.environ)
    if check and done.returncode != 0:
        sys.exit(f"FAILED: {' '.join(cmd)}\n{done.stdout[-800:]}\n{done.stderr[-1200:]}")
    out = (done.stdout + done.stderr).strip()
    if not quiet:
        print(f"$ {' '.join(cmd)}\n{out}")
    return out


def kubectl(*args: str, **kw) -> str:
    return sh("kubectl", *args, env=ENV, **kw)


def have(*tools: str) -> bool:
    return all(shutil.which(t) for t in tools)


shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)

# %% [markdown]
# ## 1. Candidate bundle and gate

# %%
cand = train_and_package(OUT / "run")
report = evaluate_candidate(
    cand.bundle,
    splits=cand.splits,
    reference_scores=cand.pipeline.predict_proba(cand.splits.X_test)[:, 1],
)
print(report.to_markdown())
assert report.passed
print("bundle files:", sorted(p.name for p in cand.bundle.iterdir()))

# %% [markdown]
# ## 2. The serving image

# %%
if not have("docker"):
    print("docker not found: skipping the image steps")
else:
    ctx = assemble_context(OUT / "ctx", cand.bundle)
    sh("docker", "build", "-q", "-t", IMAGE, str(ctx), quiet=True)
    print(sh("docker", "image", "inspect", IMAGE, "--format", "size {{.Size}} bytes", quiet=True))
    sh("docker", "rm", "-f", CONTAINER, check=False, quiet=True)
    sh("docker", "run", "-d", "--rm", "--name", CONTAINER, "-p", "127.0.0.1:18301:8080",
       "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", IMAGE, quiet=True)  # fmt: skip
    try:
        for step in run_smoke("http://127.0.0.1:18301", wait_seconds=60):
            print(f"{'PASS' if step.ok else 'FAIL'}  {step.name}: {step.detail}")
        print("whoami:", sh("docker", "exec", CONTAINER, "id", quiet=True))
    finally:
        sh("docker", "rm", "-f", CONTAINER, check=False, quiet=True)

# %% [markdown]
# ## 3. Render the manifests

# %%
rendered = kubectl("kustomize", str(K8S), quiet=True)
kinds = [line.split(": ")[1] for line in rendered.splitlines() if line.startswith("kind: ")]
print("rendered kinds:", kinds)

# %% [markdown]
# ## 4. Deploy on kind, break a rollout, roll it back

# %%
if os.environ.get("SKIP_KIND") == "1" or not have("docker", "kind", "kubectl"):
    print("skipping the kind deployment")
else:
    try:
        sh("kind", "create", "cluster", "--name", CLUSTER, "--image", "kindest/node:v1.35.0",
           "--kubeconfig", str(KUBECONFIG), "--wait", "120s", env=ENV, quiet=True)  # fmt: skip
        sh("kind", "load", "docker-image", IMAGE, "--name", CLUSTER, quiet=True)

        def apply_with_image(image: str, *flags: str) -> None:
            manifest = kubectl("kustomize", str(K8S), quiet=True).replace(PLACEHOLDER, image)
            done = subprocess.run(
                ["kubectl", "apply", *flags, "-f", "-"], check=False, input=manifest, capture_output=True,
                text=True,
                env=ENV,
            )  # fmt: skip
            print(done.stdout.strip() or done.stderr.strip())

        # The namespace must exist before a server-side dry-run of namespaced objects can succeed.
        kubectl("create", "namespace", "capstone", quiet=True)
        apply_with_image(IMAGE, "--dry-run=server")
        apply_with_image(IMAGE)
        kubectl("-n", "capstone", "rollout", "status", "deployment/failure-predictor",
                "--timeout=180s")  # fmt: skip
        kubectl("-n", "capstone", "get", "deployment,pods,service,hpa,pdb,networkpolicy")

        pf = subprocess.Popen(
            ["kubectl", "-n", "capstone", "port-forward", "svc/failure-predictor", "18302:80",
             "--address", "127.0.0.1"],
            env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )  # fmt: skip
        try:
            time.sleep(4)
            for step in run_smoke("http://127.0.0.1:18302", wait_seconds=30):
                print(f"{'PASS' if step.ok else 'FAIL'}  {step.name}: {step.detail}")
        finally:
            pf.terminate()

        print("\n--- a bad release: the image does not exist ---")
        apply_with_image("mlw-m03-capstone:does-not-exist")
        time.sleep(15)
        kubectl("-n", "capstone", "get", "pods")
        kubectl("-n", "capstone", "rollout", "undo", "deployment/failure-predictor")
        kubectl("-n", "capstone", "rollout", "status", "deployment/failure-predictor",
                "--timeout=120s")  # fmt: skip
        kubectl("-n", "capstone", "get", "pods")
        kubectl("-n", "capstone", "rollout", "history", "deployment/failure-predictor")
    finally:
        sh("kind", "delete", "cluster", "--name", CLUSTER)
        print("clusters left:", sh("kind", "get", "clusters", quiet=True) or "(none)")
        sh("docker", "image", "rm", IMAGE, check=False, quiet=True)
