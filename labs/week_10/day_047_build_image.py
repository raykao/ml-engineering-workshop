# %% [markdown]
# # Day 47 (continued) — Containerise the service
#
# Assemble a minimal build context, build the image, run it the way Kubernetes will (non-root,
# read-only root filesystem, all capabilities dropped, memory-limited), and probe it.
#
# Binds to 127.0.0.1:18311 only. The container name starts with `mlw-m03-`.

# %%
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from labs.week_10.artifacts import ensure_bundle
from labs.week_10.image import assemble_context

HERE = Path(__file__).parent
IMAGE = "mlw-m03-failure-predictor:0.3.0"
NAME = "mlw-m03-svc"
PORT = 18311


def sh(*cmd: str) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


ctx = assemble_context(HERE / "output" / "image_ctx", ensure_bundle())
print("context files:", sum(1 for p in ctx.rglob("*") if p.is_file()))
print((ctx / "requirements.txt").read_text())

# %%
if sh("docker", "info").returncode != 0:
    raise SystemExit("Docker is not available: skipping the image build.")
build = sh("docker", "build", "-q", "-t", IMAGE, str(ctx))
print("build exit code:", build.returncode, build.stdout.strip()[:20] or build.stderr[-400:])
size = sh("docker", "image", "inspect", IMAGE, "--format", "{{.Size}}").stdout.strip()
print(f"image size: {int(size) / 1e6:.0f} MB")

# %%
run = sh(
    "docker", "run", "-d", "--rm", "--name", NAME,
    "-p", f"127.0.0.1:{PORT}:8080",
    "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
    "--memory=256m", "--cpus=1", IMAGE,
)  # fmt: skip
print("run exit code:", run.returncode)
try:
    for _ in range(100):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/readyz", timeout=2) as r:
                print("readyz:", r.status, r.read().decode())
                break
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.3)
    print("whoami:", sh("docker", "exec", NAME, "id").stdout.strip())
    row = {
        "repo": "svc-auth", "language": "rust", "runner_os": "windows", "branch_type": "feature",
        "lines_added": 900, "lines_deleted": 100, "files_changed": 30, "tests_changed": 0,
        "dependency_update": False, "author_tenure_days": 20, "author_recent_failures": 3,
        "hour_of_day": 23, "day_of_week": 4, "repo_flaky_tests": 5, "cache_hit": None,
    }  # fmt: skip
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/predict",
        data=json.dumps({"instances": [row]}).encode(),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        print("predict:", r.status, json.loads(r.read())["predictions"])
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=5) as r:
        lines = [ln for ln in r.read().decode().splitlines() if ln.startswith("predictions_total")]
    print("metrics:", lines)
    stats = sh("docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", NAME).stdout.strip()
    print("memory in use:", stats)
finally:
    sh("docker", "stop", NAME)
    sh("docker", "image", "rm", IMAGE)
    print("cleaned up")
