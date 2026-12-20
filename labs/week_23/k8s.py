"""Local registry + kind cluster helpers shared by the Week 23 labs.

- A `registry:3` container (mlw-m06-registry) published on 127.0.0.1:18650.
- A kind cluster (ml-m06) whose containerd resolves `localhost:18650/...` to that registry over
  the `kind` Docker network, following kind's local-registry recipe (containerd hosts.toml).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

CLUSTER = os.environ.get("KIND_CLUSTER", "ml-m06")
CONTEXT = f"kind-{CLUSTER}"
REGISTRY = "mlw-m06-registry"
REG_PORT = int(os.environ.get("REG_PORT", "18650"))
REG = f"localhost:{REG_PORT}"
NODE_IMAGE = os.environ.get(
    "KIND_NODE_IMAGE",
    "kindest/node:v1.37.0@sha256:a1ed56cfb0e7b93589bdf97c8cd566405a265939e3620fc4f5de89adff580ae5",
)
TOOLS = Path(os.environ.get("MLW_TOOLS", Path.home() / ".cache" / "mlw-m06" / "bin"))
ORAS_VERSION = "1.5.0"
KIT_VERSION = "1.17.0"


def run(cmd: list[str], check: bool = True, **kw) -> subprocess.CompletedProcess:
    kw.setdefault("capture_output", True)
    kw.setdefault("text", True)
    proc = subprocess.run(cmd, check=False, **kw)
    if check and proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({proc.returncode}):\n{proc.stderr}")
    return proc


def tool(name: str) -> str:
    """oras / kit: from MLW_TOOLS, else PATH; download the pinned release if missing."""
    local = TOOLS / name
    if local.exists():
        return str(local)
    found = shutil.which(name)
    if found:
        return found
    TOOLS.mkdir(parents=True, exist_ok=True)
    if name == "oras":
        asset = f"oras_{ORAS_VERSION}_linux_amd64.tar.gz"
        repo, tag, sums = (
            "oras-project/oras",
            f"v{ORAS_VERSION}",
            f"oras_{ORAS_VERSION}_checksums.txt",
        )
    elif name == "kit":
        asset = "kitops-linux-x86_64.tar.gz"
        repo, tag, sums = (
            "kitops-ml/kitops",
            f"v{KIT_VERSION}",
            f"kitops_v{KIT_VERSION}_checksums.txt",
        )
    else:
        raise FileNotFoundError(name)
    base = f"https://github.com/{repo}/releases/download/{tag}"
    for f in (asset, sums):
        run(["curl", "-fsSL", "-o", str(TOOLS / f), f"{base}/{f}"])
    run(["sha256sum", "-c", "--ignore-missing", sums], cwd=TOOLS)
    run(["tar", "-xzf", asset, "-C", str(TOOLS), name], cwd=TOOLS)
    return str(local)


def ensure_registry() -> str:
    state = run(["docker", "inspect", "-f", "{{.State.Running}}", REGISTRY], check=False)
    if state.stdout.strip() != "true":
        run(["docker", "rm", "-f", REGISTRY], check=False)
        run([
            "docker", "run", "-d", "--name", REGISTRY,
            "-p", f"127.0.0.1:{REG_PORT}:5000", "registry:3",
        ])  # fmt: skip
        for _ in range(30):
            if run(["curl", "-fsS", f"http://{REG}/v2/"], check=False).returncode == 0:
                break
            time.sleep(1)
    return REG


def stop_registry() -> None:
    run(["docker", "rm", "-f", REGISTRY], check=False)


def cluster_exists() -> bool:
    return CLUSTER in run(["kind", "get", "clusters"], check=False).stdout.split()


def ensure_cluster() -> None:
    if not cluster_exists():
        run(
            [
                "kind",
                "create",
                "cluster",
                "--name",
                CLUSTER,
                "--image",
                NODE_IMAGE,
                "--wait",
                "120s",
            ]
        )
    # kind v0.27+ node images already set containerd's config_path to /etc/containerd/certs.d, so
    # a hosts.toml is enough to alias localhost:<port> to the registry container.
    hosts = f'[host."http://{REGISTRY}:5000"]\n'
    for node in run(["kind", "get", "nodes", "--name", CLUSTER]).stdout.split():
        d = f"/etc/containerd/certs.d/localhost:{REG_PORT}"
        run(["docker", "exec", node, "mkdir", "-p", d])
        run(["docker", "exec", "-i", node, "cp", "/dev/stdin", f"{d}/hosts.toml"], input=hosts)
    nets = run(
        ["docker", "inspect", "-f", "{{json .NetworkSettings.Networks}}", REGISTRY], check=False
    )
    if nets.returncode == 0 and "kind" not in json.loads(nets.stdout):
        run(["docker", "network", "connect", "kind", REGISTRY])


def delete_cluster() -> None:
    run(["kind", "delete", "cluster", "--name", CLUSTER], check=False)


def kubectl(
    *args: str, input: str | None = None, check: bool = True
) -> subprocess.CompletedProcess:
    return run(["kubectl", "--context", CONTEXT, *args], check=check, input=input)


def prepull(image: str) -> None:
    """Pull an image into every node's containerd (what an image-warming DaemonSet does)."""
    for node in run(["kind", "get", "nodes", "--name", CLUSTER]).stdout.split():
        run(["docker", "exec", node, "crictl", "pull", image])
