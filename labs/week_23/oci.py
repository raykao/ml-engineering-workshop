"""Package model files as OCI artifacts with ORAS (Day 112; reused by Day 113 and Week 24).

Two shapes:
- push_raw_artifact: the file itself is the layer, with your own media types. The cleanest
  artifact, fine for `oras pull`, KitOps and init-container downloads. A Kubernetes image
  volume does not unpack it (containerd 2.3 mounts an empty directory; see Day 112).
- push_model_image: the "modelcar" layout (files under /models/ in a tar layer) plus a real
  image config whose rootfs.diff_ids lists that layer. Any container runtime can unpack it, so
  it works as an image volume, KServe oci+native:// or oci+fetch://. (KServe's oci:// modelcar
  sidecar runs `sh -c "ln -sf ... && sleep infinity"`, so for oci:// add a busybox base layer.)
  Built without Docker, and reproducibly: the same files always give the same digest.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

LAYER_TAR = "application/vnd.oci.image.layer.v1.tar"
IMAGE_CONFIG = "application/vnd.oci.image.config.v1+json"
EPOCH = "1970-01-01T00:00:00Z"


def deterministic_layer_tar(files: dict[str, Path], out: Path) -> str:
    """Write a tar with fixed owners, modes and mtimes; return its sha256 (the layer diff_id).

    files maps the path inside the image (e.g. "models/model.gguf") to a local file.
    """
    dirs = sorted({p for name in files for p in _parents(name)})
    with tarfile.open(out, "w", format=tarfile.PAX_FORMAT) as tar:
        for d in dirs:
            info = tarfile.TarInfo(d + "/")
            info.type, info.mode = tarfile.DIRTYPE, 0o755
            tar.addfile(_normalise(info))
        for name in sorted(files):
            info = tar.gettarinfo(str(files[name]), arcname=name)
            info.mode = 0o644
            with open(files[name], "rb") as f:
                tar.addfile(_normalise(info), f)
    return "sha256:" + _sha256(out)


def _parents(name: str) -> list[str]:
    parts = name.split("/")[:-1]
    return ["/".join(parts[: i + 1]) for i in range(len(parts))]


def _normalise(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
    info.pax_headers = {}
    return info


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def image_config(diff_ids: list[str], labels: dict[str, str] | None = None) -> bytes:
    """Minimal OCI image config: what a runtime needs to unpack the layers."""
    cfg = {
        "architecture": "amd64",
        "os": "linux",
        "config": {"Labels": labels or {}},
        "rootfs": {"type": "layers", "diff_ids": diff_ids},
    }
    return json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()


def oras(oras_bin: str, *args: str, cwd: Path | None = None) -> str:
    proc = subprocess.run([oras_bin, *args], cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"oras {' '.join(args)} failed:\n{proc.stderr}")
    return proc.stdout


def _annotation_args(annotations: dict[str, str] | None) -> list[str]:
    return [a for k, v in (annotations or {}).items() for a in ("--annotation", f"{k}={v}")]


def push_raw_artifact(
    oras_bin: str,
    ref: str,
    path: Path,
    artifact_type: str,
    media_type: str,
    annotations: dict[str, str] | None = None,
    plain_http: bool = True,
) -> dict:
    out = oras(
        oras_bin, "push", ref, f"{path.name}:{media_type}",
        "--artifact-type", artifact_type, "--format", "json",
        *(["--plain-http"] if plain_http else []), *_annotation_args(annotations),
        cwd=path.parent,
    )  # fmt: skip
    return json.loads(out)


def push_model_image(
    oras_bin: str,
    ref: str,
    files: dict[str, Path],
    workdir: Path,
    labels: dict[str, str] | None = None,
    annotations: dict[str, str] | None = None,
    plain_http: bool = True,
) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    layer = workdir / "layer.tar"
    diff_id = deterministic_layer_tar(files, layer)
    (workdir / "config.json").write_bytes(image_config([diff_id], labels))
    # oras stamps the push time into the manifest; pin it (like SOURCE_DATE_EPOCH) so the
    # same files always give the same manifest digest.
    annotations = {"org.opencontainers.image.created": EPOCH} | (annotations or {})
    out = oras(
        oras_bin, "push", ref, f"layer.tar:{LAYER_TAR}",
        "--config", f"config.json:{IMAGE_CONFIG}", "--format", "json",
        *(["--plain-http"] if plain_http else []), *_annotation_args(annotations),
        cwd=workdir,
    )  # fmt: skip
    result = json.loads(out)
    result["diff_id"] = diff_id
    return result


def fetch_manifest(oras_bin: str, ref: str, plain_http: bool = True) -> dict:
    return json.loads(
        oras(oras_bin, "manifest", "fetch", ref, *(["--plain-http"] if plain_http else []))
    )
