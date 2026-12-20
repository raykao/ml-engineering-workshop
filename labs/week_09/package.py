"""Release-bundle helpers for Day 45: stamp, checksum, describe and verify a model artifact.

A *bundle* is a directory holding the model file plus everything a consumer needs to trust and
use it: ``SHA256SUMS`` (integrity), ``manifest.json`` (what it is and how to call it) and
``MODEL_CARD.md`` (what it is for and where it fails). The directory is what gets baked into an
OCI artifact image and attested in CI.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import onnx

from labs.week_09.features import MODEL_INPUTS

CHECKSUM_FILE = "SHA256SUMS"
MANIFEST_FILE = "manifest.json"


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def stamp_onnx(src: Path | str, dst: Path | str, metadata: dict[str, str]) -> Path:
    """Copy an ONNX model, replacing its ``metadata_props`` with ``metadata``."""
    model = onnx.load(str(src))
    del model.metadata_props[:]
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, str(value)
    onnx.save(model, str(dst))
    return Path(dst)


def write_checksums(bundle: Path | str) -> Path:
    """Write ``SHA256SUMS`` in the format ``sha256sum -c`` understands (all files but itself)."""
    bundle = Path(bundle)
    lines = [
        f"{sha256_file(p)}  {p.name}"
        for p in sorted(bundle.iterdir())
        if p.is_file() and p.name != CHECKSUM_FILE
    ]
    out = bundle / CHECKSUM_FILE
    out.write_text("\n".join(lines) + "\n")
    return out


def verify_checksums(bundle: Path | str) -> dict[str, str]:
    """Return ``{filename: "ok" | "MISMATCH" | "MISSING"}`` for every line in ``SHA256SUMS``."""
    bundle = Path(bundle)
    result: dict[str, str] = {}
    for line in (bundle / CHECKSUM_FILE).read_text().splitlines():
        expected, _, name = line.partition("  ")
        target = bundle / name
        if not target.is_file():
            result[name] = "MISSING"
        else:
            result[name] = "ok" if sha256_file(target) == expected else "MISMATCH"
    return result


def write_manifest(bundle: Path | str, *, name: str, version: str, metrics: dict, extra: dict):
    """Write ``manifest.json``: identity, environment, input contract and headline metrics."""
    bundle = Path(bundle)
    manifest = {
        "name": name,
        "version": version,
        "format": "onnx",
        "inputs": list(MODEL_INPUTS),
        "outputs": ["label", "probabilities"],
        "metrics": metrics,
        "build": {
            "python": platform.python_version(),
            "platform": sys.platform,
            "onnx": onnx.__version__,
        },
        **extra,
    }
    out = bundle / MANIFEST_FILE
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return out


def render_model_card(template: str, values: dict[str, str]) -> str:
    """Fill ``{{placeholder}}`` markers; unknown placeholders raise so a card is never half-filled."""
    out = template
    for key, value in values.items():
        out = out.replace("{{" + key + "}}", value)
    if "{{" in out:
        start = out.index("{{")
        raise KeyError(f"unfilled placeholder: {out[start : start + 30]!r}")
    return out
