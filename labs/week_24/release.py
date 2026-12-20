"""Release packaging for the capstone: a self-describing, checksummed, signable directory.

    release/
      model.gguf              the shipped weights (one quantization)
      MODEL_CARD.md           rendered from model_card_template.md
      eval_report.json        every number the gate looked at, plus the gate verdict
      training_manifest.json  base model + revision, data hashes, config, versions, commit
      Kitfile                 so `kit pack` can turn the directory into a ModelKit
      SHA256SUMS              `sha256sum -c SHA256SUMS` format

The signature (OpenSSF model-signing) covers every file in the directory, so it is written
*next to* the directory, not inside it.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import yaml

from labs.week_23 import oci
from labs.week_23.supplychain import sha256_file

HERE = Path(__file__).resolve().parent
CARD_TEMPLATE = HERE / "model_card_template.md"
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


def render_template(text: str, context: dict) -> str:
    """Replace ``{{key}}``; a placeholder without a value is an error, not an empty string."""
    missing = sorted({m for m in _PLACEHOLDER.findall(text) if m not in context})
    if missing:
        raise KeyError(f"no value for placeholders: {missing}")
    return _PLACEHOLDER.sub(lambda m: str(context[m.group(1)]), text)


def kitfile(name: str, version: str, description: str, author: str, model_path: str,
            docs: dict[str, str], license: str = "Apache-2.0") -> str:  # fmt: skip
    """A KitOps Kitfile (manifestVersion 1.0.0) describing the release directory."""
    doc = {
        "manifestVersion": "1.0.0",
        "package": {
            "name": name,
            "version": version,
            "description": description,
            "authors": [author],
            "license": license,
        },
        "model": {"name": name, "path": model_path, "license": license},
        "docs": [{"path": p, "description": d} for p, d in docs.items()],
    }
    return yaml.safe_dump(doc, sort_keys=False)


def place(src: Path, dst: Path) -> None:
    """Hard-link when possible (no second copy of a large file), else copy."""
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_sha256sums(release_dir: Path, name: str = "SHA256SUMS") -> dict[str, str]:
    sums = {
        p.name: sha256_file(p)
        for p in sorted(release_dir.iterdir())
        if p.is_file() and p.name != name
    }
    (release_dir / name).write_text("".join(f"{h}  {n}\n" for n, h in sums.items()))
    return sums


def check_sha256sums(release_dir: Path, name: str = "SHA256SUMS") -> list[str]:
    """Names of files whose hash differs from SHA256SUMS (missing files count as different)."""
    bad = []
    for line in (release_dir / name).read_text().splitlines():
        digest, fname = line.split(maxsplit=1)
        path = release_dir / fname
        if not path.exists() or sha256_file(path) != digest:
            bad.append(fname)
    return bad


def push_model_image(oras_bin: str, repo: str, version: str, gguf: Path, workdir: Path) -> dict:
    """Push the release's model image (model at /models/model.gguf) as ``repo:version``.

    Labels and annotations depend only on the version, and the layer is built reproducibly, so
    the same file and version always give the same digest: anyone can rebuild and compare.
    """
    meta = {"org.opencontainers.image.version": version}
    return oci.push_model_image(
        oras_bin, f"{repo}:{version}", {"models/model.gguf": gguf}, workdir,
        labels=meta, annotations=meta,
    )  # fmt: skip
