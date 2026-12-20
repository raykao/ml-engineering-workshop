"""Assemble a minimal Docker build context for the inference service."""

from __future__ import annotations

import shutil
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parent.parent

# Direct runtime dependencies. Pinned to the versions this environment was tested with.
RUNTIME_PACKAGES = [
    "fastapi",
    "uvicorn",
    "pydantic",
    "onnxruntime",
    "numpy",
    "pandas",
    "prometheus-client",
    "opentelemetry-sdk",
    "opentelemetry-exporter-otlp-proto-http",
]
# Only the modules the service imports (features pulls in the dataset's category lists).
SOURCE_FILES = [
    "labs/__init__.py",
    "labs/common/__init__.py",
    "labs/common/make_ci_dataset.py",
    "labs/week_09/__init__.py",
    "labs/week_09/features.py",
    "labs/week_10/__init__.py",
    "labs/week_10/service/__init__.py",
    "labs/week_10/service/app.py",
    "labs/week_10/service/observability.py",
    "labs/week_10/service/runtime.py",
    "labs/week_10/service/schemas.py",
]


def requirements_text() -> str:
    return "".join(f"{pkg}=={metadata.version(pkg)}\n" for pkg in RUNTIME_PACKAGES)


def assemble_context(dest: Path | str, bundle: Path | str) -> Path:
    """Create ``dest`` with Dockerfile, requirements.txt, source files and the model bundle."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    for rel in SOURCE_FILES:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, target)
    shutil.copytree(bundle, dest / "bundle")
    shutil.copy2(HERE / "service" / "Dockerfile", dest / "Dockerfile")
    (dest / "requirements.txt").write_text(requirements_text())
    return dest
