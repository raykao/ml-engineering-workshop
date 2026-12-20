"""Model loading and inference, with no web framework in sight.

Keeping this separate from ``app.py`` means the model can be tested, benchmarked and reused (batch
jobs, a gRPC wrapper) without importing FastAPI.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from labs.week_09.features import records_to_columns, to_onnx_feed


class BundleError(RuntimeError):
    """The model bundle is missing, tampered with, or does not match its manifest."""


def _verify_checksums(bundle: Path) -> None:
    sums = bundle / "SHA256SUMS"
    if not sums.exists():
        raise BundleError(f"{sums} not found: refusing to load an unverifiable bundle")
    listed = set()
    for line in sums.read_text().splitlines():
        expected, _, name = line.partition("  ")
        digest = hashlib.sha256((bundle / name).read_bytes()).hexdigest()
        if digest != expected:
            raise BundleError(f"checksum mismatch for {name}")
        listed.add(name)
    uncovered = {"model.onnx", "manifest.json"} - listed
    if uncovered:  # a file the checksums do not mention would be loaded unverified
        raise BundleError(f"SHA256SUMS does not cover {sorted(uncovered)}")


class ModelRuntime:
    """An ONNX Runtime session plus the contract from ``manifest.json``."""

    def __init__(
        self,
        bundle: Path | str,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        intra_op_threads: int = 1,
        verify: bool = True,
    ) -> None:
        bundle = Path(bundle)
        if verify:
            _verify_checksums(bundle)
        self.manifest: dict[str, Any] = json.loads((bundle / "manifest.json").read_text())
        self.sha256 = hashlib.sha256((bundle / "model.onnx").read_bytes()).hexdigest()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(bundle / "model.onnx"), opts, providers=list(providers)
        )
        # ORT silently falls back to CPU for providers it cannot load; fail instead (Day 43).
        missing = [p for p in providers if p not in self.session.get_providers()]
        if missing:
            raise BundleError(f"requested providers not active: {missing}")
        self.name: str = self.manifest["name"]
        self.version: str = self.manifest["version"]
        self.threshold: float = float(self.manifest["metrics"]["threshold"])
        self.input_names = [i.name for i in self.session.get_inputs()]

    def featurize(self, records: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
        return to_onnx_feed(records_to_columns(records))

    def run(self, feed: dict[str, np.ndarray]) -> np.ndarray:
        """P(failed=1) per row. skl2onnx classifiers return ``[label, probabilities (N, 2)]``."""
        outputs = self.session.run(None, feed)
        return np.asarray(outputs[1])[:, 1]

    def predict_proba(self, records: Sequence[Mapping[str, Any]]) -> np.ndarray:
        return self.run(self.featurize(records))

    def warm_up(self) -> None:
        """One full-width call so the first real request does not pay for lazy initialisation."""
        row = {
            "repo": "svc-auth",
            "language": "python",
            "runner_os": "ubuntu",
            "branch_type": "main",
            "lines_added": 10,
            "lines_deleted": 2,
            "files_changed": 1,
            "tests_changed": 1,
            "dependency_update": False,
            "author_tenure_days": 100,
            "author_recent_failures": 0,
            "hour_of_day": 12,
            "day_of_week": 1,
            "repo_flaky_tests": 1,
            "cache_hit": None,
        }
        self.predict_proba([row, row])
