"""Build (or reuse) the model bundle that Week 10 serves.

The bundle is the Day 45 shape: ``model.onnx`` with stamped metadata, ``manifest.json`` and
``SHA256SUMS``. The model is the Build Failure Predictor's logistic regression pipeline exported
with skl2onnx. Substitute your own model by writing a bundle with the same layout: the service only
needs ``model.onnx`` and ``manifest.json``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import onnxruntime as ort
from sklearn.metrics import average_precision_score, roc_auc_score

from labs.week_09.features import frame_to_onnx_feed
from labs.week_09.onnx_tools import export_sklearn, positive_probability
from labs.week_09.package import stamp_onnx, write_checksums, write_manifest
from labs.week_09.servable import get_splits, train_sklearn

HERE = Path(__file__).parent
DEFAULT_BUNDLE = HERE / "output" / "bundle"
MODEL_NAME = "build-failure-predictor"
MODEL_VERSION = "0.3.0"
THRESHOLD = 0.2


def git_sha() -> str:
    out = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
        cwd=HERE,
    )
    return out.stdout.strip() or "unknown"


def ensure_bundle(dest: Path | str = DEFAULT_BUNDLE, rebuild: bool = False) -> Path:
    """Return ``dest`` containing a servable bundle, building it first if needed."""
    dest = Path(dest)
    if (dest / "model.onnx").exists() and (dest / "manifest.json").exists() and not rebuild:
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    splits = get_splits()
    raw = export_sklearn(train_sklearn(splits, "logreg"), dest / "_raw.onnx")
    stamp_onnx(
        raw,
        dest / "model.onnx",
        {
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "git_sha": git_sha(),
            "threshold": str(THRESHOLD),
        },
    )
    raw.unlink()
    sess = ort.InferenceSession(str(dest / "model.onnx"), providers=["CPUExecutionProvider"])
    proba = positive_probability(sess.run(None, frame_to_onnx_feed(splits.test_raw)))
    metrics = {
        "roc_auc": round(float(roc_auc_score(splits.y_test, proba)), 4),
        "pr_auc": round(float(average_precision_score(splits.y_test, proba)), 4),
        "n_test": len(proba),
        "threshold": THRESHOLD,
    }
    write_manifest(
        dest, name=MODEL_NAME, version=MODEL_VERSION, metrics=metrics, extra={"git_sha": git_sha()}
    )
    write_checksums(dest)
    return dest
