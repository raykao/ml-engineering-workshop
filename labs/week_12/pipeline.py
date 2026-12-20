"""The capstone pipeline: data -> validate -> train -> track -> export ONNX -> release bundle.

    python -m labs.week_12.pipeline --out-dir labs/week_12/output/run

Every stage is a small function so a different problem can swap one in. The output is a *candidate
bundle* (``model.onnx``, ``manifest.json``, ``MODEL_CARD.md``, ``SHA256SUMS``) in the Day 45 shape,
which is exactly what the eval gate judges and the service loads. Substitute your own model by
replacing ``train``: the rest only needs a fitted scikit-learn pipeline of the same input contract,
or, for a PyTorch model, the Week 9 export helpers in their place.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from labs.common.data import load_ci_runs
from labs.week_09.features import frame_to_onnx_feed
from labs.week_09.onnx_tools import export_sklearn, positive_probability
from labs.week_09.package import (
    render_model_card,
    sha256_file,
    stamp_onnx,
    write_checksums,
    write_manifest,
)
from labs.week_09.servable import Splits, get_splits, train_sklearn
from labs.week_11.continuous_training import SKOPS_TRUSTED
from labs.week_11.validation import validate
from labs.week_12.spec import EvalSpec, load_spec

HERE = Path(__file__).parent
MODEL_CARD_TEMPLATE = HERE.parent / "week_09" / "model_card_onnx.md"
REGISTERED_MODEL = "build-failure-predictor"


class DataValidationError(RuntimeError):
    """The input data failed its schema; training would have learned from garbage."""


@dataclass
class Candidate:
    bundle: Path
    pipeline: Pipeline
    splits: Splits
    metrics: dict[str, float]
    run_id: str | None = None


def git_sha(cwd: Path = HERE) -> str:
    out = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        cwd=cwd,
        check=False,
    )
    return out.stdout.strip() or "unknown"


def data_fingerprint(df: pd.DataFrame) -> str:
    """A short content hash of the training frame: same rows, same hash, on any machine."""
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()[:12]


def validated_splits(drifted: bool = False) -> Splits:
    problems = validate(load_ci_runs(drifted=drifted))
    if problems:
        raise DataValidationError("; ".join(problems))
    return get_splits(drifted=drifted)


def package_bundle(
    pipeline: Pipeline,
    splits: Splits,
    dest: Path | str,
    spec: EvalSpec,
    version: str,
    extra_manifest: dict | None = None,
) -> tuple[Path, dict[str, float]]:
    """Export to ONNX, stamp metadata, and write manifest, card and checksums. Returns metrics."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    sha = git_sha()
    raw = export_sklearn(pipeline, dest / "_raw.onnx")
    stamp_onnx(
        raw,
        dest / "model.onnx",
        {
            "model_name": spec.name,
            "model_version": version,
            "git_sha": sha,
            "threshold": str(spec.threshold),
        },
    )
    raw.unlink()

    sess = ort.InferenceSession(str(dest / "model.onnx"), providers=["CPUExecutionProvider"])
    proba = positive_probability(sess.run(None, frame_to_onnx_feed(splits.test_raw)))
    metrics = {
        "roc_auc": round(float(roc_auc_score(splits.y_test, proba)), 4),
        "pr_auc": round(float(average_precision_score(splits.y_test, proba)), 4),
        "n_test": len(proba),
        "threshold": spec.threshold,
    }
    table = "\n".join(
        ["| Metric | Value |", "| --- | --- |"] + [f"| {k} | {v} |" for k, v in metrics.items()]
    )
    opsets = ", ".join(
        f"{o.domain or 'ai.onnx'} {o.version}"
        for o in onnx.load(str(dest / "model.onnx")).opset_import
    )
    (dest / "MODEL_CARD.md").write_text(
        render_model_card(
            MODEL_CARD_TEMPLATE.read_text(),
            {
                "name": spec.name,
                "version": version,
                "opset": opsets,
                "model_sha256": sha256_file(dest / "model.onnx"),
                "training_data": "`labs/data/ci_runs.csv`, oldest 80% by timestamp",
                "git_sha": sha,
                "threshold": str(spec.threshold),
                "metrics_table": table,
            },
        )
    )
    write_manifest(
        dest,
        name=spec.name,
        version=version,
        metrics=metrics,
        extra={"git_sha": sha, **(extra_manifest or {})},
    )
    write_checksums(dest)
    return dest, metrics


def track(
    pipeline: Pipeline,
    splits: Splits,
    bundle: Path,
    spec: EvalSpec,
    metrics: dict[str, float],
    family: str,
    tracking_uri: str,
    register: bool = False,
) -> str:
    """Log the run to MLflow: parameters, metrics, the fitted pipeline and the release bundle."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("capstone")
    with mlflow.start_run(run_name=f"train-{family}") as run:
        mlflow.log_params(
            {
                "family": family,
                "n_train": len(splits.y_train),
                "n_test": len(splits.y_test),
                "threshold": spec.threshold,
                "data_fingerprint": data_fingerprint(splits.train_raw),
                "spec_version": spec.spec_version,
            }
        )
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        mlflow.set_tags({"git_sha": git_sha(), "onnx_sha256": sha256_file(bundle / "model.onnx")})
        info = mlflow.sklearn.log_model(
            pipeline,
            name="sklearn_model",
            signature=infer_signature(
                splits.X_test.head(50), pipeline.predict_proba(splits.X_test.head(50))
            ),
            pyfunc_predict_fn="predict_proba",
            skops_trusted_types=SKOPS_TRUSTED[family],
        )
        mlflow.log_artifacts(str(bundle), artifact_path="bundle")
        mlflow.log_artifact(str(HERE / "evals.yaml"))
        if register:
            mlflow.register_model(info.model_uri, REGISTERED_MODEL)
        return run.info.run_id


def train_and_package(
    out_dir: Path | str,
    *,
    family: str = "logreg",
    tracking_uri: str | None = None,
    version: str = "1.0.0",
    spec: EvalSpec | None = None,
    register: bool = False,
) -> Candidate:
    spec = spec or load_spec()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = validated_splits()
    pipeline = train_sklearn(splits, family)
    bundle, metrics = package_bundle(pipeline, splits, out_dir / "bundle", spec, version)
    # The training-time scores, kept beside (not inside) the bundle for the gate's parity check.
    np.save(out_dir / "parity_reference.npy", pipeline.predict_proba(splits.X_test)[:, 1])
    tracking_uri = tracking_uri or f"sqlite:///{(out_dir / 'mlflow.db').resolve()}"
    run_id = track(pipeline, splits, bundle, spec, metrics, family, tracking_uri, register)
    return Candidate(bundle, pipeline, splits, metrics, run_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default=str(HERE / "output" / "run"))
    parser.add_argument("--family", default="logreg", choices=["logreg", "hgb"])
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    cand = train_and_package(
        args.out_dir,
        family=args.family,
        tracking_uri=args.tracking_uri,
        version=args.version,
        register=args.register,
    )
    print(json.dumps({"bundle": str(cand.bundle), "metrics": cand.metrics, "run_id": cand.run_id}))


if __name__ == "__main__":
    main()
