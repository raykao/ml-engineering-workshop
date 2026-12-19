"""CI training step: fit the configured pipeline and save it with its metadata.

    uv run python -m labs.week_04.ci.train --out-dir labs/week_04/output/ci
    uv run python -m labs.week_04.ci.train --config my_config.json --out-dir ...

If MLFLOW_TRACKING_URI is set (e.g. a remote server in a training workflow), the run is also
logged to MLflow. In plain PR CI it is unset and nothing leaves the runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import joblib

from labs.common.data import DATA_DIR, load_ci_runs
from labs.week_04.pipeline import build_pipeline, evaluate, features_and_target, time_split

DEFAULT_CONFIG = Path(__file__).with_name("train_config.json")


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the build-failure model for CI.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    cfg = json.loads(args.config.read_text())
    df = load_ci_runs()
    dev, _test = time_split(df, test_frac=0.2)  # the newest 20% is reserved for evaluate.py
    train, val = time_split(dev, test_frac=0.25)
    X_train, y_train = features_and_target(train)
    X_val, y_val = features_and_target(val)

    pipe = build_pipeline(cfg["model"], seed=cfg.get("seed", 42), **cfg.get("params", {}))
    pipe.fit(X_train, y_train)
    val_metrics = evaluate(y_val, pipe.predict_proba(X_val)[:, 1])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, args.out_dir / "model.joblib")
    meta = {
        "config": cfg,
        "threshold": val_metrics["threshold"],  # chosen on validation, applied unchanged to test
        "n_train": len(X_train),
        "data_md5": file_md5(DATA_DIR / "ci_runs.csv"),
        "git_sha": os.environ.get("GITHUB_SHA", "local"),
    }
    (args.out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    if os.environ.get("MLFLOW_TRACKING_URI"):
        from labs.week_04.tracking import (
            configure_tracking,
            get_or_create_experiment,
            log_fitted_model,
        )

        configure_tracking()
        get_or_create_experiment("build-failure-ci")
        run_id, _ = log_fitted_model(
            pipe, cfg["model"], cfg.get("params", {}), X_val,
            {f"val_{k}": v for k, v in val_metrics.items()},
            run_name=f"ci-{meta['git_sha'][:7]}", tags={"git_sha": meta["git_sha"]},
        )
        print(f"logged MLflow run {run_id}")

    print(f"trained {cfg['model']} {cfg.get('params', {})} on {len(X_train):,} rows; "
          f"threshold {meta['threshold']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
