"""CI evaluation step: score the trained model on the held-out (newest) split.

    uv run python -m labs.week_04.ci.evaluate --model-dir labs/week_04/output/ci
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib

from labs.common.data import load_ci_runs
from labs.week_04.pipeline import evaluate, features_and_target, time_split


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the CI-trained model.")
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    meta = json.loads((args.model_dir / "train_meta.json").read_text())
    pipe = joblib.load(args.model_dir / "model.joblib")
    _dev, test = time_split(load_ci_runs(), test_frac=0.2)
    X_test, y_test = features_and_target(test)

    metrics = evaluate(y_test, pipe.predict_proba(X_test)[:, 1], threshold=meta["threshold"])
    metrics = {k: round(v, 4) for k, v in metrics.items()}
    (args.model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())
