"""Load a registered model in a clean process and score raw CI rows (Day 38 serving check).

    uv run python labs/week_08/serve_check.py --tracking-uri sqlite:///labs/week_08/output/mlflow.db \\
        --model-uri models:/ci_failure_net@champion --csv labs/data/ci_runs.csv

``--isolate`` first makes the course repository *un-importable* (removes it from ``sys.path`` and drops the
editable-install hook). If the model still loads, everything it needs travelled inside the model artifact.
This file deliberately imports nothing from ``labs``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def isolate_from_repo() -> None:
    def in_repo(p: str) -> bool:
        path = Path(p or ".").resolve()
        return path.is_relative_to(REPO_ROOT) and ".venv" not in path.parts

    sys.path[:] = [p for p in sys.path if not in_repo(p)]
    sys.meta_path[:] = [f for f in sys.meta_path if "editable" not in type(f).__module__.lower()
                        and "editable" not in getattr(f, "__name__", "").lower()]
    for name in [m for m in sys.modules if m == "labs" or m.startswith("labs.")]:
        del sys.modules[name]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tracking-uri", required=True)
    p.add_argument("--model-uri", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--rows", type=int, default=5)
    p.add_argument("--isolate", action="store_true")
    a = p.parse_args()

    if a.isolate:
        isolate_from_repo()
        try:
            import labs
        except ModuleNotFoundError:
            print("repo importable before load: False")
        else:
            sys.exit("isolation failed: the repository is still importable")

    import mlflow
    import pandas as pd

    mlflow.set_tracking_uri(a.tracking_uri)
    mlflow.set_registry_uri(a.tracking_uri)
    model = mlflow.pyfunc.load_model(a.model_uri)
    rows = pd.read_csv(a.csv, parse_dates=["timestamp"]).tail(a.rows)
    scores = model.predict(rows)
    import labs

    print("labs imported from :", Path(labs.__file__).parent)
    print(scores.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
