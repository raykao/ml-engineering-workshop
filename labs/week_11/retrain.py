"""A retraining job: train a challenger, gate it against the registered champion, optionally promote.

    python -m labs.week_11.retrain --tracking-uri sqlite:///labs/week_11/output/mlflow.db --bootstrap

"Fresh data" is the drifted year from ``load_ci_runs(drifted=True)`` standing in for newly labelled
production traffic. The challenger trains on the original training split *plus* the fresh training
split and is judged on the newest fresh rows, which the champion has never seen.

Exit code is 0 whether or not the gate passes (a rejected challenger is a normal outcome, not a
failed job). The decision is written to ``decision.json`` and, in GitHub Actions, to the file named
by the GITHUB_OUTPUT environment variable.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import brier_score_loss

from labs.week_09.servable import build_sklearn, get_splits
from labs.week_11.continuous_training import (
    CHALLENGER,
    CHAMPION,
    alias_version,
    evaluate_gate,
    promote,
    register,
)
from labs.week_11.evalkit import auc

MODEL_NAME = "ci-failure-predictor"


def _metrics(y, p) -> dict[str, float]:
    return {"roc_auc": auc(y, p), "brier": float(brier_score_loss(y, p))}


def run(
    tracking_uri: str,
    out_dir: Path,
    family: str = "logreg",
    bootstrap: bool = False,
    do_promote: bool = False,
    model_name: str = MODEL_NAME,
) -> dict:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("continuous-training")
    client = MlflowClient()
    original, fresh = get_splits(), get_splits(drifted=True)

    if alias_version(client, model_name, CHAMPION) is None:
        if not bootstrap:
            raise SystemExit(f"{model_name} has no {CHAMPION!r} alias; run with --bootstrap once")
        first = build_sklearn(family).fit(original.X_train, original.y_train)
        v1 = register(
            model_name,
            first,
            family,
            original.X_test.head(5),
            _metrics(original.y_test, first.predict_proba(original.X_test)[:, 1]),
            tags={"trained_on": "original"},
        )
        promote(client, model_name, v1)

    X_train = pd.concat([original.X_train, fresh.X_train], ignore_index=True)
    y_train = np.concatenate([original.y_train, fresh.y_train])
    challenger = build_sklearn(family).fit(X_train, y_train)
    X_eval, y_eval = fresh.X_test, fresh.y_test
    p_new = challenger.predict_proba(X_eval)[:, 1]
    version = register(
        model_name,
        challenger,
        family,
        X_eval.head(5),
        _metrics(y_eval, p_new),
        tags={"trained_on": "original+fresh"},
    )
    client.set_registered_model_alias(model_name, CHALLENGER, version)

    champion = mlflow.pyfunc.load_model(f"models:/{model_name}@{CHAMPION}")
    p_old = np.asarray(champion.predict(X_eval))[:, 1]
    decision = evaluate_gate(y_eval, p_old, p_new, slices=fresh.test_raw)
    result = {
        "challenger_version": version,
        "champion_version": alias_version(client, model_name, CHAMPION),
        "promote": bool(decision.promote),
        "reasons": decision.reasons,
        "auc_delta": vars(decision.auc_delta),
        "brier_improvement": vars(decision.brier_improvement),
        "promoted": False,
    }
    if decision.promote and do_promote:
        promote(client, model_name, version)
        result["promoted"] = True
        result["champion_version"] = version

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "decision.json").write_text(json.dumps(result, indent=2, default=float))
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
            fh.write(f"promote={str(result['promote']).lower()}\n")
            fh.write(f"challenger_version={version}\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tracking-uri", default="sqlite:///labs/week_11/output/mlflow.db")
    parser.add_argument("--out-dir", type=Path, default=Path("labs/week_11/output/retrain"))
    parser.add_argument("--family", default="logreg", choices=["logreg", "hgb"])
    parser.add_argument(
        "--bootstrap", action="store_true", help="register a first champion if none"
    )
    parser.add_argument(
        "--promote", action="store_true", help="move the champion alias if the gate passes"
    )
    parser.add_argument(
        "--only-promote",
        metavar="VERSION",
        help="skip training: point the champion alias at an already-gated version",
    )
    args = parser.parse_args()
    if args.only_promote:
        mlflow.set_tracking_uri(args.tracking_uri)
        promote(MlflowClient(), MODEL_NAME, args.only_promote)
        print(f"{MODEL_NAME}@{CHAMPION} -> version {args.only_promote}")
        return
    result = run(args.tracking_uri, args.out_dir, args.family, args.bootstrap, args.promote)
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
