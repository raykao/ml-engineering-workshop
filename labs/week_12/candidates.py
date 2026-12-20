"""Deliberately flawed candidates, to prove the eval gate can say no.

An evals-first project tests its tests: before trusting a gate, feed it models you *know* are bad and
check that each one fails for the reason you expect.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from labs.week_09.servable import Splits, train_sklearn
from labs.week_12.pipeline import package_bundle
from labs.week_12.spec import EvalSpec


def build_candidate(
    kind: str, dest: Path | str, splits: Splits, spec: EvalSpec
) -> tuple[Path, np.ndarray]:
    """Package a candidate and return ``(bundle, training-pipeline scores on the test rows)``.

    kinds: ``good`` (full training data), ``shuffled`` (labels randomly permuted: it learns nothing),
    ``tiny`` (trained on 100 rows: under-fit and unstable).
    """
    train = splits
    if kind == "shuffled":
        rng = np.random.default_rng(0)
        train = dataclasses.replace(splits, y_train=rng.permutation(splits.y_train))
    elif kind == "tiny":
        train = dataclasses.replace(
            splits, X_train=splits.X_train.head(100), y_train=splits.y_train[:100]
        )
    elif kind != "good":
        raise ValueError(f"unknown candidate kind {kind!r}")
    pipeline = train_sklearn(train, "logreg")
    bundle, _ = package_bundle(pipeline, splits, Path(dest), spec, f"candidate-{kind}")
    return bundle, pipeline.predict_proba(splits.X_test)[:, 1]
