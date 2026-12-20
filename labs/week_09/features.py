"""Serving-friendly feature engineering for the Build Failure Predictor (Month 3).

Month 1's ``add_features`` is a pandas function inside a scikit-learn ``FunctionTransformer``.
That is perfect for training and awkward for serving: converters such as skl2onnx cannot turn
arbitrary Python into a graph, and a lean inference container should not need pandas.

This module is the *single source of truth* for feature engineering in Month 3. It works on plain
NumPy columns, so the training code (through ``featurize_frame``) and the service
(through ``featurize_columns`` / ``records_to_columns``) run exactly the same code, which is the
cure for training-serving skew. It also makes the missing-value indicator explicit
(``cache_hit_missing``), because skl2onnx cannot export ``SimpleImputer(add_indicator=True)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from labs.common.make_ci_dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES

ENGINEERED = [
    "log_churn",
    "big_change_no_tests",
    "windows_jvm_or_rust",
    "off_hours",
    "cache_hit_missing",
]
NUMERIC_INPUTS = NUMERIC_FEATURES + ENGINEERED
MODEL_INPUTS = CATEGORICAL_FEATURES + NUMERIC_INPUTS  # the ONNX graph's input names, in order
RAW_INPUTS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def engineer(cols: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Raw 1-D columns -> the engineered 1-D columns (pure NumPy, no pandas)."""
    added = np.asarray(cols["lines_added"], dtype=np.float64)
    deleted = np.asarray(cols["lines_deleted"], dtype=np.float64)
    churn = np.log1p(added + deleted)
    tests = np.asarray(cols["tests_changed"], dtype=np.float64)
    hour = np.asarray(cols["hour_of_day"], dtype=np.float64)
    os_ = np.asarray(cols["runner_os"]).astype(str)
    lang = np.asarray(cols["language"]).astype(str)
    cache = np.asarray(cols["cache_hit"], dtype=np.float64)
    return {
        "log_churn": churn,
        "big_change_no_tests": ((churn > 5.0) & (tests == 0)).astype(np.float64),
        "windows_jvm_or_rust": ((os_ == "windows") & np.isin(lang, ["rust", "java"])).astype(
            np.float64
        ),
        "off_hours": ((hour >= 22) | (hour <= 5)).astype(np.float64),
        "cache_hit_missing": np.isnan(cache).astype(np.float64),
    }


def featurize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Raw CI-run DataFrame -> model-input DataFrame (training side)."""
    cols = {c: df[c].to_numpy() for c in RAW_INPUTS}
    cols.update(engineer(cols))
    return pd.DataFrame({c: cols[c] for c in MODEL_INPUTS}, index=df.index)


def records_to_columns(records: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """List of request dicts -> raw columns. ``None`` becomes NaN for numeric columns."""
    out: dict[str, np.ndarray] = {}
    for c in CATEGORICAL_FEATURES:
        out[c] = np.array([r[c] for r in records], dtype=object)
    for c in NUMERIC_FEATURES:
        out[c] = np.array([np.nan if r.get(c) is None else r[c] for r in records], dtype=np.float64)
    return out


def to_onnx_feed(cols: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Raw columns -> exactly what the ONNX graph wants: ``(N, 1)`` string / float32 tensors."""
    full = dict(cols)
    full.update(engineer(cols))
    feed: dict[str, np.ndarray] = {}
    for c in CATEGORICAL_FEATURES:
        feed[c] = np.asarray(full[c], dtype=object).reshape(-1, 1)
    for c in NUMERIC_INPUTS:
        feed[c] = np.asarray(full[c], dtype=np.float32).reshape(-1, 1)
    return feed


def frame_to_onnx_feed(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Convenience: raw DataFrame -> ONNX feed (used by labs and parity tests)."""
    return to_onnx_feed({c: df[c].to_numpy() for c in RAW_INPUTS})
