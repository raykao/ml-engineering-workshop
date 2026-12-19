"""Build Failure Predictor - Week 3 reference solution (Day 15).

Predict, at the moment a GitHub Actions run is queued, whether it will fail, so the platform
can route risky runs to the full test matrix first, put them on bigger runners or ping a
reviewer.

Reusable pieces:

* ``add_features``  - feature engineering that only uses information available at queue time.
* ``time_split``    - train on earlier months, validate and test on later ones.
* ``build_pipeline``- feature engineering + preprocessing + model as ONE scikit-learn Pipeline,
  i.e. a single deployable artifact that takes raw run records and returns probabilities.
* ``evaluate`` / ``to_markdown`` / ``choose_threshold`` / ``CostModel`` - re-exported from
  ``labs.week_03.evaluation``.

Run the whole week project (trains candidates, picks a winner on validation, reports on test):

    uv run python -m labs.week_03.build_failure_model
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)

from labs.common.make_ci_dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from labs.week_03.evaluation import (
    CostModel,
    choose_threshold,
    compute_metrics,
    evaluate,
    to_markdown,
)

__all__ = [
    "DEFAULT_COSTS",
    "ENGINEERED_FEATURES",
    "RAW_FEATURES",
    "CostModel",
    "add_features",
    "build_pipeline",
    "choose_threshold",
    "evaluate",
    "run_project",
    "time_split",
    "to_markdown",
]

RAW_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
ENGINEERED_FEATURES = [
    "log_churn", "log_files_changed", "log_tenure", "big_change_no_tests",
    "windows_rust_or_java", "off_hours", "is_friday",
]
DEFAULT_COSTS = CostModel(fp=5.0, fn=40.0, tp=25.0, tn=0.0)
OUT = Path(__file__).resolve().parent / "output"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with engineered columns added.

    Every feature is a pure function of one row's queue-time fields: no labels, no statistics
    learned from other rows, nothing from the future. That makes it safe to run before the
    split *and* inside the deployed Pipeline.
    """
    out = df.copy()
    churn = np.log1p(out["lines_added"] + out["lines_deleted"])
    out["log_churn"] = churn
    out["log_files_changed"] = np.log1p(out["files_changed"])
    out["log_tenure"] = np.log1p(out["author_tenure_days"])
    # Interactions found during error analysis (Day 15, Step 2).
    out["big_change_no_tests"] = ((churn > 5.0) & (out["tests_changed"] == 0)).astype(int)
    out["windows_rust_or_java"] = (
        (out["runner_os"] == "windows") & out["language"].isin(["rust", "java"])
    ).astype(int)
    out["off_hours"] = ((out["hour_of_day"] >= 22) | (out["hour_of_day"] <= 5)).astype(int)
    out["is_friday"] = (out["day_of_week"] == 4).astype(int)
    return out


def time_split(
    df: pd.DataFrame,
    val_start: str = "2026-09-01",
    test_start: str = "2026-11-01",
    time_col: str = "timestamp",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by time: train < val_start <= val < test_start <= test."""
    t = pd.to_datetime(df[time_col])
    vs, ts = pd.Timestamp(val_start), pd.Timestamp(test_start)
    if not vs < ts:
        raise ValueError("val_start must be before test_start")
    train, val, test = df[t < vs], df[(t >= vs) & (t < ts)], df[t >= ts]
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("time_split produced an empty split; check the dates")
    return train, val, test


def _linear_preprocessor(numeric: list[str], target_encode: bool) -> ColumnTransformer:
    num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    if target_encode:
        # High-cardinality 'repo' gets a cross-fitted target encoding; the rest are one-hot.
        return ColumnTransformer([
            ("num", num, numeric),
            ("te", make_pipeline(TargetEncoder(cv=StratifiedKFold(5, shuffle=True, random_state=0)),
                                StandardScaler()), ["repo"]),
            ("ohe", OneHotEncoder(handle_unknown="ignore"),
             [c for c in CATEGORICAL_FEATURES if c != "repo"]),
        ])
    return ColumnTransformer([
        ("num", num, numeric),
        ("ohe", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def build_pipeline(
    kind: str = "logreg",
    *,
    engineered: bool = True,
    target_encode: bool = False,
    **model_params,
) -> Pipeline:
    """Return an unfitted Pipeline: [add_features] -> preprocessing -> model.

    ``kind`` is ``"logreg"``, ``"hgb"`` (HistGradientBoosting) or ``"majority"`` (baseline).
    The Pipeline accepts a raw DataFrame of run records (extra columns are ignored).
    """
    numeric = NUMERIC_FEATURES + (ENGINEERED_FEATURES if engineered else [])
    steps = []
    if engineered:
        steps.append(("features", FunctionTransformer(add_features)))

    if kind == "logreg":
        params = {"alpha": 1.0, "max_iter": 2000} | model_params
        steps += [("pre", _linear_preprocessor(numeric, target_encode)),
                  ("model", LogisticRegression(**params))]
    elif kind == "hgb":
        pre = ColumnTransformer(
            [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
              CATEGORICAL_FEATURES),
             ("num", "passthrough", numeric)],
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")
        params = {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 15,
                  "min_samples_leaf": 50, "l2_regularization": 1.0, "random_state": 0,
                  "categorical_features": CATEGORICAL_FEATURES} | model_params
        steps += [("pre", pre), ("model", HistGradientBoostingClassifier(**params))]
    elif kind == "majority":
        steps = [("model", DummyClassifier(strategy="prior"))]
    else:
        raise ValueError(f"unknown model kind: {kind!r}")
    return Pipeline(steps)


def _markdown_table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(frame.columns) + " |"
    sep = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, sep, *body])


CANDIDATES = {
    "majority_baseline": {"kind": "majority"},
    "logreg_raw": {"kind": "logreg", "engineered": False},
    "logreg_engineered": {"kind": "logreg", "engineered": True},
    "logreg_engineered_te": {"kind": "logreg", "engineered": True, "target_encode": True},
    "hgb_raw": {"kind": "hgb", "engineered": False},
    "hgb_engineered": {"kind": "hgb", "engineered": True},
}


def run_project(
    df: pd.DataFrame | None = None,
    *,
    costs: CostModel = DEFAULT_COSTS,
    out_dir: Path = OUT,
    n_boot: int = 500,
) -> dict:
    """Train every candidate on the time split, select on validation, report on test.

    Returns a dict with the validation leaderboard, the winner's name and threshold, the test
    reports (baseline and winner) and the Markdown report text. Also saves the winning
    Pipeline with joblib and the report under ``out_dir``.
    """
    if df is None:
        from labs.common.data import load_ci_runs

        df = load_ci_runs()
    train, val, test = time_split(df)
    rows, fitted = [], {}
    for name, spec in CANDIDATES.items():
        model = build_pipeline(**spec).fit(train, train[TARGET])
        p_val = model.predict_proba(val)[:, 1]
        t, cost = choose_threshold(val[TARGET], p_val, costs)
        m = compute_metrics(val[TARGET], p_val, threshold=t)
        rows.append({"model": name, "val_roc_auc": m["roc_auc"],
                     "val_avg_precision": m["average_precision"],
                     "val_log_loss": m["log_loss"], "threshold": t, "val_cost_per_run": cost})
        fitted[name] = (model, t)
    board = pd.DataFrame(rows).sort_values("val_cost_per_run", ignore_index=True)
    winner = board.loc[board["model"] != "majority_baseline", "model"].iloc[0]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for name in ("majority_baseline", "logreg_raw", winner):
        if name in [r["name"] for r in reports]:
            continue
        model, t = fitted[name]
        reports.append(evaluate(test[TARGET], model.predict_proba(test)[:, 1], threshold=t,
                                costs=costs, name=name, n_boot=n_boot,
                                out_dir=out_dir if name == winner else None))
    md = to_markdown(reports, title="Build Failure Predictor — Week 3 eval (time-based test split)")
    md = ("# Week 3 project: eval report\n\n"
          f"Train: {train['timestamp'].min():%Y-%m-%d} to {train['timestamp'].max():%Y-%m-%d} "
          f"({len(train):,} runs). Validation: {len(val):,} runs. Test: {len(test):,} runs "
          f"from {test['timestamp'].min():%Y-%m-%d}.\n\n"
          "### Validation leaderboard (model and threshold selection)\n\n"
          + _markdown_table(board.round(3)) + "\n\n" + md)
    (out_dir / "week03_eval_report.md").write_text(md)
    joblib.dump(fitted[winner][0], out_dir / "build_failure_model.joblib")
    return {"leaderboard": board, "winner": winner, "threshold": fitted[winner][1],
            "test_reports": reports, "markdown": md}


if __name__ == "__main__":
    result = run_project()
    print(result["markdown"])
    print(f"winner: {result['winner']} at threshold {result['threshold']:.2f}")
    print(f"saved {OUT / 'build_failure_model.joblib'} and {OUT / 'week03_eval_report.md'}")
