# %% [markdown]
# # Day 15 — Feature engineering, Pipelines + Week 3 project
#
# Reference solution for the Day 15 lab and week project:
#
#     uv run python labs/week_03/day_015_week_project.py
#
# The reusable code lives in `labs/week_03/build_failure_model.py`; this script walks through
# how it was designed: time-based split, error analysis to find interactions, encoding choices
# (and target-encoding leakage), skew and missingness, the Pipeline as a deployable artifact,
# and finally the week project's eval report.

# %%
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import TargetEncoder

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from labs.week_03.build_failure_model import add_features, build_pipeline, run_project, time_split
from labs.week_03.leakage import is_time_ordered
from labs.week_03.workflow import make_logreg, three_way_split

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
df = load_ci_runs()

# %% [markdown]
# ## Step 1 — Time-based split: train on the past, test on the future

# %%
train, val, test = time_split(df, val_start="2026-09-01", test_start="2026-11-01")
for name, part in [("train", train), ("val", val), ("test", test)]:
    print(f"{name:<5} {part.timestamp.min():%Y-%m-%d} -> {part.timestamp.max():%Y-%m-%d}  "
          f"rows={len(part):>6,}  failure rate={part[TARGET].mean():.3f}")
print("time-ordered:", is_time_ordered(train.timestamp, val.timestamp)
      and is_time_ordered(val.timestamp, test.timestamp))

r_train, r_val, _ = three_way_split(df, seed=42)
for split_name, (a, b) in {"random": (r_train, r_val), "time": (train, val)}.items():
    m = build_pipeline("logreg", engineered=False).fit(a, a[TARGET])
    score = roc_auc_score(b[TARGET], m.predict_proba(b)[:, 1])
    print(f"logreg_raw, {split_name:<6} split: val ROC-AUC={score:.3f}")

# %% [markdown]
# ## Step 2 — Error analysis: where is the linear model wrong?
#
# Use *out-of-fold* predictions on the training set, so we never peek at validation while
# hunting for features. Residual = actual - predicted. A segment with a large positive mean
# residual fails more often than the model expects.

# %%
base = build_pipeline("logreg", engineered=False)
oof = cross_val_predict(base, train, train[TARGET], method="predict_proba",
                        cv=StratifiedKFold(5, shuffle=True, random_state=0))[:, 1]
ea = train.assign(pred=oof, resid=train[TARGET] - oof,
                  churn_bucket=pd.cut(np.log1p(train.lines_added + train.lines_deleted),
                                      [-1, 3, 4, 5, 6, 20],
                                      labels=["<=3", "3-4", "4-5", "5-6", ">6"]),
                  no_tests=(train.tests_changed == 0))
print("mean residual by log-churn bucket x (no tests changed):")
print(ea.pivot_table(index="churn_bucket", columns="no_tests", values="resid",
                     aggfunc="mean", observed=True).round(3))
print("\nmean residual by runner_os x language:")
print(ea.pivot_table(index="runner_os", columns="language", values="resid",
                     aggfunc="mean").round(3))
print("\nrun counts by runner_os x language:")
print(ea.pivot_table(index="runner_os", columns="language", values="resid",
                     aggfunc="size"))

# %% [markdown]
# ## Step 3 — Encodings, and the target-encoding trap
#
# Add a fake, high-cardinality `author_id` that is pure noise (3,000 authors). A naive target
# encoding (each author's mean failure rate, computed on the same rows you train on) makes
# noise look like signal. scikit-learn's `TargetEncoder` cross-fits to prevent that.

# %%
rng = np.random.default_rng(0)
tr_a = train.assign(author_id=rng.integers(0, 3_000, len(train)).astype(str))
va_a = val.assign(author_id=rng.integers(0, 3_000, len(val)).astype(str))

means = tr_a.groupby("author_id")[TARGET].mean()
naive_tr = tr_a.author_id.map(means).to_frame()
naive_va = va_a.author_id.map(means).fillna(tr_a[TARGET].mean()).to_frame()
naive = LogisticRegression().fit(naive_tr, tr_a[TARGET])
print(f"naive target encoding:        "
      f"train AUC={roc_auc_score(tr_a[TARGET], naive.predict_proba(naive_tr)[:, 1]):.3f}"
      f"  val AUC={roc_auc_score(va_a[TARGET], naive.predict_proba(naive_va)[:, 1]):.3f}")

te = TargetEncoder(cv=StratifiedKFold(5, shuffle=True, random_state=0))
te_tr = te.fit_transform(tr_a[["author_id"]], tr_a[TARGET])  # cross-fitted
te_va = te.transform(va_a[["author_id"]])
cross = LogisticRegression().fit(te_tr, tr_a[TARGET])
print(f"cross-fitted (TargetEncoder): "
      f"train AUC={roc_auc_score(tr_a[TARGET], cross.predict_proba(te_tr)[:, 1]):.3f}"
      f"  val AUC={roc_auc_score(va_a[TARGET], cross.predict_proba(te_va)[:, 1]):.3f}")

# %% [markdown]
# ## Step 4 — Skew and missingness

# %%
for col in ["lines_added", "lines_deleted", "author_tenure_days"]:
    print(f"{col:<20} skew raw={train[col].skew():6.2f}   "
          f"skew log1p={np.log1p(train[col]).skew():5.2f}")
missing = train.cache_hit.isna()
print(f"cache_hit missing: {missing.mean():.1%} of runs; failure rate when missing="
      f"{train.loc[missing, TARGET].mean():.3f}, "
      f"when present={train.loc[~missing, TARGET].mean():.3f}")

# %% [markdown]
# ## Step 5 — Engineered features, one at a time (validation ROC-AUC)

# %%
eng_tr, eng_va = add_features(train), add_features(val)
for extra in ([], ["log_churn", "log_files_changed", "log_tenure"], ["big_change_no_tests"],
              ["windows_rust_or_java"], ["off_hours", "is_friday"]):
    m = make_logreg(NUMERIC_FEATURES + extra, CATEGORICAL_FEATURES).fit(eng_tr, eng_tr[TARGET])
    print(f"+ {', '.join(extra) or '(nothing)':<46} val ROC-AUC="
          f"{roc_auc_score(eng_va[TARGET], m.predict_proba(eng_va)[:, 1]):.3f}")

# %% [markdown]
# ## Step 6 — The Pipeline is the artifact
#
# One object: raw run record in, probability out. Save it, load it, score a single run.

# %%
pipe = build_pipeline("logreg", engineered=True).fit(train, train[TARGET])
print(pipe)
path = OUT / "day015_pipeline.joblib"
joblib.dump(pipe, path)
loaded = joblib.load(path)
incoming = pd.DataFrame([{
    "repo": "svc-payments-v2",  # a repo the model has never seen
    "language": "rust", "runner_os": "windows", "branch_type": "feature",
    "lines_added": 900, "lines_deleted": 300, "files_changed": 14, "tests_changed": 0,
    "dependency_update": 0, "author_tenure_days": 40, "author_recent_failures": 3,
    "hour_of_day": 23, "day_of_week": 4, "repo_flaky_tests": 2, "cache_hit": np.nan,
}])
print(f"risk for the incoming run: {loaded.predict_proba(incoming)[0, 1]:.2f}")

# %% [markdown]
# ## Step 7 — Week project: select on validation, report on test

# %%
result = run_project(df, out_dir=OUT)
print(result["markdown"])
print(f"winner: {result['winner']} at threshold {result['threshold']:.2f}")
