# %% [markdown]
# # Day 11 — The supervised learning workflow
#
# Reference solution for the Day 11 lab. Run it top to bottom:
#
#     uv run python labs/week_03/day_011_supervised_workflow.py
#
# or cell by cell in VS Code / Jupyter. Figures go to `labs/week_03/output/`.
#
# The story: frame the Build Failure Predictor, split the data, build baselines, train a
# logistic regression, get a "too good to be true" score, find the leak, fix it.

# %%
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import (
    CATEGORICAL_FEATURES,
    ID_COLUMNS,
    LEAKY_COLUMNS,
    NUMERIC_FEATURES,
    TARGET,
)
from labs.week_03.leakage import (
    count_overlap,
    flag_suspicious_features,
    is_time_ordered,
    single_feature_auc,
)
from labs.week_03.workflow import make_logreg, three_way_split

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# %% [markdown]
# ## Step 1 — Load the data and frame the problem
#
# *Predict*: will this workflow run fail? *When*: at the moment the run is queued, before any
# job starts. *Who acts*: the CI platform. *Action*: route risky runs to the full test matrix
# first / bigger runners / ping a reviewer.

# %%
df = load_ci_runs()
print(f"rows={len(df):,}  columns={df.shape[1]}  failure rate={df[TARGET].mean():.1%}")
print("ID columns:", ID_COLUMNS)
print("Leaky columns (known only after the run):", LEAKY_COLUMNS)
print("Features available at queue time:", len(CATEGORICAL_FEATURES + NUMERIC_FEATURES))

# %% [markdown]
# ## Step 2 — Split into train / validation / test (60 / 20 / 20, stratified)

# %%
train, val, test = three_way_split(df, seed=42)
for name, part in [("train", train), ("val", val), ("test", test)]:
    print(f"{name:<5} rows={len(part):>6,}  failure rate={part[TARGET].mean():.3f}")

y_train, y_val, y_test = train[TARGET], val[TARGET], test[TARGET]

# %% [markdown]
# ## Step 3 — Baselines: the numbers any model must beat

# %%
majority = DummyClassifier(strategy="most_frequent").fit(train[NUMERIC_FEATURES], y_train)
maj_pred = majority.predict(val[NUMERIC_FEATURES])
maj_score = majority.predict_proba(val[NUMERIC_FEATURES])[:, 1]
print(f"majority class   accuracy={accuracy_score(y_val, maj_pred):.3f}  "
      f"ROC-AUC={roc_auc_score(y_val, maj_score):.3f}")


def heuristic_risk(frame):
    """A rule a platform team might write without ML: recent failures and dependency bumps."""
    return frame["author_recent_failures"] + 2 * frame["dependency_update"]


rule_score = heuristic_risk(val)
rule_pred = (rule_score >= 2).astype(int)
print(f"heuristic rule   accuracy={accuracy_score(y_val, rule_pred):.3f}  "
      f"ROC-AUC={roc_auc_score(y_val, rule_score):.3f}")

# %% [markdown]
# ## Step 4 — The scikit-learn fit / predict API
#
# Every estimator has the same shape: `fit(X, y)` learns parameters from training data;
# `predict(X)` returns hard labels; `predict_proba(X)` returns probabilities.

# %%
X_cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES
model = make_logreg(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
model.fit(train[X_cols], y_train)
val_proba = model.predict_proba(val[X_cols])[:, 1]
val_pred = model.predict(val[X_cols])
print(f"logistic (honest) accuracy={accuracy_score(y_val, val_pred):.3f}  "
      f"ROC-AUC={roc_auc_score(y_val, val_proba):.3f}")
print("first five probabilities:", np.round(val_proba[:5], 3))

# %% [markdown]
# ## Step 5 — Add one more column... and fall into the trap

# %%
leaky_cols = X_cols + ["build_duration_sec"]
leaky = make_logreg(NUMERIC_FEATURES + ["build_duration_sec"], CATEGORICAL_FEATURES)
leaky.fit(train[leaky_cols], y_train)
leaky_proba = leaky.predict_proba(val[leaky_cols])[:, 1]
print(f"logistic (+duration) accuracy={accuracy_score(y_val, leaky.predict(val[leaky_cols])):.3f}"
      f"  ROC-AUC={roc_auc_score(y_val, leaky_proba):.3f}   <-- whoa")

# %% [markdown]
# ## Step 6 — Investigate: too good to be true is usually not true
#
# Three lenses: the model's coefficients, a single-feature screen, and a plot.

# %%
coef_names = leaky.named_steps["pre"].get_feature_names_out()
coefs = leaky.named_steps["model"].coef_[0]
top = np.argsort(-np.abs(coefs))[:5]
print("largest coefficients (standardized features):")
for i in top:
    print(f"  {coef_names[i]:<32} {coefs[i]:+.2f}")

candidate_cols = [c for c in df.columns if c != TARGET]
screen = single_feature_auc(train[candidate_cols], y_train)
print("\nsingle-feature AUC screen (top 6):")
print(screen.head(6).round(3).to_string(index=False))
print("\nflagged:", flag_suspicious_features(train[candidate_cols], y_train, threshold=0.8))

fig, ax = plt.subplots(figsize=(7, 4))
for label, colour in [(0, "tab:blue"), (1, "tab:red")]:
    ax.hist(train.loc[y_train == label, "build_duration_sec"], bins=60, alpha=0.6,
            color=colour, label=f"failed={label}")
ax.set_xlabel("build_duration_sec")
ax.set_ylabel("runs")
ax.set_title("Failed runs stop early: duration is an outcome, not a cause")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day011_duration_by_label.png", dpi=120)
plt.close(fig)
print(f"saved {OUT / 'day011_duration_by_label.png'}")

# %% [markdown]
# ## Step 7 — Check the other kinds of leakage
#
# * Train-test contamination: the same run in two splits?
# * Temporal leakage: does training data come from the future relative to test data?

# %%
print("run_id overlap train/test:", count_overlap(train, test, ["run_id"]))
print("exact duplicate feature rows train/test:", count_overlap(train, test, X_cols))
print("random split is time-ordered?", is_time_ordered(train["timestamp"], test["timestamp"]))

# %% [markdown]
# ## Step 8 — Preprocessing leakage on pure noise
#
# 1,000 rows, 5,000 random features, random labels. Nothing to learn, so an honest pipeline
# should score ~0.5 AUC. Select the "best" 20 features using *all* rows first, then
# cross-validate, and watch noise look like signal.

# %%
rng = np.random.default_rng(0)
X_noise = rng.normal(size=(1_000, 5_000))
y_noise = rng.integers(0, 2, size=1_000)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

selected = SelectKBest(f_classif, k=20).fit(X_noise, y_noise).transform(X_noise)
wrong = cross_val_score(LogisticRegression(max_iter=1000), selected, y_noise,
                        cv=cv, scoring="roc_auc")
right_pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
right = cross_val_score(right_pipe, X_noise, y_noise, cv=cv, scoring="roc_auc")
print(f"select-then-split (leaky):  ROC-AUC={wrong.mean():.3f}")
print(f"select-inside-pipeline:     ROC-AUC={right.mean():.3f}")

# %% [markdown]
# ## Step 9 — Open the test set exactly once

# %%
test_proba = model.predict_proba(test[X_cols])[:, 1]
print(f"FINAL honest model on test: ROC-AUC={roc_auc_score(y_test, test_proba):.3f}  "
      f"accuracy={accuracy_score(y_test, model.predict(test[X_cols])):.3f}")
