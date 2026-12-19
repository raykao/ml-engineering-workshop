# %% [markdown]
# # Day 13 — Generalization and overfitting
#
# Reference solution for the Day 13 lab:
#
#     uv run python labs/week_03/day_013_overfitting.py
#
# Part A: a polynomial regression toy where you can *see* under- and overfitting.
# Part B: the CI data — cross-validation, validation curves (regularization strength and tree
# depth), L1 sparsity, learning curves, and nested cross-validation.

# %%
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    StratifiedKFold,
    cross_val_score,
    learning_curve,
    validation_curve,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OrdinalEncoder, PolynomialFeatures
from sklearn.tree import DecisionTreeClassifier

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from labs.week_03.workflow import make_logreg, three_way_split

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# %% [markdown]
# ## Part A — Polynomial regression: under- and overfitting you can see
#
# The truth is one period of a sine wave plus noise (standard deviation 0.3). We get just 15
# noisy training points and fit polynomials of increasing degree.

# %%
rng = np.random.default_rng(0)


def truth(x):
    return np.sin(np.pi * x)


def sample(n):
    x = rng.uniform(-1, 1, n)
    return x.reshape(-1, 1), truth(x) + rng.normal(0, 0.3, n)


X_small, y_small = sample(15)
X_big, y_big = sample(5_000)  # a large held-out set approximates "true" generalization error


def poly(degree, alpha=None):
    reg = LinearRegression() if alpha is None else Ridge(alpha=alpha)
    return make_pipeline(PolynomialFeatures(degree, include_bias=False), reg)


print("degree  train RMSE  validation RMSE")
rows = []
for degree in range(1, 13):
    m = poly(degree).fit(X_small, y_small)
    tr = root_mean_squared_error(y_small, m.predict(X_small))
    va = root_mean_squared_error(y_big, m.predict(X_big))
    rows.append((degree, tr, va))
    if degree in (1, 3, 6, 9, 12):
        print(f"{degree:>6}  {tr:10.3f}  {va:15.3f}")
print("noise floor (irreducible error): 0.300")

grid = np.linspace(-1, 1, 400).reshape(-1, 1)
fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
for ax, (title, m) in zip(axes, [
    ("degree 1: underfit (high bias)", poly(1)),
    ("degree 3: about right", poly(3)),
    ("degree 12: overfit (high variance)", poly(12)),
    ("degree 12 + ridge alpha=0.01", poly(12, alpha=0.01)),
]):
    m.fit(X_small, y_small)
    ax.scatter(X_small, y_small, s=15, color="k", label="training points")
    ax.plot(grid, truth(grid), "g--", label="truth")
    ax.plot(grid, m.predict(grid), "r", label="model")
    ax.set_ylim(-2.5, 2.5)
    ax.set_title(title)
axes[0].legend(loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "day013_polynomial_fits.png", dpi=110)
plt.close(fig)

curve = pd.DataFrame(rows, columns=["degree", "train_rmse", "val_rmse"])
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(curve.degree, curve.train_rmse, "o-", label="training error")
ax.plot(curve.degree, curve.val_rmse, "o-", label="validation error")
ax.axhline(0.3, color="grey", ls=":", label="noise floor")
ax.set_yscale("log")
ax.set_xlabel("polynomial degree (model capacity)")
ax.set_ylabel("RMSE (log scale)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day013_capacity_curve.png", dpi=110)
plt.close(fig)

# %% [markdown]
# Regularization: keep degree 12, but penalize large weights with ridge (L2).

# %%
print("\nridge alpha  train RMSE  validation RMSE   (degree 12)")
for alpha in [1e-8, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10]:
    m = poly(12, alpha=alpha).fit(X_small, y_small)
    print(f"{alpha:>11g}  {root_mean_squared_error(y_small, m.predict(X_small)):10.3f}  "
          f"{root_mean_squared_error(y_big, m.predict(X_big)):15.3f}")

# %% [markdown]
# ## Part B — The CI data
#
# Hold the test set out and do all model selection with cross-validation on the remaining 80%
# ("development" data = train + validation from Day 11).

# %%
df = load_ci_runs()
train, val, test = three_way_split(df, seed=42)
dev = pd.concat([train, val])
X_cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES
X_dev, y_dev = dev[X_cols], dev[TARGET]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

# %% [markdown]
# ### Cross-validation: a mean *and* a spread

# %%
lr = make_logreg(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
for name, splitter in [("KFold", KFold(5, shuffle=True, random_state=0)), ("StratifiedKFold", cv)]:
    scores = cross_val_score(lr, X_dev, y_dev, cv=splitter, scoring="roc_auc")
    print(f"{name:<16} fold ROC-AUCs={np.round(scores, 3)}  mean={scores.mean():.3f} "
          f"± {scores.std():.3f}")

# %% [markdown]
# ### Validation curve 1: logistic regression regularization strength (alpha = 1/C)

# %%
alphas = np.logspace(-2, 5, 8)
tr_s, va_s = validation_curve(lr, X_dev, y_dev, param_name="model__alpha", param_range=alphas,
                              cv=cv, scoring="roc_auc", n_jobs=-1)
print("\nalpha      (C=1/alpha)  train AUC  CV AUC")
for a, t, v in zip(alphas, tr_s.mean(1), va_s.mean(1)):
    print(f"{a:>9g}  {1 / a:>11g}  {t:9.3f}  {v:6.3f}")


def plot_validation_curve(x, train_scores, val_scores, xlabel, path, log=False):
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, s in [("training", train_scores), ("cross-validation", val_scores)]:
        mean, std = s.mean(1), s.std(1)
        ax.plot(x, mean, "o-", label=label)
        ax.fill_between(x, mean - std, mean + std, alpha=0.2)
    if log:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("ROC-AUC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


plot_validation_curve(alphas, tr_s, va_s, "alpha (regularization strength, log scale)",
                      OUT / "day013_validation_curve_alpha.png", log=True)

# %% [markdown]
# ### L1 (lasso-style) regularization zeroes out coefficients

# %%
n_coefs = lr.fit(X_dev, y_dev).named_steps["model"].coef_.size
print(f"\nL1 alpha  non-zero coefficients (of {n_coefs})  CV AUC")
for a in [1, 30, 100, 300, 1000]:
    l1 = make_logreg(NUMERIC_FEATURES, CATEGORICAL_FEATURES, alpha=a, l1_ratio=1.0)
    auc = cross_val_score(l1, X_dev, y_dev, cv=cv, scoring="roc_auc").mean()
    nonzero = int((l1.fit(X_dev, y_dev).named_steps["model"].coef_ != 0).sum())
    print(f"{a:>8g}  {nonzero:>29}  {auc:.3f}")

# %% [markdown]
# ### Validation curve 2: decision-tree depth (a model that *can* overfit badly)
#
# Trees don't need scaling; ordinal-encode the categoricals and pass numerics through (the
# missing `cache_hit` values are handled natively by scikit-learn trees).

# %%
tree_pre = ColumnTransformer([
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
     CATEGORICAL_FEATURES),
], remainder="passthrough")
tree = Pipeline([("pre", tree_pre), ("model", DecisionTreeClassifier(random_state=0))])
depths = np.arange(1, 21)
tr_d, va_d = validation_curve(tree, X_dev, y_dev, param_name="model__max_depth",
                              param_range=depths, cv=cv, scoring="roc_auc", n_jobs=-1)
print("\ndepth  train AUC  CV AUC")
for d, t, v in zip(depths, tr_d.mean(1), va_d.mean(1)):
    if d in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20):
        print(f"{d:>5}  {t:9.3f}  {v:6.3f}")
best_depth = int(depths[va_d.mean(1).argmax()])
print(f"best depth by CV: {best_depth}")
plot_validation_curve(depths, tr_d, va_d, "max_depth (model capacity)",
                      OUT / "day013_validation_curve_depth.png")

# %% [markdown]
# ### Learning curves: would more data help?

# %%
sizes = np.linspace(0.05, 1.0, 8)
fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
print("\nlearning curves (train AUC / CV AUC) at smallest and largest training size")
for ax, (name, est) in zip(axes, [
    ("logistic regression", lr),
    (f"tree depth={best_depth}", tree.set_params(model__max_depth=best_depth)),
    ("tree depth=20", Pipeline([("pre", tree_pre),
                                ("model", DecisionTreeClassifier(max_depth=20, random_state=0))])),
]):
    n, tr_l, va_l = learning_curve(est, X_dev, y_dev, train_sizes=sizes, cv=cv,
                                   scoring="roc_auc", n_jobs=-1)
    print(f"  {name:<20} n={n[0]:>5}: {tr_l[0].mean():.3f} / {va_l[0].mean():.3f}   "
          f"n={n[-1]:>5}: {tr_l[-1].mean():.3f} / {va_l[-1].mean():.3f}")
    for label, s in [("training", tr_l), ("cross-validation", va_l)]:
        ax.plot(n, s.mean(1), "o-", label=label)
        ax.fill_between(n, s.mean(1) - s.std(1), s.mean(1) + s.std(1), alpha=0.2)
    ax.set_title(name)
    ax.set_xlabel("training examples")
axes[0].set_ylabel("ROC-AUC")
axes[0].legend()
fig.tight_layout()
fig.savefig(OUT / "day013_learning_curves.png", dpi=110)
plt.close(fig)

# %% [markdown]
# ### Nested cross-validation: an honest estimate of "tune, then evaluate"

# %%
inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=1)
search = GridSearchCV(Pipeline([("pre", tree_pre),
                                ("model", DecisionTreeClassifier(random_state=0))]),
                      {"model__max_depth": [2, 3, 4, 5, 6, 8]}, cv=inner, scoring="roc_auc")
search.fit(X_dev, y_dev)
nested = cross_val_score(search, X_dev, y_dev, cv=cv, scoring="roc_auc")
print(f"\nbest inner-CV score (optimistic): {search.best_score_:.3f} "
      f"with {search.best_params_}")
print(f"nested CV estimate (honest):       {nested.mean():.3f} ± {nested.std():.3f}")
