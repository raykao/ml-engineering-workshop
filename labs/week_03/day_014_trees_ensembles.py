# %% [markdown]
# # Day 14 — Trees and ensembles
#
# Reference solution for the Day 14 lab:
#
#     uv run python labs/week_03/day_014_trees_ensembles.py
#
# Single tree -> random forest -> gradient boosting (by hand, then HistGradientBoosting and
# XGBoost with early stopping) -> random hyperparameter search -> permutation importance ->
# an honest comparison with logistic regression.

# %%
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text
from xgboost import XGBClassifier

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from labs.week_03.workflow import make_logreg, three_way_split

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
X_COLS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

df = load_ci_runs()
train, val, test = three_way_split(df, seed=42)
y_train, y_val, y_test = train[TARGET], val[TARGET], test[TARGET]

# Trees split on thresholds, so they don't need scaling. Encode categoricals as integers and
# pass numerics through; tree models in scikit-learn and XGBoost handle NaN natively.
encoder = ColumnTransformer(
    [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
      CATEGORICAL_FEATURES)],
    remainder="passthrough",
    verbose_feature_names_out=False,
).set_output(transform="pandas")
Xtr = encoder.fit_transform(train[X_COLS])
Xva = encoder.transform(val[X_COLS])
Xte = encoder.transform(test[X_COLS])
IS_CAT = [c in CATEGORICAL_FEATURES for c in Xtr.columns]
results = {}


def auc(model, X=Xva, y=y_val):
    return roc_auc_score(y, model.predict_proba(X)[:, 1])


# %% [markdown]
# ## Step 1 — One decision tree, and Gini impurity by hand

# %%
def gini(y):
    p = np.mean(y)
    return 1 - p**2 - (1 - p) ** 2


stump = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xtr, y_train)
print(export_text(stump, feature_names=list(Xtr.columns), decimals=1, show_weights=False))

root_feat = Xtr.columns[stump.tree_.feature[0]]
root_thr = stump.tree_.threshold[0]
left = Xtr[root_feat] <= root_thr
weighted = left.mean() * gini(y_train[left]) + (1 - left.mean()) * gini(y_train[~left])
print(f"root split: {root_feat} <= {root_thr:.1f}")
print(f"Gini before split {gini(y_train):.4f} -> weighted Gini after {weighted:.4f}")
results["tree depth=3"] = auc(stump)

deep = DecisionTreeClassifier(random_state=0).fit(Xtr, y_train)
print(f"unlimited tree: depth={deep.get_depth()} leaves={deep.get_n_leaves():,}  "
      f"train AUC={auc(deep, Xtr, y_train):.3f}  val AUC={auc(deep):.3f}")
results["tree unlimited"] = auc(deep)
results["tree depth=6"] = auc(DecisionTreeClassifier(max_depth=6, random_state=0)
                               .fit(Xtr, y_train))

# %% [markdown]
# ## Step 2 — Bagging: a random forest averages many decorrelated deep trees

# %%
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1,
                            random_state=0).fit(Xtr, y_train)
results["random forest"] = auc(rf)
print(f"random forest: train AUC={auc(rf, Xtr, y_train):.3f}  val AUC={auc(rf):.3f}")

# %% [markdown]
# ## Step 3 — Boosting by hand: each tree fits the residuals of the ensemble so far
#
# For log loss, the "residual" (negative gradient) is simply `y - p`.

# %%
lr_rate, raw_tr, raw_va = 0.1, np.zeros(len(Xtr)), np.zeros(len(Xva))
raw_tr += np.log(y_train.mean() / (1 - y_train.mean()))  # start from the base rate's log-odds
raw_va += raw_tr[0]
Xtr_f, Xva_f = Xtr.fillna(-1), Xva.fillna(-1)
print("round  train AUC  val AUC")
for r in range(1, 201):
    p_tr = 1 / (1 + np.exp(-raw_tr))
    step = DecisionTreeRegressor(max_depth=3, random_state=0).fit(Xtr_f, y_train - p_tr)
    raw_tr += lr_rate * step.predict(Xtr_f)
    raw_va += lr_rate * step.predict(Xva_f)
    if r in (1, 10, 50, 100, 200):
        print(f"{r:>5}  {roc_auc_score(y_train, raw_tr):9.3f}  {roc_auc_score(y_val, raw_va):7.3f}")
results["boosting by hand (200 rounds)"] = roc_auc_score(y_val, raw_va)

# %% [markdown]
# ## Step 4 — Real gradient boosting: HistGradientBoosting and XGBoost with early stopping
#
# Early stopping needs its own held-out slice. Carve it out of *train* so validation stays a
# clean model-selection set.

# %%
hgb = HistGradientBoostingClassifier(categorical_features=IS_CAT, random_state=0)
hgb.fit(Xtr, y_train)
results["HistGradientBoosting (defaults)"] = auc(hgb)
print(f"HGB defaults: iterations used={hgb.n_iter_}  val AUC={auc(hgb):.3f}")

X_fit, X_stop, y_fit, y_stop = train_test_split(Xtr, y_train, test_size=0.15,
                                                stratify=y_train, random_state=0)
xgb = XGBClassifier(n_estimators=2_000, learning_rate=0.03, max_depth=3, subsample=0.8,
                    colsample_bytree=0.8, eval_metric="logloss", early_stopping_rounds=100,
                    tree_method="hist", n_jobs=4, random_state=0)
xgb.fit(X_fit, y_fit, eval_set=[(X_fit, y_fit), (X_stop, y_stop)], verbose=False)
results["XGBoost (early stopping)"] = auc(xgb)
print(f"XGBoost: best iteration={xgb.best_iteration} of 2000  val AUC={auc(xgb):.3f}")

hist = xgb.evals_result()
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(hist["validation_0"]["logloss"], label="training (fit) loss")
ax.plot(hist["validation_1"]["logloss"], label="early-stopping set loss")
ax.axvline(xgb.best_iteration, color="r", ls="--", label="best iteration")
ax.set_xlabel("boosting round")
ax.set_ylabel("log loss")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day014_xgb_early_stopping.png", dpi=110)
plt.close(fig)

# %% [markdown]
# ## Step 5 — Random hyperparameter search (cross-validated, on train only)

# %%
space = {
    "learning_rate": loguniform(0.01, 0.3),
    "max_leaf_nodes": randint(4, 64),
    "min_samples_leaf": randint(10, 300),
    "l2_regularization": loguniform(1e-3, 10),
    "max_iter": randint(100, 600),
}
search = RandomizedSearchCV(
    HistGradientBoostingClassifier(categorical_features=IS_CAT, early_stopping=False,
                                   random_state=0),
    space, n_iter=25, scoring="roc_auc", n_jobs=-1, random_state=0,
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=0),
)
search.fit(Xtr, y_train)
best = search.best_params_
print("best params:", {k: round(float(v), 4) if isinstance(v, float) else int(v)
                      for k, v in best.items()})
print(f"best CV AUC (on train folds): {search.best_score_:.3f}")
results["HistGradientBoosting (tuned)"] = auc(search.best_estimator_)
cv_table = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
print(cv_table[["mean_test_score", "std_test_score", "param_learning_rate",
                "param_max_leaf_nodes", "param_max_iter"]].head(5).round(3).to_string(index=False))

# %% [markdown]
# ## Step 6 — Feature importance: impurity vs permutation
#
# Add a pure-noise, high-cardinality column and see which importance method gets fooled.

# %%
rng = np.random.default_rng(0)
Xtr_n = Xtr.assign(random_noise=rng.random(len(Xtr)))
Xva_n = Xva.assign(random_noise=rng.random(len(Xva)))
rf_n = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                              random_state=0).fit(Xtr_n, y_train)
impurity = pd.Series(rf_n.feature_importances_, index=Xtr_n.columns)
perm = permutation_importance(rf_n, Xva_n, y_val, scoring="roc_auc", n_repeats=5,
                              random_state=0, n_jobs=-1)
perm_s = pd.Series(perm.importances_mean, index=Xtr_n.columns)
imp = pd.DataFrame({"impurity": impurity, "impurity_rank": impurity.rank(ascending=False),
                    "permutation": perm_s, "perm_rank": perm_s.rank(ascending=False)})
print(imp.sort_values("impurity", ascending=False).round(4).head(8).to_string())

tuned = search.best_estimator_
perm_best = permutation_importance(tuned, Xva, y_val, scoring="roc_auc", n_repeats=10,
                                   random_state=0, n_jobs=-1)
order = np.argsort(perm_best.importances_mean)
fig, ax = plt.subplots(figsize=(7, 5))
ax.boxplot(perm_best.importances[order].T, orientation="horizontal",
           tick_labels=Xva.columns[order])
ax.axvline(0, color="k", ls=":")
ax.set_xlabel("drop in validation ROC-AUC when shuffled")
ax.set_title("Permutation importance (tuned HistGradientBoosting)")
fig.tight_layout()
fig.savefig(OUT / "day014_permutation_importance.png", dpi=110)
plt.close(fig)
print("top permutation features (tuned HGB):",
      list(Xva.columns[order[::-1][:5]]))

# %% [markdown]
# ## Step 7 — The honest comparison with logistic regression

# %%
lr = make_logreg(NUMERIC_FEATURES, CATEGORICAL_FEATURES).fit(train[X_COLS], y_train)
results["logistic regression"] = auc(lr, val[X_COLS])
print("\nvalidation ROC-AUC, best first")
for name, score in sorted(results.items(), key=lambda kv: -kv[1]):
    print(f"  {name:<34} {score:.3f}")

# Paired bootstrap on the *test* set: is the tuned booster really better than LR?
p_lr = lr.predict_proba(test[X_COLS])[:, 1]
p_gb = tuned.predict_proba(Xte)[:, 1]
idx_rng = np.random.default_rng(0)
diffs = []
y_arr = y_test.to_numpy()
for _ in range(1_000):
    i = idx_rng.integers(0, len(y_arr), len(y_arr))
    diffs.append(roc_auc_score(y_arr[i], p_gb[i]) - roc_auc_score(y_arr[i], p_lr[i]))
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"\nTEST  logistic={roc_auc_score(y_test, p_lr):.3f}  "
      f"tuned HGB={roc_auc_score(y_test, p_gb):.3f}"
      f"  difference (HGB - LR) 95% CI [{lo:+.3f}, {hi:+.3f}]")
