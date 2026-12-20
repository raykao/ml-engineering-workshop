# %% [markdown]
# # Day 55 — Responsible ML: fairness, explainability (SHAP), governance
#
# The CI-failure model has no legally protected attribute, so this lab uses a *stand-in*:
# **newcomers** (author tenure under 90 days) vs **established** authors. The mechanics are the
# same as for any real protected group; the stakes are not, and the session says so.
#
# 1. group metrics and their uncertainty
# 2. calibration within groups
# 3. "fairness through unawareness": drop the feature, does the gap close?
# 4. a mitigation (per-group thresholds) and what it costs
# 5. SHAP: global and local explanations, additivity check, correlated-feature caveat

# %%
import numpy as np
import pandas as pd
import shap
from scipy import stats

from labs.week_09.servable import build_sklearn, get_splits
from labs.week_11.evalkit import auc
from labs.week_11.fairness import (
    apply_thresholds,
    bootstrap_gaps,
    calibration_by_group,
    equal_opportunity_thresholds,
    group_rates,
    rates_from_decisions,
)

pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:.3f}")

splits = get_splits()
y = splits.y_test
raw = splits.test_raw.reset_index(drop=True)
group = np.where(raw["author_tenure_days"] < 90, "newcomer", "established")
THRESHOLD = 0.2
logreg = build_sklearn("logreg").fit(splits.X_train, splits.y_train)
hgb = build_sklearn("hgb").fit(splits.X_train, splits.y_train)
p_lr = logreg.predict_proba(splits.X_test)[:, 1]
p_hgb = hgb.predict_proba(splits.X_test)[:, 1]
print(f"test rows {len(y)}; newcomers {np.mean(group == 'newcomer'):.3f} of rows")

# %% [markdown]
# ## 1. Group metrics at the production threshold

# %%
for name, p in (("logreg", p_lr), ("hgb", p_hgb)):
    print(f"\n{name} @ {THRESHOLD}")
    print(group_rates(y, p, group, THRESHOLD))
    ci = bootstrap_gaps(y, p, group, THRESHOLD, reference="established", other="newcomer")
    for k, (point, lo, hi) in ci.items():
        print(f"  {k:<24} {point:+.3f}  [{lo:+.3f}, {hi:+.3f}]")

# %% [markdown]
# ## 2. Calibration within groups

# %%
print("\nlogreg calibration by group")
print(calibration_by_group(y, p_lr, group))

# %% [markdown]
# ## 3. Fairness through unawareness: remove tenure (and its close relative, recent failures)

# %%
drop_sets = {"without author_tenure_days": ["author_tenure_days"],
             "without tenure + recent failures": ["author_tenure_days", "author_recent_failures"]}  # fmt: skip
print("\ncorrelation of tenure with other inputs (Spearman):")
for col in ("author_recent_failures", "lines_added", "tests_changed"):
    print(
        f"  tenure vs {col}: {stats.spearmanr(raw['author_tenure_days'], raw[col]).statistic:+.3f}"
    )

for label, cols in drop_sets.items():
    X_tr, X_te = splits.X_train.copy(), splits.X_test.copy()
    for c in cols:
        X_tr[c], X_te[c] = 0, 0  # constant column: the model can no longer use it
    p = build_sklearn("logreg").fit(X_tr, splits.y_train).predict_proba(X_te)[:, 1]
    rates = group_rates(y, p, group, THRESHOLD)
    print(f"\n{label}: AUC {auc(y, p):.4f}")
    print(rates[["selection_rate", "tpr", "fpr"]])

# %% [markdown]
# ## 4. Mitigation: per-group thresholds for equal opportunity (equal TPR)

# %%
target = rates_from_decisions(y, p_lr >= THRESHOLD, np.full(len(y), "all")).loc["all", "tpr"]
thresholds = equal_opportunity_thresholds(y, p_lr, group, target_tpr=target)
print(f"\ntarget TPR (overall at {THRESHOLD}): {target:.3f}")
print("per-group thresholds:", {str(k): round(v, 3) for k, v in thresholds.items()})
before = rates_from_decisions(y, p_lr >= THRESHOLD, group)
after = rates_from_decisions(y, apply_thresholds(p_lr, group, thresholds), group)
print("\nsingle threshold:")
print(before[["selection_rate", "tpr", "fpr", "precision"]])
print("per-group thresholds:")
print(after[["selection_rate", "tpr", "fpr", "precision"]])
overall_before = rates_from_decisions(y, p_lr >= THRESHOLD, np.full(len(y), "all"))
overall_after = rates_from_decisions(
    y, apply_thresholds(p_lr, group, thresholds), np.full(len(y), "all")
)
print(
    f"overall precision {overall_before.precision.iloc[0]:.3f} -> {overall_after.precision.iloc[0]:.3f}; "
    f"overall selection rate {overall_before.selection_rate.iloc[0]:.3f} -> {overall_after.selection_rate.iloc[0]:.3f}"
)

# %% [markdown]
# ## 5. SHAP

# %%
pre = logreg[:-1]
names = list(pre.get_feature_names_out())
background = pre.transform(splits.X_train.sample(100, random_state=0))
Xt = pre.transform(splits.X_test)
lin = shap.LinearExplainer(logreg[-1], background)
sv_lin = lin.shap_values(Xt)
margin = logreg[-1].decision_function(Xt)
print(
    "\nlinear SHAP additivity: max |sum(shap) + base - logit| =",
    float(np.abs(sv_lin.sum(1) + lin.expected_value - margin).max()),
)

pre_h = hgb[:-1]
names_h = list(pre_h.get_feature_names_out())
tree = shap.TreeExplainer(hgb[-1])
sv_tree = tree.shap_values(pre_h.transform(splits.X_test.head(2000)))
margin_h = hgb[-1].decision_function(pre_h.transform(splits.X_test.head(2000)))
print(
    "tree SHAP additivity   : max |sum(shap) + base - logit| =",
    float(np.abs(sv_tree.sum(1) + np.ravel(tree.expected_value)[0] - margin_h).max()),
)


def top(sv, feature_names, k=10):
    return pd.Series(np.abs(sv).mean(0), index=feature_names).sort_values(ascending=False).head(k)


print("\nglobal importance, mean |SHAP| in log-odds (logreg)")
print(top(sv_lin, names).to_string())
print("\nglobal importance, mean |SHAP| in log-odds (hgb)")
print(top(sv_tree, names_h).to_string())

shared = sorted(set(names) & set(names_h))
imp_lr = pd.Series(np.abs(sv_lin).mean(0), index=names)[shared]
imp_h = pd.Series(np.abs(sv_tree).mean(0), index=names_h)[shared]
print(
    f"\nrank agreement between the two models' importances (Spearman): {stats.spearmanr(imp_lr, imp_h).statistic:.3f}"
)

riskiest = int(np.argmax(p_lr))
contrib = pd.Series(sv_lin[riskiest], index=names).sort_values(key=np.abs, ascending=False).head(6)
print(
    f"\nlocal explanation: highest-risk test run (score {p_lr[riskiest]:.3f}, base logit {lin.expected_value:.2f})"
)
print(contrib.to_string())

lines_cols = [i for i, n in enumerate(names) if n in ("num__lines_added", "num__log_churn")]
print(
    "\ncorrelated inputs share credit:",
    {names[i]: round(float(np.abs(sv_lin[:, i]).mean()), 3) for i in lines_cols},
)
