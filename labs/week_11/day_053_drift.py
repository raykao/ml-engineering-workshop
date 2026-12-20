# %% [markdown]
# # Day 53 — Drift and monitoring: data drift vs concept drift, PSI and KS tests, Evidently
#
# 1. PSI and KS per feature: `load_ci_runs()` (reference) vs `load_ci_runs(drifted=True)` (current)
# 2. the control: how much "drift" do you see between two halves of *unchanged* data?
# 3. sample size: why a p-value is not a drift alarm, and how noisy PSI is on small windows
# 4. multiple testing: how many false alarms do 15 features give you?
# 5. data drift without concept drift, and concept drift without data drift (injected)
# 6. prediction drift: the score distribution as a label-free proxy
#
# Evidently (https://github.com/evidentlyai/evidently) is explained in the session but is NOT
# imported here: it does not yet support pandas 3, which this repository pins.

# %%
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from labs.week_09.features import featurize_frame
from labs.week_09.servable import get_splits, train_sklearn
from labs.week_11.drift import drift_table, ks, psi

pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:.4g}")

reference, current = load_ci_runs(), load_ci_runs(drifted=True)

# %% [markdown]
# ## 1. Per-feature drift: reference vs the drifted year

# %%
table = drift_table(reference, current, NUMERIC_FEATURES, CATEGORICAL_FEATURES)
print(
    table[
        ["feature", "kind", "psi", "verdict", "test", "p_value", "missing_ref", "missing_cur"]
    ].to_string()
)
print("\nverdict counts:", table.verdict.value_counts().to_dict())

# %% [markdown]
# ## 2. Control: first half vs second half of the *unchanged* dataset

# %%
first, second = reference.iloc[:10_000], reference.iloc[10_000:]
control = drift_table(first, second, NUMERIC_FEATURES, CATEGORICAL_FEATURES)
print(control[["feature", "psi", "verdict", "p_value"]].head(6))
print(
    f"\nmax PSI {control.psi.max():.4f}; features with p < 0.05: {int(control.significant.sum())}"
)

# %% [markdown]
# ## 3. Sample size: PSI and KS on windows of n rows from the *same* distribution

# %%
rng = np.random.default_rng(0)
ref_lines = reference["lines_added"].to_numpy()
print("lines_added, reference vs a window drawn from the SAME data (200 draws each)")
print(f"{'n':>7} {'median PSI':>11} {'95th pct PSI':>13} {'P(KS p<0.05)':>13}")
for n in (50, 100, 500, 2000, 10_000):
    psis, pvals = [], []
    for _ in range(200):
        window = rng.choice(ref_lines, size=n, replace=False)
        psis.append(psi(ref_lines, window))
        pvals.append(ks(ref_lines, window)[1])
    print(
        f"{n:>7} {np.median(psis):>11.4f} {np.percentile(psis, 95):>13.4f} {np.mean(np.array(pvals) < 0.05):>13.3f}"
    )

print("\nlines_added, reference vs the DRIFTED data subsampled to n rows (200 draws each)")
drift_lines = current["lines_added"].to_numpy()
print(f"{'n':>7} {'median PSI':>11} {'5th pct PSI':>12} {'P(KS p<0.05)':>13}")
for n in (50, 100, 500, 2000, 10_000):
    psis, pvals = [], []
    for _ in range(200):
        window = rng.choice(drift_lines, size=n, replace=False)
        psis.append(psi(ref_lines, window))
        pvals.append(ks(ref_lines, window)[1])
    print(
        f"{n:>7} {np.median(psis):>11.4f} {np.percentile(psis, 5):>12.4f} {np.mean(np.array(pvals) < 0.05):>13.3f}"
    )

# %% [markdown]
# ## 4. Multiple testing: false alarms across 15 features on unchanged data

# %%
n_features = len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)
alarms = []
for i in range(200):
    a = reference.sample(1000, random_state=i)
    b = reference.drop(a.index).sample(1000, random_state=1000 + i)
    t = drift_table(a, b, NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    alarms.append((int(t.significant.sum()), int((t.psi >= 0.1).sum())))
alarms = np.array(alarms)
print(f"{n_features} features, 200 pairs of 1000-row windows from unchanged data")
print(
    f"mean features with p<0.05: {alarms[:, 0].mean():.2f}  windows with at least one: {np.mean(alarms[:, 0] > 0):.2f}"
)
print(
    f"mean features with PSI>=0.1: {alarms[:, 1].mean():.2f}  windows with at least one: {np.mean(alarms[:, 1] > 0):.2f}"
)

# %% [markdown]
# ## 5. Data drift vs concept drift (the concept drift here is INJECTED)

# %%
splits = get_splits()
model = train_sklearn(splits, "logreg")
test = splits.test_raw.reset_index(drop=True)
y = splits.y_test
score = model.predict_proba(featurize_frame(test))[:, 1]
print(
    f"baseline: AUC {roc_auc_score(y, score):.4f}  mean score {score.mean():.3f}  rate {y.mean():.3f}"
)

# (a) real data drift from the generator: inputs move, the model degrades a little
drift_test = get_splits(drifted=True).test_raw.reset_index(drop=True)
y_drift = get_splits(drifted=True).y_test
score_drift = model.predict_proba(featurize_frame(drift_test))[:, 1]
print(
    f"(a) data drift   : AUC {roc_auc_score(y_drift, score_drift):.4f}  mean score {score_drift.mean():.3f}  rate {y_drift.mean():.3f}"
)

# (b) injected concept drift: identical inputs, but dependency updates now almost never fail
rng = np.random.default_rng(7)
y_concept = y.copy()
dep = test["dependency_update"].to_numpy() == 1
y_concept[dep] = (rng.random(dep.sum()) < 0.08).astype(int)
score_concept = model.predict_proba(featurize_frame(test))[:, 1]
print(
    f"(b) concept drift: AUC {roc_auc_score(y_concept, score_concept):.4f}  mean score {score_concept.mean():.3f}  rate {y_concept.mean():.3f}"
)
worst_psi = max(psi(test[c].to_numpy(), test[c].to_numpy()) for c in NUMERIC_FEATURES)
print(
    f"    max feature PSI in (b): {worst_psi:.4f}  (same rows, so the input distribution is untouched)"
)
print(
    f"    dependency-update rows: {dep.sum()}; their failure rate {y[dep].mean():.3f} -> {y_concept[dep].mean():.3f}"
)
print(f"    score PSI in (b) (also 0 by construction): {psi(score, score_concept):.4f}")

# %% [markdown]
# ## 6. Prediction drift as a label-free proxy

# %%
print(f"\nscore PSI, baseline vs drifted inputs: {psi(score, score_drift):.4f}")
print(f"score KS  , baseline vs drifted inputs: D={ks(score, score_drift)[0]:.4f}")
print(
    f"share of runs flagged at 0.2: baseline {np.mean(score >= 0.2):.3f}  drifted {np.mean(score_drift >= 0.2):.3f}"
)
