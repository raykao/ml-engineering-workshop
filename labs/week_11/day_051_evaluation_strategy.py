# %% [markdown]
# # Day 51 — Evaluation strategy: offline vs online, golden sets, slices, statistical significance
#
# Compares a champion (logistic regression) and a challenger (gradient boosting) the way you would
# before promoting one, using `labs/week_11/evalkit.py`:
#
# 1. point estimates are not enough: bootstrap intervals
# 2. is the difference real? paired bootstrap, DeLong (AUC), McNemar (decisions)
# 3. how much does a small evaluation set lie? sampling variability of the *winner*
# 4. slices: where is the model worse, and when is a "bad slice" just noise?
# 5. a golden set: what it is for, and what it cannot tell you
# 6. offline vs "online": the same model on next year's traffic (drifted data)
# 7. planning an online test: how many examples do you need?

# %%
import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from labs.week_09.servable import get_splits, train_sklearn
from labs.week_11.evalkit import (
    accuracy_at,
    auc,
    bootstrap_ci,
    delong_test,
    expected_calibration_error,
    mcnemar_exact,
    paired_bootstrap,
    recall_at,
    required_n_two_proportions,
    slice_report,
)

THRESHOLD = 0.2  # the recall-oriented operating point used by the served model
splits = get_splits()
y = splits.y_test
champion = train_sklearn(splits, "logreg")
challenger = train_sklearn(splits, "hgb")
p_champ = champion.predict_proba(splits.X_test)[:, 1]
p_chall = challenger.predict_proba(splits.X_test)[:, 1]
print(f"train rows {len(splits.y_train):,}  test rows {len(y):,}  test failure rate {y.mean():.3f}")

# %% [markdown]
# ## 1. Point estimates with intervals

# %%
for name, p in (("champion (logreg)", p_champ), ("challenger (hgb)", p_chall)):
    a, lo, hi = bootstrap_ci(y, p, auc, n_boot=1000)
    r, rlo, rhi = bootstrap_ci(y, p, recall_at(THRESHOLD), n_boot=1000)
    print(
        f"{name:<18} AUC {a:.4f} [{lo:.4f}, {hi:.4f}]   "
        f"recall@{THRESHOLD} {r:.3f} [{rlo:.3f}, {rhi:.3f}]   "
        f"PR-AUC {average_precision_score(y, p):.4f}"
    )

# %% [markdown]
# ## 2. Is the difference real?

# %%
paired = paired_bootstrap(y, p_champ, p_chall, auc, n_boot=1000)
dl = delong_test(y, p_champ, p_chall)
print(
    f"paired bootstrap  ΔAUC {paired.delta:+.4f}  95% CI [{paired.ci_low:+.4f}, {paired.ci_high:+.4f}]"
    f"  p={paired.p_value:.3f}"
)
print(f"DeLong            ΔAUC {dl['delta']:+.4f}  SE {dl['se']:.4f}  p={dl['p_value']:.3f}")
# McNemar compares hard decisions, so threshold first
mc = mcnemar_exact(y, (p_champ >= THRESHOLD).astype(int), (p_chall >= THRESHOLD).astype(int))
print(
    f"McNemar @ {THRESHOLD}: only champion right {mc['a_only_right']}, "
    f"only challenger right {mc['b_only_right']}, p={mc['p_value']:.4f}"
)
acc = accuracy_at(THRESHOLD)
print(f"accuracy@{THRESHOLD}: champion {acc(y, p_champ):.4f}, challenger {acc(y, p_chall):.4f}")

# %% [markdown]
# ## 3. How much does a small evaluation set lie?
#
# Draw random evaluation sets of size n from the test data and ask, each time, "which model has
# the higher AUC?". If the true difference is small, the winner flips.

# %%
rng = np.random.default_rng(0)
print(f"{'n':>6} {'challenger wins':>16} {'median ΔAUC':>12} {'ΔAUC 5–95%':>20}")
for n in (200, 500, 1000, 2000, len(y)):
    deltas = []
    for _ in range(300 if n < len(y) else 1):
        idx = rng.choice(len(y), size=n, replace=False)
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(auc(y[idx], p_chall[idx]) - auc(y[idx], p_champ[idx]))
    d = np.asarray(deltas)
    lo, hi = np.percentile(d, [5, 95])
    print(f"{n:>6} {np.mean(d > 0):>15.0%} {np.median(d):>+12.4f} [{lo:+.4f}, {hi:+.4f}]")

# %% [markdown]
# ## 4. Slices
#
# The aggregate hides where the model is weak. Report each slice with its interval, and compare
# like with like: a slice is only "worse" if its interval excludes the overall value.

# %%
test_raw = splits.test_raw.reset_index(drop=True)
overall = auc(y, p_champ)
print(f"champion overall AUC {overall:.4f}\n")
for col in ("runner_os", "branch_type", "language"):
    print(slice_report(test_raw, y, p_champ, by=col, n_boot=300).round(4).to_string(index=False))
    print()

# %% [markdown]
# ### The slice lottery
#
# Cut the *same* predictions into 20 random groups. No group is special, yet some will look bad.

# %%
rng = np.random.default_rng(1)
random_group = pd.DataFrame({"g": rng.integers(0, 20, len(y))})
lottery = slice_report(random_group, y, p_champ, by="g", n_boot=300)
worst = lottery.iloc[0]
below = int((lottery["metric"] < overall - 0.03).sum())
excl = int((lottery["ci_high"] < overall).sum())
print(
    f"20 random groups of ~{len(y) // 20} rows: worst AUC {worst['metric']:.3f} "
    f"(overall {overall:.3f}); groups >0.03 below overall: {below}; "
    f"groups whose interval is entirely below overall: {excl}"
)

# %% [markdown]
# ## 5. A golden set
#
# A small, curated, *versioned* set of cases that must keep working. Here: 25 rows from each
# runner-OS × outcome cell of the test split. It is a regression test, not an estimate of
# population performance.

# %%
golden = (
    test_raw.assign(_y=y, _p=p_champ)
    .groupby(["runner_os", "_y"], observed=True, group_keys=False)
    .sample(n=25, random_state=0)
)
golden_ids = sorted(golden["run_id"].astype(str))
golden_version = hashlib.sha256("\n".join(golden_ids).encode()).hexdigest()[:12]
g_auc, g_lo, g_hi = bootstrap_ci(golden["_y"].to_numpy(), golden["_p"].to_numpy(), auc, n_boot=1000)
print(f"golden set: {len(golden)} rows, version {golden_version}")
print(f"golden AUC {g_auc:.3f} [{g_lo:.3f}, {g_hi:.3f}] vs full test AUC {overall:.3f}")
print(
    f"golden positive rate {golden['_y'].mean():.2f} (population {y.mean():.2f}): stratified, not representative"
)

# %% [markdown]
# ## 6. Offline versus "online"
#
# Offline = the held-out future slice of the training year. "Online" = what the model meets after
# deployment. We stand in for it with the drifted year (Day 53 explains the shift).

# %%
online = get_splits(drifted=True)
rows = []
for label, X, yy in (
    ("offline (held-out test)", splits.X_test, y),
    ("online stand-in (drifted year)", online.X_test, online.y_test),
):
    for name, model in (("champion", champion), ("challenger", challenger)):
        p = model.predict_proba(X)[:, 1]
        rows.append(
            {
                "data": label,
                "model": name,
                "AUC": auc(yy, p),
                "Brier": brier_score_loss(yy, p),
                "ECE": expected_calibration_error(yy, p),
                "mean score": p.mean(),
                "actual rate": yy.mean(),
                f"flagged@{THRESHOLD}": float((p >= THRESHOLD).mean()),
            }
        )
print(pd.DataFrame(rows).round(4).to_string(index=False))

# %% [markdown]
# ## 7. Planning an online test
#
# How many examples per arm to detect a change in a rate (80% power, 5% significance)?

# %%
print(f"{'baseline':>9} {'new':>6} {'n per arm':>10}")
for base, new in ((0.50, 0.55), (0.50, 0.60), (0.60, 0.65), (0.90, 0.92), (0.20, 0.21)):
    print(f"{base:>9.2f} {new:>6.2f} {required_n_two_proportions(base, new):>10,}")
