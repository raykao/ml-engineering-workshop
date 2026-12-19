# %% [markdown]
# # Day 12 — Metrics: your first evals
#
# Reference solution for the Day 12 lab:
#
#     uv run python labs/week_03/day_012_metrics.py
#
# We take the honest logistic regression from Day 11 and evaluate it properly: confusion
# matrix, precision/recall, ROC and PR curves, log loss, calibration, a cost model, a chosen
# operating threshold, bootstrap confidence intervals and a Markdown eval report.

# %%
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from labs.week_03.evaluation import (
    CostModel,
    choose_threshold,
    compute_metrics,
    confusion_counts,
    cost_curve,
    evaluate,
    to_markdown,
)
from labs.week_03.workflow import make_logreg, three_way_split

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
X_COLS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# %% [markdown]
# ## Step 1 — Recreate Day 11's honest model and its baselines

# %%
df = load_ci_runs()
train, val, test = three_way_split(df, seed=42)
y_train, y_val, y_test = train[TARGET], val[TARGET], test[TARGET]

model = make_logreg(NUMERIC_FEATURES, CATEGORICAL_FEATURES).fit(train[X_COLS], y_train)
p_val = model.predict_proba(val[X_COLS])[:, 1]
p_test = model.predict_proba(test[X_COLS])[:, 1]


def rule_score(frame):
    return frame["author_recent_failures"] + 2 * frame["dependency_update"]


# Turn the heuristic into probabilities with a lookup table learned on train.
rule_table = y_train.groupby(rule_score(train)).mean()


def rule_proba(frame):
    return rule_score(frame).map(rule_table).fillna(y_train.mean()).to_numpy()


base_rate = y_train.mean()
print(f"training base rate (failure rate): {base_rate:.3f}")

# %% [markdown]
# ## Step 2 — The confusion matrix, and why accuracy lies

# %%
for t in (0.5, 0.2):
    c = confusion_counts(y_val, p_val, t)
    m = compute_metrics(y_val, p_val, t)
    print(f"threshold={t}: {c}  accuracy={m['accuracy']:.3f}  precision={m['precision']:.3f}  "
          f"recall={m['recall']:.3f}  F1={m['f1']:.3f}  flag rate={m['flag_rate']:.1%}")
print(f"'never fails' baseline accuracy: {1 - y_val.mean():.3f}")

# %% [markdown]
# ## Step 3 — Threshold-free metrics: ROC-AUC, average precision, log loss, Brier

# %%
const = np.full_like(p_val, base_rate)
for name, p in [("always base rate", const), ("heuristic rule", rule_proba(val)),
                ("logistic regression", p_val)]:
    m = compute_metrics(y_val, p)
    print(f"{name:<20} ROC-AUC={m['roc_auc']:.3f}  AP={m['average_precision']:.3f}  "
          f"log loss={m['log_loss']:.3f}  Brier={m['brier']:.3f}")

# %% [markdown]
# ## Step 4 — Calibration: same ranking, different probabilities
#
# `class_weight="balanced"` is a popular "fix" for imbalance. It barely changes the ranking
# (ROC-AUC) but inflates every probability, which wrecks calibration.

# %%
balanced = make_logreg(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
balanced.set_params(model__class_weight="balanced").fit(train[X_COLS], y_train)
p_bal = balanced.predict_proba(val[X_COLS])[:, 1]
for name, p in [("default", p_val), ("class_weight=balanced", p_bal)]:
    print(f"{name:<22} ROC-AUC={roc_auc_score(y_val, p):.3f}  "
          f"Brier={brier_score_loss(y_val, p):.3f}"
          f"  log loss={log_loss(y_val, p):.3f}  mean predicted={p.mean():.3f}  "
          f"(actual {y_val.mean():.3f})")

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot([0, 1], [0, 1], "k--", label="perfectly calibrated")
for name, p in [("default", p_val), ("class_weight=balanced", p_bal)]:
    frac, mean_pred = calibration_curve(y_val, p, n_bins=10, strategy="quantile")
    ax.plot(mean_pred, frac, "o-", label=name)
ax.set_xlabel("mean predicted probability")
ax.set_ylabel("observed failure rate")
ax.set_title("Reliability diagram (validation)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day012_reliability.png", dpi=120)
plt.close(fig)

# %% [markdown]
# ## Step 5 — Regression metrics, briefly
#
# A different question with a numeric answer: how long will this run take? (Useful for runner
# capacity planning.) Duration is the *target* here, not a feature, so it's not leakage.

# %%
dur_cols = NUMERIC_FEATURES.copy()
fill = train[dur_cols].median()
reg = Ridge(alpha=1.0).fit(train[dur_cols].fillna(fill), train["build_duration_sec"])
pred_dur = reg.predict(val[dur_cols].fillna(fill))
mean_pred = np.full_like(pred_dur, train["build_duration_sec"].mean())
for name, pred in [("predict the mean", mean_pred), ("ridge regression", pred_dur)]:
    print(f"{name:<17} MAE={mean_absolute_error(val['build_duration_sec'], pred):6.1f}s  "
          f"RMSE={root_mean_squared_error(val['build_duration_sec'], pred):6.1f}s  "
          f"R2={r2_score(val['build_duration_sec'], pred):.3f}")

# %% [markdown]
# ## Step 6 — A cost model and a cost-optimal threshold
#
# Flagging a run (full matrix first on a bigger runner + a reviewer ping) costs ~$5.
# A missed failure costs ~$40 (developer wait, context switch, re-run, blocked merge queue).
# Catching a failure early halves its cost, so a true positive costs $5 + $20 = $25.

# %%
costs = CostModel(fp=5.0, fn=40.0, tp=25.0, tn=0.0)
print(f"theoretical threshold for calibrated probabilities: {costs.bayes_threshold():.3f}")
print(f"flag nothing:    ${y_val.mean() * costs.fn:.2f} per run")
print(f"flag everything: ${(1 - y_val.mean()) * costs.fp + y_val.mean() * costs.tp:.2f} per run")

curve = cost_curve(y_val, p_val, costs)
t_star, cost_star = choose_threshold(y_val, p_val, costs)
print(f"cost at threshold 0.50: ${curve.loc[curve.threshold == 0.5, 'cost_per_run'].item():.2f}")
print(f"chosen on validation: threshold={t_star:.2f}  cost=${cost_star:.2f} per run")
print(curve.iloc[[14, 19, 24, 29, 39, 49]].round(3).to_string(index=False))

# %% [markdown]
# ## Step 7 — Evaluate on test, with uncertainty, and write the report
#
# The threshold came from validation. Test is used once, for reporting.

# %%
reports = [
    evaluate(y_test, np.full(len(y_test), base_rate), threshold=t_star, costs=costs,
             name="always_base_rate", n_boot=500),
    evaluate(y_test, rule_proba(test), threshold=t_star, costs=costs, name="heuristic_rule",
             n_boot=500),
    evaluate(y_test, p_test, threshold=t_star, costs=costs, name="logistic_regression",
             out_dir=OUT, n_boot=500),
]
lr = reports[-1]
auc, lo, hi = lr["ci"]["roc_auc"]
print(f"test ROC-AUC = {auc:.3f} (95% CI {lo:.3f}-{hi:.3f})")
cost, clo, chi = lr["ci"]["cost_per_run"]
print(f"test cost per run at t={t_star:.2f}: ${cost:.2f} (95% CI ${clo:.2f}-${chi:.2f})")

report_md = to_markdown(reports, title="Build Failure Predictor — Day 12 eval (test split)")
(OUT / "day012_eval_report.md").write_text(report_md)
print(report_md)
print("plots:", lr["plots"])
