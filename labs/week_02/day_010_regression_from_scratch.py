# %% [markdown]
# # Day 10 — Week 2 project: linear and logistic regression from scratch
#
# Run as a script:  `uv run python labs/week_02/day_010_regression_from_scratch.py`
# The classes live in `labs/week_02/regression.py`; tests in `labs/week_02/test_regression.py`.

# %%
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import NUMERIC_FEATURES, TARGET
from labs.week_02.regression import (
    LinearRegressionGD,
    LogisticRegressionGD,
    binary_cross_entropy,
    mse,
    normal_equation,
    sigmoid,
)
from labs.week_02.similarity import fit_standardizer, standardize

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
matplotlib.use("Agg")  # render to files, no display needed
rng = np.random.default_rng(42)

# %% [markdown]
# ## 1. Loss functions by hand

# %%
print("MSE([3, 5], [2, 7])            =", mse([3, 5], [2, 7]), " -> ((1)^2 + (-2)^2) / 2")
for p in (0.9, 0.5, 0.1, 0.01):
    print(f"log loss, y=1, p={p:<4}         = {binary_cross_entropy([1], [p]):.3f}")
print("sigmoid([-4, 0, 4])            =", sigmoid(np.array([-4.0, 0.0, 4.0])).round(3))

# %% [markdown]
# ## 2. (a) Synthetic regression: three ways to the same answer
#
# y = 4 + 2·x1 - 3·x2 + 0.5·x3 + Gaussian noise (std 1)

# %%
n = 1_000
X_syn = rng.normal(size=(n, 3))
true_w, true_b = np.array([2.0, -3.0, 0.5]), 4.0
y_syn = X_syn @ true_w + true_b + rng.normal(scale=1.0, size=n)

w_ne, b_ne = normal_equation(X_syn, y_syn)
gd = LinearRegressionGD(lr=0.1, n_epochs=2_000).fit(X_syn, y_syn)
sk = LinearRegression().fit(X_syn, y_syn)
table = pd.DataFrame(
    {
        "true": [true_b, *true_w],
        "normal equation": [b_ne, *w_ne],
        "gradient descent": [gd.intercept_, *gd.coef_],
        "scikit-learn": [sk.intercept_, *sk.coef_],
    },
    index=["intercept", "w1", "w2", "w3"],
)
print(table.round(4).to_string())
print(f"GD stopped after {gd.n_iter_} epochs; final MSE {gd.loss_history_[-1]:.4f} "
      f"(noise variance is 1.0)")
print("max |GD - sklearn| coefficient difference:",
      f"{np.abs(np.r_[gd.intercept_, gd.coef_] - np.r_[sk.intercept_, sk.coef_]).max():.1e}")

# %% [markdown]
# ## 3. Feature scaling decides how fast (and whether) gradient descent converges
#
# Same problem, but x1 is now measured in "milli-units" (multiplied by 1,000), like a raw
# `author_tenure_days` column sitting next to a 0/1 flag.

# %%
X_unscaled = X_syn * np.array([1_000.0, 1.0, 1.0])
runs = {
    "scaled, lr=0.1": (X_syn, 0.1),
    "unscaled, lr=0.1": (X_unscaled, 0.1),
    "unscaled, lr=1e-7": (X_unscaled, 1e-7),
}
fig, ax = plt.subplots(figsize=(8, 4.5))
for label, (Xr, lr) in runs.items():
    with np.errstate(over="ignore", invalid="ignore"):
        model = LinearRegressionGD(lr=lr, n_epochs=2_000).fit(Xr, y_syn)
    final = model.loss_history_[-1]
    print(f"{label:<20} epochs run {model.n_iter_:>5}   final MSE {final:.4g}")
    ax.plot(np.clip(model.loss_history_, None, 1e3), label=label)
ax.set_yscale("log")
ax.set_xlabel("epoch")
ax.set_ylabel("training MSE (clipped at 1e3)")
ax.set_title("Linear regression by gradient descent: the effect of feature scaling")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day010_scaling.png", dpi=110)

# %% [markdown]
# ## 4. Synthetic classification: does LogisticRegressionGD find the true weights?

# %%
Xc = rng.normal(size=(5_000, 2))
true_wc, true_bc = np.array([1.5, -2.0]), -0.5
yc = (rng.random(5_000) < sigmoid(Xc @ true_wc + true_bc)).astype(int)
lg = LogisticRegressionGD(lr=0.5, n_epochs=5_000).fit(Xc, yc)
sk_lg = LogisticRegression(alpha=0.0).fit(Xc, yc)
print("true      :", np.r_[true_bc, true_wc])
print("ours (GD) :", np.r_[lg.intercept_, lg.coef_].round(3), f"after {lg.n_iter_} epochs")
print("sklearn   :", np.r_[sk_lg.intercept_, sk_lg.coef_.ravel()].round(3))

# %% [markdown]
# ## 5. (b) The CI dataset: predict `failed` from the numeric features
#
# Recipe: split first, then compute every statistic (fill value, mean, std) on the TRAINING rows
# only. Skewed counts get log1p (Day 9). Week 3 turns this into a proper scikit-learn Pipeline.

# %%
df = load_ci_runs()
features = list(NUMERIC_FEATURES)
skewed = ["lines_added", "lines_deleted", "author_tenure_days"]
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df[TARGET])

cache_fill = train_df["cache_hit"].mean()


def to_matrix(frame: pd.DataFrame) -> np.ndarray:
    out = frame[features].astype(float).copy()
    out["cache_hit"] = out["cache_hit"].fillna(cache_fill)
    out[skewed] = np.log1p(out[skewed])
    return out.to_numpy()


X_train_raw, X_test_raw = to_matrix(train_df), to_matrix(test_df)
mean, std = fit_standardizer(X_train_raw)
X_train, X_test = standardize(X_train_raw, mean, std), standardize(X_test_raw, mean, std)
y_train, y_test = train_df[TARGET].to_numpy(), test_df[TARGET].to_numpy()
print("train", X_train.shape, "test", X_test.shape, f"train failure rate {y_train.mean():.3f}")

ours = LogisticRegressionGD(lr=0.5, n_epochs=5_000).fit(X_train, y_train)
theirs = LogisticRegression(alpha=0.0).fit(X_train, y_train)
auc_ours = roc_auc_score(y_test, ours.predict_proba(X_test)[:, 1])
auc_theirs = roc_auc_score(y_test, theirs.predict_proba(X_test)[:, 1])
coefs = pd.DataFrame({"ours": ours.coef_, "sklearn": theirs.coef_.ravel()}, index=features)
print(coefs.round(3).sort_values("ours").to_string())
print(f"intercept: ours {ours.intercept_:.3f}, sklearn {theirs.intercept_[0]:.3f}")
print(f"max |coef difference| = {np.abs(ours.coef_ - theirs.coef_.ravel()).max():.1e}  "
      f"(epochs {ours.n_iter_})")
print(f"test ROC-AUC: ours {auc_ours:.4f}  sklearn {auc_theirs:.4f}")
print(f"test log loss: ours {binary_cross_entropy(y_test, ours.predict_proba(X_test)[:, 1]):.4f}"
      f"  vs always predicting the base rate "
      f"{binary_cross_entropy(y_test, np.full(len(y_test), y_train.mean())):.4f}")

# Without standardization the same learning rate blows up, and a safe one crawls.
with np.errstate(over="ignore"):
    raw_fast = LogisticRegressionGD(lr=0.5, n_epochs=5_000).fit(X_train_raw, y_train)
    raw_slow = LogisticRegressionGD(lr=1e-3, n_epochs=5_000).fit(X_train_raw, y_train)
for name, m in (("unscaled lr=0.5", raw_fast), ("unscaled lr=1e-3", raw_slow)):
    auc = roc_auc_score(y_test, m.predict_proba(X_test_raw)[:, 1])
    print(f"{name:<17} final train loss {m.loss_history_[-1]:.4f}  test ROC-AUC {auc:.4f}")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(ours.loss_history_, label="standardized, lr=0.5")
ax.plot(raw_slow.loss_history_, label="unscaled, lr=1e-3")
ax.axhline(binary_cross_entropy(y_train, np.full(len(y_train), y_train.mean())), ls="--",
           color="grey", label="predict the base rate")
ax.set_xscale("log")
ax.set_xlabel("epoch (log scale)")
ax.set_ylabel("training log loss")
ax.set_title("Logistic regression from scratch on CI runs")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day010_logistic_loss.png", dpi=110)

# %% [markdown]
# ## 6. Bonus: linear regression on CI runs, "how long will this build take?"
#
# `build_duration_sec` leaks the label when you predict `failed`, but as a regression *target*
# it is fair game (useful for runner capacity planning).

# %%
d_train = train_df["build_duration_sec"].to_numpy()
d_test = test_df["build_duration_sec"].to_numpy()
lin = LinearRegressionGD(lr=0.1, n_epochs=5_000).fit(X_train, d_train)
sk_lin = LinearRegression().fit(X_train, d_train)
print(f"duration R²: ours {r2_score(d_test, lin.predict(X_test)):.4f}  "
      f"sklearn {r2_score(d_test, sk_lin.predict(X_test)):.4f}  (epochs {lin.n_iter_})")
print("figures saved to", OUT)
