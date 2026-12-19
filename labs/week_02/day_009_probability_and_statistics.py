# %% [markdown]
# # Day 9 — Probability and statistics: simulate, estimate, quantify uncertainty
#
# Run as a script:  `uv run python labs/week_02/day_009_probability_and_statistics.py`
# Helpers live in `labs/week_02/stats_tools.py`. Figures go to `labs/week_02/output/`.

# %%
from math import comb
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import TARGET
from labs.week_02.stats_tools import (
    bayes_posterior,
    bernoulli_log_likelihood,
    bootstrap_ci,
    bootstrap_diff_ci,
    normal_approx_ci,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
matplotlib.use("Agg")  # render to files, no display needed
rng = np.random.default_rng(42)
df = load_ci_runs()
y = df[TARGET].to_numpy()

# %% [markdown]
# ## 1. Bernoulli and binomial: one build, a day of builds
#
# One run ~ Bernoulli(p = 0.22). The number of failures in a day of 50 runs ~ Binomial(50, 0.22).

# %%
p, n_day = 0.22, 50
days = rng.binomial(n=n_day, p=p, size=100_000)
print(f"simulated failures/day: mean {days.mean():.2f} (theory n·p = {n_day * p:.1f}), "
      f"var {days.var():.2f} (theory n·p·(1-p) = {n_day * p * (1 - p):.2f})")
p_bad_day_sim = (days >= 20).mean()
p_bad_day_exact = sum(comb(n_day, k) * p**k * (1 - p) ** (n_day - k) for k in range(20, n_day + 1))
print(f"P(>= 20 failures in a day): simulated {p_bad_day_sim:.4f}, exact {p_bad_day_exact:.4f}")

# %% [markdown]
# ## 2. Law of large numbers: the running failure rate settles down

# %%
flips = rng.random(10_000) < p
running = np.cumsum(flips) / np.arange(1, len(flips) + 1)
for n in (10, 100, 1_000, 10_000):
    print(f"after {n:>6,} runs: estimated failure rate {running[n - 1]:.3f}")
fig, ax = plt.subplots(figsize=(8, 4))
ax.semilogx(np.arange(1, len(flips) + 1), running)
ax.axhline(p, color="red", ls="--", label="true p = 0.22")
ax.set_xlabel("number of runs observed (log scale)")
ax.set_ylabel("running failure rate")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day009_lln.png", dpi=110)

# %% [markdown]
# ## 3. A skewed real feature: lines_added is (roughly) log-normal
#
# Dependabot runs get a different, uniform size, so look at the other branch types.

# %%
lines = df.loc[df["branch_type"] != "dependabot", "lines_added"].to_numpy()
lines = lines[lines > 0]
logs = np.log(lines)
print(f"lines_added: mean {lines.mean():.1f}, median {np.median(lines):.0f}, "
      f"max {lines.max():,} -> mean >> median means right skew")
print(f"log(lines_added): mean {logs.mean():.2f}, std {logs.std():.2f}  "
      f"(generator used mu=3.2, sigma=1.3 before rounding down)")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.hist(lines, bins=100, range=(0, 600))
ax1.set_title("lines_added (clipped at 600)")
ax2.hist(logs, bins=60, density=True, alpha=0.7, label="log(lines_added)")
grid = np.linspace(logs.min(), logs.max(), 200)
ax2.plot(grid, np.exp(-((grid - logs.mean()) ** 2) / (2 * logs.var()))
         / np.sqrt(2 * np.pi * logs.var()), color="red", label="normal fit")
ax2.set_title("log(lines_added) looks normal")
ax2.legend()
fig.tight_layout()
fig.savefig(OUT / "day009_lognormal.png", dpi=110)

# %% [markdown]
# ## 4. Conditional probability, independence and Bayes' rule on the real data

# %%
win = (df["runner_os"] == "windows").to_numpy()
p_fail, p_win = y.mean(), win.mean()
p_fail_given_win = y[win].mean()
p_win_given_fail = win[y == 1].mean()
print(f"P(fail) = {p_fail:.3f}   P(windows) = {p_win:.3f}")
print(f"P(fail | windows) = {p_fail_given_win:.3f}   P(windows | fail) = {p_win_given_fail:.3f}")
print(f"Bayes check: P(windows|fail)·P(fail)/P(windows) = "
      f"{p_win_given_fail * p_fail / p_win:.3f}")
print(f"independence check: P(fail and windows) = {(y.astype(bool) & win).mean():.4f} vs "
      f"P(fail)·P(windows) = {p_fail * p_win:.4f}  -> not independent")

# %% [markdown]
# ## 5. "The alert fired. Is the build really bad?"
#
# A risk alert catches 80% of truly bad builds (sensitivity) and fires on 10% of good builds
# (false positive rate). How much should you believe it? It depends on the base rate.

# %%
sens, fpr = 0.80, 0.10
rows = []
for prior in (0.01, 0.05, 0.22, 0.50):
    rows.append({"base rate P(bad)": prior, "P(bad | alert)": bayes_posterior(prior, sens, fpr)})
print(pd.DataFrame(rows).round(3).to_string(index=False))

# Check the 5% case by simulating 200,000 builds.
bad = rng.random(200_000) < 0.05
alert = np.where(bad, rng.random(bad.size) < sens, rng.random(bad.size) < fpr)
print(f"simulation, prior 5%: alerts fired {alert.sum():,}, of which truly bad "
      f"{bad[alert].mean():.3f}")

# %% [markdown]
# ## 6. Likelihood: which p best explains the Windows runs?

# %%
k, n = int(y[win].sum()), int(win.sum())
ps = np.linspace(0.01, 0.99, 981)
ll = bernoulli_log_likelihood(ps, k, n)
print(f"windows: {k} failures in {n} runs; log-likelihood is maximized at p = {ps[ll.argmax()]:.3f}"
      f" (= k/n = {k / n:.3f})")
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ps, ll)
ax.axvline(k / n, color="red", ls="--", label=f"MLE p = k/n = {k / n:.3f}")
ax.set_ylim(ll.max() - 200, ll.max() + 10)
ax.set_xlabel("p")
ax.set_ylabel("log-likelihood")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day009_likelihood.png", dpi=110)

# %% [markdown]
# ## 7. Central limit theorem: averages of a skewed variable look normal


# %%
def skewness(v):
    return float(np.mean((v - v.mean()) ** 3) / v.std() ** 3)


fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
for ax, n in zip(axes, (1, 5, 30, 200)):
    means = lines[rng.integers(0, len(lines), size=(20_000, n))].mean(axis=1)
    ax.hist(means, bins=60)
    ax.set_title(f"mean of n={n} runs\nskew={skewness(means):.2f}")
    print(f"n={n:>3}: std of sample mean {means.std():6.2f} "
          f"(theory sigma/sqrt(n) = {lines.std() / np.sqrt(n):6.2f}), skew {skewness(means):.2f}")
fig.tight_layout()
fig.savefig(OUT / "day009_clt.png", dpi=110)

# %% [markdown]
# ## 8. Failure rate per runner OS with 95% confidence intervals

# %%
rows = []
for os_name, group in df.groupby("runner_os"):
    vals = group[TARGET].to_numpy()
    est, lo, hi = bootstrap_ci(vals, n_boot=2_000, seed=0)
    _, wlo, whi = normal_approx_ci(int(vals.sum()), len(vals))
    rows.append({"runner_os": os_name, "runs": len(vals), "fail_rate": est,
                 "boot_lo": lo, "boot_hi": hi, "wald_lo": wlo, "wald_hi": whi})
print(pd.DataFrame(rows).round(3).to_string(index=False))

diff, lo, hi = bootstrap_diff_ci(y[win], y[(df["runner_os"] == "ubuntu").to_numpy()], seed=0)
print(f"windows - ubuntu failure rate: {diff:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]"
      f"  -> excludes 0, so the gap is real")

# %% [markdown]
# ## 9. How sample size changes the width of the interval
#
# Pretend you only had n runs. Draw them at random, bootstrap, and measure the interval width.

# %%
rows = []
for n in (50, 100, 200, 500, 1_000, 5_000, 20_000):
    sample = rng.choice(y, size=n, replace=False)
    est, lo, hi = bootstrap_ci(sample, n_boot=2_000, seed=1)
    rows.append({"n": n, "estimate": est, "lo": lo, "hi": hi, "width": hi - lo,
                 "width*sqrt(n)": (hi - lo) * np.sqrt(n)})
widths = pd.DataFrame(rows)
print(widths.round(3).to_string(index=False))
print(f"theory: width ≈ 2·1.96·sqrt(p(1-p)/n), so width·sqrt(n) ≈ "
      f"{2 * 1.96 * np.sqrt(p_fail * (1 - p_fail)):.2f}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(widths["n"], widths["width"], "o-", label="bootstrap 95% CI width")
ax.loglog(widths["n"], 2 * 1.96 * np.sqrt(p_fail * (1 - p_fail) / widths["n"]), "--",
          label="2·1.96·sqrt(p(1-p)/n)")
ax.set_xlabel("sample size n")
ax.set_ylabel("CI width")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day009_ci_width.png", dpi=110)
print("figures saved to", OUT)
