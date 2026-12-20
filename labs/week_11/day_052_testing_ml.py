# %% [markdown]
# # Day 52 — Testing ML systems: data validation, behavioral tests, the ML Test Score rubric
#
# 1. data validation with pandera: one schema, every failure reported at once
# 2. behavioural tests (minimum functionality, invariance, directional) on two models
# 3. mutation check: does the suite notice a deliberately broken feature encoding?
# 4. scoring the Month 1-3 system against Breck et al.'s ML Test Score

# %%
import numpy as np

from labs.common.data import load_ci_runs
from labs.week_09.features import featurize_frame
from labs.week_09.servable import get_splits, train_sklearn
from labs.week_11.behavioral import default_suite
from labs.week_11.ml_test_score import (
    CHECKS,
    POINTS_LABEL,
    cheapest_gains,
    final_score,
    interpret,
    section_scores,
)
from labs.week_11.validation import validate

# %% [markdown]
# ## 1. Data validation

# %%
runs = load_ci_runs()
print("clean data:", validate(runs) or "no problems")

corruptions = {
    "column dropped": lambda d: d.drop(columns=["tests_changed"]),
    "hour 24 appears": lambda d: d.assign(hour_of_day=d.hour_of_day.where(d.index % 50 != 0, 24)),
    "new runner OS": lambda d: d.assign(runner_os=d.runner_os.where(d.index % 50 != 0, "freebsd")),
    "counts become floats": lambda d: d.assign(lines_added=d.lines_added.astype(float)),
    "labels all failures": lambda d: d.assign(failed=1),
    "duplicate run_id": lambda d: d.assign(
        run_id=d.run_id.where(d.index % 100 != 0, d.run_id.iloc[0])
    ),
    "20% cache_hit missing": lambda d: d.assign(
        cache_hit=d.cache_hit.mask(np.random.default_rng(0).random(len(d)) < 0.2)
    ),
    "tiny extract (200 rows)": lambda d: d.head(200),
}
for name, corrupt in corruptions.items():
    print(f"\n{name}:")
    for problem in validate(corrupt(runs.copy())):
        print("   ", problem)

# %% [markdown]
# ## 2. Behavioural tests on two models

# %%
splits = get_splits()
base_rate = float(splits.y_train.mean())
rows = splits.test_raw.head(500).reset_index(drop=True)
print(f"\nbase rate {base_rate:.3f}; perturbing {len(rows)} real test rows")


def show(title, results):
    print(f"\n{title}")
    for r in results:
        verdict = "PASS" if r.passed else "FAIL"
        print(
            f"  {verdict} {r.kind} {r.name:<78} {r.violations:>3}/{r.n:<3} "
            f"(budget {r.allowed_violation_rate:.0%})  {r.detail}"
        )


models = {name: train_sklearn(splits, name) for name in ("logreg", "hgb")}
for name, model in models.items():

    def predict(df, model=model):
        return model.predict_proba(featurize_frame(df))[:, 1]

    show(f"{name}", default_suite(predict, rows, base_rate))

# %% [markdown]
# ## 3. Mutation check: an inverted `cache_hit` encoding


# %%
def buggy_predict(df):
    flipped = df.assign(cache_hit=1.0 - df["cache_hit"])
    return models["logreg"].predict_proba(featurize_frame(flipped))[:, 1]


show(
    "logreg with cache_hit inverted (a classic encoding bug)",
    default_suite(buggy_predict, rows, base_rate),
)

# %% [markdown]
# ## 4. ML Test Score for the Month 1-3 build-failure predictor

# %%
print()
for check in CHECKS:
    print(
        f"{check.section[:5]:<6}{check.number}  {POINTS_LABEL[check.points]:<9} {check.name}"
        + (f"  [{check.note}]" if check.note else "")
    )
scores = section_scores()
print("\nsection scores:", scores)
print(f"final score (minimum): {final_score()}  ->  {interpret(final_score())}")
print(f"sum of sections would have said: {sum(scores.values())}")
print("\nuntested items in the weakest section(s):")
for c in cheapest_gains():
    print(f"  {c.section} {c.number}: {c.name}")
