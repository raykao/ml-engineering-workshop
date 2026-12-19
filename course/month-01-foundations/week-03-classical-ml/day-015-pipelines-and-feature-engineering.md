# Day 15 — Feature engineering, Pipelines + Week 3 project

> **Month 1 · Week 3 · Session 15 of 120** · ~2 hours · **Friday: week project**
> **Prerequisites:** Days 11–14 (supervised workflow and leakage, metrics and cost-based thresholds, cross-validation, trees and ensembles)
> **You will leave with:** the best Build Failure Predictor you can build on a time-based split, packaged as one scikit-learn `Pipeline`, a written eval report comparing it to baselines, and a Week 3 self-assessment

## Learning objectives

- **Choose** an encoding for each categorical feature (one-hot, ordinal or target encoding), and **explain** how naive target encoding leaks the label.
- **Apply** scaling, imputation with missing-value indicators, and log transforms for skewed features.
- **Discover** interaction features through error analysis on out-of-fold residuals, rather than by guessing.
- **Build** a `ColumnTransformer` + `Pipeline` that turns raw run records into probabilities as a single deployable artifact.
- **Evaluate** on a time-based split and write an eval report that compares your model with baselines, with confidence intervals and a cost-based threshold.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 11–14 |
| 0:10–0:35 | Learn | Consolidation: time-based splits; encoding; scaling and imputation; transforms and interactions; Pipelines as artifacts |
| 0:35–1:45 | Build | Week project: time split, error analysis, encodings, features, the Pipeline, candidate selection and the eval report |
| 1:45–2:00 | Reflect | Check your understanding, Week 3 self-assessment, journal, NotebookLM |

## Warm-up (10 min)

1. Name the four kinds of data leakage from Day 11, with a CI (continuous integration) example of each.
2. With false positive (FP) = $5, false negative (FN) = $40, true positive (TP) = $25 and true negative (TN) = $0, what's the Bayes-optimal threshold? Which split do you choose the threshold on?
3. Your model's training and cross-validation scores are both 0.69, near the known ceiling of about 0.71. What kind of change could still help?
4. Yesterday's depth-3 tree had a branch "`lines_added` > 105.5 and `tests_changed` ≤ 0.5 → fail". Why can't a plain logistic regression represent that rule?

<details>
<summary>Answers</summary>

1. Target leakage (`build_duration_sec`, known only after the run); train–test contamination (the same run in both splits); preprocessing leakage (scaling or selecting features using all rows); temporal leakage (training on runs from after the ones you predict, or features computed with future data).
2. $t^* = 5 / (5 + 15) = 0.25$, assuming calibrated probabilities. Choose it on validation, never on test.
3. New information: better features, including interactions and transforms that let the model use the information it already has more effectively. Not more tuning.
4. Logistic regression adds up separate effects in log-odds space, so "big change" and "no tests" each add a fixed amount, whatever the other is. The rule needs an extra effect that applies only when *both* hold: an interaction. You have to create that feature explicitly.

</details>

## Learn (25 min)

### 1. Time-based splits: test on the future

So far you've split at random. But the model will be used on *future* runs, and the future differs from the past: new repos, new runner images, a new failure mode appearing in November. A random split mixes December runs into training and asks the model to "predict" June, which measures something easier than the real job.

A **time-based split** trains on earlier data and evaluates on later data: here, train on January–August 2026, validate on September–October and test on November–December. It's the only honest simulation of deployment, and the only split that catches **temporal leakage** (Day 11): any feature that accidentally encodes information from after prediction time looks great on a random split and falls apart on a time split.

Two consequences:

- Scores often *drop* compared with a random split. That drop is the real cost of change over time, and it's information, not failure. (On this dataset the months are generated from the same process, so you won't see a drop yet. The drifted dataset in Month 3 will show you one.)
- For cross-validation on time-ordered data, use `TimeSeriesSplit`, which always trains on earlier folds and validates on the next one.

> **Infra analogy.** It's the difference between replaying random requests from last month against your new build and running a canary on *tomorrow's* traffic. Only the second catches "the world changed". **Where it breaks:** a canary sees real live traffic and can roll back. A time split only *simulates* the future using an older future, so drift that hasn't happened yet is still invisible. Month 3's monitoring covers that.

### 2. Encoding categorical features

Models need numbers. Three common ways to turn a category into numbers:

| Encoding | How | Good for | Watch out |
| --- | --- | --- | --- |
| **One-hot encoding** | One 0/1 column per category | Linear models; low cardinality (`runner_os`, `language`) | Many columns for high cardinality; set `handle_unknown="ignore"` so unseen categories don't crash serving |
| **Ordinal encoding** | Each category → an integer | Tree models (they split on the integer); genuinely ordered categories | For linear models it invents an order and spacing that don't exist |
| **Target encoding** | Each category → the mean label for that category (smoothed towards the global mean) | High cardinality (repos, authors, thousands of levels) | **Leaks the label** unless it's cross-fitted |

**The target-encoding leak.** If you compute "failure rate for this author" on the same rows you train on, each row's encoding contains its *own label*. For an author with two runs, one of which failed, the encoding is 0.5 and the model learns to read it back. On training data that looks like a powerful feature. On new data it's noise. The fix is **cross-fitting**: compute each training row's encoding from the *other* folds only, the same out-of-fold trick your Day 11 leakage screen used. scikit-learn's `TargetEncoder` does this automatically inside `fit_transform`, and also shrinks rare categories towards the global mean.

> **Version note.** In scikit-learn 1.10, `TargetEncoder`'s `shuffle` and `random_state` arguments are deprecated. For reproducible cross-fitting, pass a splitter: `TargetEncoder(cv=StratifiedKFold(5, shuffle=True, random_state=0))`.

### 3. Scaling, imputation and missing indicators

- **Scaling** (`StandardScaler`: subtract the mean, divide by the standard deviation) matters for models that use gradients or penalties, like regularized logistic regression, because the penalty treats all coefficients alike. Trees don't care.
- **Imputation** fills missing values: `SimpleImputer(strategy="median")` for numbers, or the most frequent value for categories. But *missingness itself can be informative*. A missing `cache_hit` might mean a cold runner or a broken cache service. `SimpleImputer(add_indicator=True)` adds a 0/1 **missing indicator** column, so the model can learn "missing" as its own signal.
- Every one of these steps *learns statistics* (means, medians, category lists), so it must be fitted on training data only: inside the pipeline.

### 4. Transforms and interactions

**Log transforms for skew.** Code-change sizes are heavily right-skewed: most changes are small and a few are huge. A linear model treats the step from 10,000 to 10,100 lines the same as from 0 to 100, which is rarely right. `np.log1p(x)` ($\log(1 + x)$, safe at zero) compresses the tail, so effects are per *doubling* rather than per line. Risk tends to work that way.

**Interaction features.** When an effect depends on a *combination* of values, a linear model can only learn it if you give it a column for the combination. For example, `big_change_no_tests = (churn > 5) & (tests_changed == 0)`. Don't brainstorm interactions blindly; with dozens of features there are hundreds of pairs, and testing them all on validation overfits it (Day 13). Find them with **error analysis**:

1. Get out-of-fold predictions on the *training* set (`cross_val_predict`), so the hunt never touches validation.
2. Compute **residuals**, actual − predicted. A segment whose mean residual is far from zero is one the model systematically mis-estimates.
3. Pivot the mean residual by pairs of features that domain knowledge says might interact, and look for cells that stand out. Check the cell counts too; a striking residual in 12 rows is noise.

**Date and time features.** Raw timestamps are useless to a model (the future is always out of range). Extract things that *repeat*: hour of day, day of week, "off-hours", "Friday", "end of quarter", "days since the last release". All of these are known at queue time.

### 5. The Pipeline is the deployable artifact

A `ColumnTransformer` applies different preprocessing to different columns. A `Pipeline` chains steps so that `fit` fits each one on training data in order, and `predict_proba` only *transforms*:

```mermaid
flowchart LR
    R["Raw run record<br/>(queue-time fields)"] --> F["FunctionTransformer<br/>add_features"]
    F --> CT{{"ColumnTransformer"}}
    CT --> N["numeric: impute + missing indicator → scale"]
    CT --> T["repo: TargetEncoder (cross-fitted) → scale"]
    CT --> O["other categoricals: one-hot"]
    N & T & O --> M["LogisticRegression"]
    M --> P["P(failure)"]
```

Pipelines do two jobs:

- **They prevent preprocessing leakage.** Under `cross_val_score` or `RandomizedSearchCV`, every step is refitted on each training fold. Nothing is learned from held-out rows.
- **They make the model one artifact.** Feature engineering, imputation values, scaling statistics, category lists, target encodings and the weights all serialise together into one file. Serving loads it and calls `predict_proba(raw_records)`. There's no separate preprocessing code to drift out of sync with training. That separate code is the main source of the **training/serving skew** you met on Day 11.

> **In production.** Treat the fitted pipeline like a container image: an immutable, versioned artifact built from pinned code and data, promoted through environments and never patched in place. On Day 16 you'll log it to MLflow with its metrics, and in Month 3 you'll serve it behind an application programming interface (API). One caveat: `joblib`/`pickle` files execute code when loaded, so only load artifacts from sources you trust.

## Build (70 min) — Week project: the best Build Failure Predictor you can build

**The brief.** Build the best model you can for predicting, at queue time, whether a CI run will fail. Use a time-based split: train on January–August, validate on September–October and test on November–December 2026. "Best" means *lowest expected cost per run on validation* under the Day 12 cost model (FP $5, FN $40, TP $25, TN $0), with the threshold chosen on validation. Package the winner as one `Pipeline` and write an eval report that compares it to baselines on the test set.

The reference solution is [`labs/week_03/build_failure_model.py`](../../../labs/week_03/build_failure_model.py). It exposes `add_features()`, `time_split()`, `build_pipeline()` and `run_project()`, and re-exports `evaluate()`, `to_markdown()`, `choose_threshold()` and `CostModel` from Day 12. Its tests are in [`labs/week_03/test_build_failure_model.py`](../../../labs/week_03/test_build_failure_model.py), and the walkthrough script that shows how it was designed is [`labs/week_03/day_015_week_project.py`](../../../labs/week_03/day_015_week_project.py). Try the project yourself first, and use the reference when you're stuck or to compare.

```bash
uv run python labs/week_03/day_015_week_project.py   # walkthrough, about 30 s
uv run python -m labs.week_03.build_failure_model    # just the project: report + saved model
```

### Step 1 — Time-based split (5 min)

Write `time_split(df, val_start="2026-09-01", test_start="2026-11-01")`. Make it raise a `ValueError` if the dates are out of order or any split is empty. Then check the result with Day 11's `is_time_ordered()`:

```text
train 2026-01-01 -> 2026-08-31  rows=13,443  failure rate=0.221
val   2026-09-01 -> 2026-10-31  rows= 3,300  failure rate=0.224
test  2026-11-01 -> 2026-12-31  rows= 3,257  failure rate=0.222
time-ordered: True
logreg_raw, random split: val ROC-AUC=0.673
logreg_raw, time   split: val ROC-AUC=0.678
```

**What just happened?** The base rate is stable across periods, and the raw logistic regression scores about the same on both kinds of split. This dataset doesn't drift during 2026, so nothing breaks. You'll still use the time split from now on, because on real data you can't know in advance whether it would have mattered. (ROC-AUC is the Area Under the Receiver Operating Characteristic curve from Day 12.)

### Step 2 — Error analysis: where is the linear model wrong? (15 min)

Get out-of-fold predictions for the raw logistic regression on *training* data, compute residuals and pivot them. Start with change size against "no tests changed", the hint from yesterday's tree:

```python
base = build_pipeline("logreg", engineered=False)
oof = cross_val_predict(base, train, train[TARGET], method="predict_proba",
                        cv=StratifiedKFold(5, shuffle=True, random_state=0))[:, 1]
ea = train.assign(resid=train[TARGET] - oof,
                  churn_bucket=pd.cut(np.log1p(train.lines_added + train.lines_deleted),
                                      [-1, 3, 4, 5, 6, 20], labels=["<=3", "3-4", "4-5", "5-6", ">6"]),
                  no_tests=(train.tests_changed == 0))
print(ea.pivot_table(index="churn_bucket", columns="no_tests", values="resid", aggfunc="mean", observed=True))
```

```text
mean residual by log-churn bucket x (no tests changed):
no_tests      False  True 
churn_bucket              
<=3          -0.048 -0.047
3-4           0.003 -0.028
4-5           0.020  0.035
5-6           0.020  0.206
>6           -0.087  0.171
```

Then try a pair a platform engineer might suspect, operating system × language:

```text
mean residual by runner_os x language:
language      go   java  python   rust  typescript
runner_os                                         
macos      0.036 -0.043   0.010 -0.011       0.043
ubuntu     0.004 -0.001   0.014 -0.007       0.004
windows   -0.042  0.029  -0.077  0.041      -0.048

run counts by runner_os x language:
language     go  java  python  rust  typescript
runner_os                                      
macos       328   298      98   486         111
ubuntu     2579  2552     843  3255         800
windows     506   537     174   711         165
```

**What just happened?**

- **Big change with no tests.** Once log-churn exceeds 5 (about 150 changed lines), runs with *no* test changes fail about 17–21 percentage points *more* often than the model predicts. Big runs that do touch tests fail slightly *less* often. The linear model averages the two and gets both wrong. That's the interaction yesterday's tree found, and it suggests the feature `big_change_no_tests = (log_churn > 5) & (tests_changed == 0)`.
- **Windows with Rust or Java.** On Windows, Rust and Java runs fail more than predicted (+0.041, +0.029), while the other languages fail less. The cells have 500–700 runs each, so this isn't noise. This suggests `windows_rust_or_java`. The Python cell (−0.077) has only 174 runs, so be more cautious there. macOS shows no consistent pattern.

Plausible stories exist for both (untested big changes are risky; Windows toolchains for Rust and Java are notoriously fiddly), but treat them as hypotheses that the validation set must confirm.

### Step 3 — Encodings and the target-encoding trap (10 min)

Add a fake `author_id` column that is *pure noise* (3,000 random author IDs) and compare a naive target encoding with scikit-learn's cross-fitted `TargetEncoder`:

```python
means = tr_a.groupby("author_id")[TARGET].mean()   # computed on the training rows themselves
naive_tr = tr_a.author_id.map(means).to_frame()
te = TargetEncoder(cv=StratifiedKFold(5, shuffle=True, random_state=0))
te_tr = te.fit_transform(tr_a[["author_id"]], tr_a[TARGET])   # cross-fitted
```

```text
naive target encoding:        train AUC=0.809  val AUC=0.482
cross-fitted (TargetEncoder): train AUC=0.505  val AUC=0.518
```

**What just happened?** Naive target encoding turned pure noise into a "feature" scoring 0.809 on training data. Each author has only about four runs, so their mean failure rate is mostly their own labels read back. On validation it's useless (0.482). Cross-fitting gives an honest ~0.5 on both. Note the trap: `TargetEncoder.fit_transform(X, y)` cross-fits, but `fit(X, y).transform(X)` does *not*. Inside a `Pipeline`, scikit-learn calls `fit_transform` during training, so you get the safe behaviour automatically.

Encoding choices for the real features: one-hot for `language`, `runner_os` and `branch_type` (few levels), and a cross-fitted `TargetEncoder` for `repo` as an alternative to one-hot. For tree models, use `OrdinalEncoder` with native categorical support.

### Step 4 — Skew and missingness (5 min)

```text
lines_added          skew raw= 12.53   skew log1p= 0.18
lines_deleted        skew raw= 30.95   skew log1p= 0.26
author_tenure_days   skew raw=  1.95   skew log1p=-1.01
cache_hit missing: 7.2% of runs; failure rate when missing=0.235, when present=0.220
```

**What just happened?** `log1p` turns the extremely skewed change sizes into nearly symmetric distributions. For tenure it over-corrects into a left skew, but what matters is whether the transformed feature predicts better, which validation will tell you. Runs with a missing `cache_hit` fail slightly more often (0.235 vs 0.220), so keep a missing indicator rather than silently filling the gap with the median.

### Step 5 — Engineered features, one group at a time (8 min)

Write `add_features(df)`: a pure, row-wise function of queue-time fields. That means no labels, no statistics from other rows and nothing from the future, which is what makes it safe to run inside the deployed pipeline. Then add each group *separately* to the raw logistic regression and score on validation:

```text
+ (nothing)                                      val ROC-AUC=0.678
+ log_churn, log_files_changed, log_tenure       val ROC-AUC=0.692
+ big_change_no_tests                            val ROC-AUC=0.689
+ windows_rust_or_java                           val ROC-AUC=0.682
+ off_hours, is_friday                           val ROC-AUC=0.679
```

**What just happened?** The log transforms help most (+0.014), and the big-change interaction is close behind (+0.011) even though it affects a minority of runs. The Windows interaction adds a little. The time flags (`off_hours` for 22:00–05:59, `is_friday`) add almost nothing on top of the raw `hour_of_day` and `day_of_week`. Keep them anyway? It's a judgement call. They're cheap and interpretable, but each feature is something to maintain and monitor. The reference keeps them. Note that you're now making several decisions on validation, so it's becoming optimistic (Day 13). That's exactly why the test set stays sealed.

### Step 6 — The Pipeline is the artifact (7 min)

Write `build_pipeline(kind="logreg" | "hgb" | "majority", engineered=True, target_encode=False, **params)` that returns an *unfitted* pipeline taking raw run records. The linear version looks like this:

```python
num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
pre = ColumnTransformer([
    ("num", num, NUMERIC_FEATURES + ENGINEERED_FEATURES),
    ("ohe", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
])
Pipeline([("features", FunctionTransformer(add_features)),
          ("pre", pre),
          ("model", LogisticRegression(alpha=1.0, max_iter=2000))])
```

Fit it, save it with `joblib.dump`, load it back and score a single incoming run from a repo the model has never seen:

```python
incoming = pd.DataFrame([{
    "repo": "svc-payments-v2", "language": "rust", "runner_os": "windows",
    "branch_type": "feature", "lines_added": 900, "lines_deleted": 300, "files_changed": 14,
    "tests_changed": 0, "dependency_update": 0, "author_tenure_days": 40,
    "author_recent_failures": 3, "hour_of_day": 23, "day_of_week": 4,
    "repo_flaky_tests": 2, "cache_hit": np.nan,
}])
loaded.predict_proba(incoming)[0, 1]
```

```text
risk for the incoming run: 0.98
```

**What just happened?** One object took a raw record with a missing value, an unseen category and no engineered columns, and returned a probability. The record ticks almost every risk box: a big untested change, Rust on Windows, a new author with recent failures, a Friday night run and a missing cache status. Print the pipeline (`print(pipe)`) to see every step. Serving code never needs to know how the features were built.

### Step 7 — Select on validation, report on test (15 min)

Train every candidate on January–August. For each, choose its cost-minimising threshold on validation with `choose_threshold()`, and rank by validation cost per run. The reference candidates are:

| Candidate | What it is |
| --- | --- |
| `majority_baseline` | `DummyClassifier(strategy="prior")`: predicts the base rate for everyone |
| `logreg_raw` | Day 11's model: raw features |
| `logreg_engineered` | + logs, interactions and time flags |
| `logreg_engineered_te` | + `repo` target-encoded instead of one-hot |
| `hgb_raw`, `hgb_engineered` | HistGradientBoosting (learning rate 0.05, 300 rounds, 15 leaves) on raw / engineered features |

```text
### Validation leaderboard (model and threshold selection)

| model | val_roc_auc | val_avg_precision | val_log_loss | threshold | val_cost_per_run |
| --- | --- | --- | --- | --- | --- |
| logreg_engineered_te | 0.701 | 0.442 | 0.482 | 0.25 | 8.064 |
| logreg_engineered | 0.699 | 0.439 | 0.483 | 0.25 | 8.071 |
| hgb_raw | 0.686 | 0.418 | 0.49 | 0.23 | 8.145 |
| hgb_engineered | 0.684 | 0.418 | 0.49 | 0.28 | 8.167 |
| logreg_raw | 0.678 | 0.391 | 0.496 | 0.24 | 8.22 |
| majority_baseline | 0.5 | 0.224 | 0.531 | 0.23 | 8.945 |
```

Now, and only now, open the test set for the baseline, the raw model and the winner, using `evaluate()` from Day 12 with each model's *validation* threshold:

| Model | ROC-AUC | Avg precision | Log loss | Brier | Threshold | Precision | Recall | F1 | Flag rate | Cost / run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority_baseline | 0.500 [0.500, 0.500] | 0.222 [0.207, 0.236] | 0.529 | 0.173 | 0.23 | 0.000 | 0.000 | 0.000 | 0.0% | 8.879 [8.295, 9.439] |
| logreg_raw | 0.711 [0.688, 0.732] | 0.446 [0.408, 0.483] | 0.477 | 0.153 | 0.24 | 0.384 | 0.577 | 0.461 | 33.3% | 7.986 [7.543, 8.448] |
| logreg_engineered_te | 0.725 [0.703, 0.745] | 0.470 [0.431, 0.508] | 0.468 | 0.150 | 0.25 | 0.400 | 0.573 | 0.471 | 31.8% | 7.928 [7.474, 8.360] |

```text
winner: logreg_engineered_te at threshold 0.25
```

`run_project()` writes this report to `labs/week_03/output/week03_eval_report.md`, the winner's plots to `logreg_engineered_te_eval.png` and the fitted pipeline to `build_failure_model.joblib`.

**What just happened?** Read it like a reviewer:

- **Versus the baseline, the model clearly earns its keep.** It costs $7.93 per run against $8.88 for doing nothing, about $0.95 per run, or roughly $9,500 a day at 10,000 runs. It flags about a third of runs, catches 57% of failures, and 40% of its flags are real.
- **Versus the raw model, the gain is small and uncertain.** Engineered features add about 0.014 ROC-AUC and $0.06 per run on test, and the intervals overlap heavily. The validation ranking and the test ranking agree, which is encouraging, but it's not proof. A paired bootstrap of the difference (stretch goal 1) is the right check.
- **The model is at the ceiling.** The true generating process scores about 0.725 ROC-AUC on this test period. The winner matches it. On *this* data there's nothing left to find with these columns. Further progress would need new information, such as which files changed, test history per file or runner health.
- **The linear model won.** Once you hand logistic regression the two interactions and the log transforms, it beats gradient boosting, because the remaining signal is additive in log-odds, as Day 14 suggested. On another dataset boosting could win. Running both is the lesson, not the winner.

### Step 8 — Test the reusable module (3 min)

The reference tests check that `add_features` is row-wise and never needs the label, the interaction features against hand-built rows, that `time_split` is ordered, disjoint and complete and rejects bad dates, that every `build_pipeline` variant fits on raw records (with extra columns and unseen repos) and returns valid probabilities, that a fitted pipeline round-trips through `joblib` with identical predictions, and that unknown model kinds are rejected.

```bash
uv run pytest labs/week_03 -q
```

```text
..........................                                               [100%]
26 passed
```

### Step 9 — Write your eval report (remaining time)

Copy this template to `ml-lab/reports/week03_eval_report.md` and fill it in from *your* results. Keep it to one page; a reviewer should be able to decide "ship or not" from it alone.

```markdown
# Build Failure Predictor — eval report (Week 3)

## 1. Problem and decision
- What is predicted, when, for whom, and what action a flag triggers:
- Cost model (FP / FN / TP / TN) and where the numbers came from:

## 2. Data
- Source and version (dataset file, generator seed):
- Split: train <dates, rows, base rate> | validation <...> | test <...>
- Features used (and any deliberately excluded, with the reason, e.g. leakage):

## 3. Models compared (selected on validation)
| Model | Val ROC-AUC | Val AP | Threshold | Val cost / run |
| --- | --- | --- | --- | --- |
| Majority baseline | | | | |
| Raw logistic regression | | | | |
| <your candidates> | | | | |

Selection rule: <e.g. lowest validation cost per run>. Winner: <name>.

## 4. Test results (opened once)
<table from to_markdown(): baseline vs raw vs winner, with 95% bootstrap CIs>

## 5. Operating point
- Threshold <t> (chosen on validation): flags <x%> of runs, precision <p>, recall <r>.
- Expected saving vs "flag nothing": <$ per run> (<$ per day at N runs/day>).

## 6. Error analysis and features
- Interactions/transforms found, the evidence (residual pivots), and their validation gain:

## 7. Caveats and risks
- Uncertainty (overlapping intervals?), possible leakage checked, calibration, drift risk,
  segments where the model is weak, what would change the decision:

## 8. Next steps
```

## Reflect (15 min)

### Check your understanding

1. Why can a random split hide temporal leakage that a time-based split exposes?
2. Your naive target encoding of `author_id` scores 0.81 ROC-AUC on training data and 0.48 on validation. Explain exactly where the training score comes from, and how cross-fitting fixes it.
3. Why should `SimpleImputer`'s median be learned inside the pipeline rather than computed on the whole dataset first?
4. You suspect 40 different pairwise interactions. Why not just add all 40 and keep those that improve validation ROC-AUC?
5. Name three things the saved pipeline contains besides the model's coefficients.
6. Engineered features improved test ROC-AUC from 0.711 to 0.725, but the confidence intervals overlap. Should you ship the engineered model? What else would you weigh?

<details>
<summary>Answers</summary>

1. With a random split, training includes runs from after the validation runs. A feature that encodes future information then agrees with labels in both splits. With a time split, the model trains only on the past, so such a feature can't help, and the score falls when evaluated on the future.
2. Each training row's encoding includes its own label. With about four runs per author, the mean largely *is* the row's label, so the model learns to read it back. Cross-fitting computes each row's encoding from other folds only, so its own label is never included.
3. Computing it on all rows uses validation and test values (preprocessing leakage), and at serving time you need the *training* median stored with the model anyway. Inside the pipeline, both happen automatically.
4. Testing 40 candidates on validation is a search: some will "improve" by chance, and validation becomes optimistic (Day 13). Use error analysis on out-of-fold training residuals to shortlist a few with evidence, then confirm on validation.
5. Any of: the feature-engineering function, the imputation medians, the missing-indicator layout, scaling means and standard deviations, one-hot category lists, the repo target encodings, and the column order.
6. Probably yes, with honest wording. It wins on validation *and* test, costs the same to serve, and is just as interpretable. But say the gain is small and uncertain. Weigh maintenance (two hand-built interactions to keep correct) and monitoring. Revisit with a paired bootstrap or more data.

</details>

### Week 3 self-assessment

Tick each item you can do *without notes*. For anything you can't, revisit the session in brackets before Week 4. Week 4 puts all of this under experiment tracking, data versioning and CI.

**Workflow and leakage (Day 11)**

- [ ] Frame a prediction problem: what's predicted, when, by whom, and what action it triggers. (Day 11)
- [ ] Apply the "available at prediction time" rule to every feature in a dataset. (Day 11)
- [ ] Explain why we keep three splits, and when to stratify. (Day 11)
- [ ] Build a majority-class and a heuristic baseline, and say what each one proves. (Day 11)
- [ ] Name and give an example of target leakage, train–test contamination, preprocessing leakage and temporal leakage. (Day 11)
- [ ] Screen features for leakage with single-feature ROC-AUC. (Day 11)

**Metrics and evals (Day 12)**

- [ ] Fill in a confusion matrix and compute precision, recall and F1 from it. (Day 12)
- [ ] Explain why accuracy misleads under imbalance, and what average precision's (AP's) no-skill level is. (Day 12)
- [ ] Read a ROC curve, a precision–recall (PR) curve and a reliability diagram. (Day 12)
- [ ] Explain the difference between ranking quality and calibration, with an example that has one but not the other. (Day 12)
- [ ] Derive a Bayes-optimal threshold from a cost matrix, and pick a threshold empirically from a cost curve. (Day 12)
- [ ] Report a metric with a bootstrap confidence interval, and compare two models with a paired bootstrap. (Day 12)

**Generalization (Day 13)**

- [ ] Explain bias, variance and irreducible error, and sketch the capacity curve. (Day 13)
- [ ] Diagnose underfitting, overfitting and noise-limited models from training and validation scores. (Day 13)
- [ ] Explain L1 vs L2 regularization, and translate `C` into scikit-learn 1.10's `alpha`. (Day 13)
- [ ] Run stratified k-fold cross-validation with a pipeline and report mean ± standard deviation. (Day 13)
- [ ] Read a validation curve and a learning curve, and say whether more data would help. (Day 13)
- [ ] Explain why the best tuned score is optimistic and what nested cross-validation measures. (Day 13)

**Trees and ensembles (Day 14)**

- [ ] Compute Gini impurity for a split by hand. (Day 14)
- [ ] Explain why single trees overfit, and how random forests and gradient boosting each fix a different problem. (Day 14)
- [ ] Implement gradient boosting for log loss in about 15 lines. (Day 14)
- [ ] Use early stopping with a held-out slice of training data. (Day 14)
- [ ] Run `RandomizedSearchCV` and explain why random search beats grid search. (Day 14)
- [ ] Explain why impurity importance is biased and how permutation importance differs. (Day 14)

**Features and pipelines (Day 15)**

- [ ] Choose one-hot, ordinal or target encoding for a feature, and explain the target-encoding leak. (Day 15)
- [ ] Use imputation with missing indicators, log transforms and scaling appropriately. (Day 15)
- [ ] Find an interaction feature through out-of-fold residual analysis. (Day 15)
- [ ] Build a `ColumnTransformer` + `Pipeline` that scores raw records, and save and load it. (Day 15)
- [ ] Split by time and explain why that's the honest simulation of deployment. (Day 15)
- [ ] Write a one-page eval report comparing a model with baselines. (Day 15)

### Journal prompt

In `ml-lab/journal/day-015.md`: write a one-paragraph retrospective on Week 3. Which result surprised you most: the 0.997 leak, the class-weight calibration damage, impurity importance ranking noise third, or logistic regression beating gradient boosting? What would you now ask a colleague who shows you a model with a single impressive number? Add three retrieval questions that cover the whole week.

### Study with NotebookLM

Add to your **Week 3** notebook: this session file, your eval report, and scikit-learn's [Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html) and [Target Encoder's internal cross fitting](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html) pages.

Prompts:

1. "Generate a 15-question quiz covering all of Week 3, weighted towards leakage, cost-based thresholds and diagnosing overfitting." Take it, then review your mistakes against the cited passages.
2. "Review my eval report as a sceptical senior engineer. What claims aren't supported by the numbers?"
3. "Create an Audio Overview on how this week's Pipeline and eval report will plug into experiment tracking and CI gates in Week 4."

## Stretch goals (optional)

1. **Paired bootstrap of the feature gain.** Compute a paired 95% CI for the test cost difference between `logreg_engineered_te` and `logreg_raw`. Is the gain significant? Repeat for ROC-AUC.
2. **Time-series cross-validation.** Replace the single validation period with `TimeSeriesSplit(n_splits=5)` over January–October, and re-rank the candidates. Is the ranking stable across folds?
3. **Calibrate the booster.** Wrap `hgb_engineered` in `CalibratedClassifierCV` and check whether its cost improves at the Bayes threshold.
4. **Drift preview.** Generate the drifted dataset (`uv run python -m labs.common.make_ci_dataset --drift --out labs/data/ci_runs_drifted.csv`) and score your saved pipeline on it without retraining. What happens to calibration, the flag rate and cost at your threshold? (Month 3 builds monitoring for exactly this.)

## Further reading

- scikit-learn, [Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html) and [Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html).
- scikit-learn, [Target Encoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html) and the example [Target Encoder's Internal Cross fitting](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html).
- Kuhn and Johnson, [*Feature Engineering and Selection*](https://bookdown.org/max/FES/) (free online): especially the chapters on encoding categorical predictors and detecting interaction effects.
- Kuhn and Silge, [*Tidy Modeling with R*](https://www.tmwr.org/), the chapters on data splitting and resampling. The code is R, but the reasoning about splits and preprocessing is language-independent.
- Sculley et al., [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) (NeurIPS 2015): why "glue code" and training/serving skew are the real costs.
- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml), rules 29–37 on training/serving skew.

## New terms

time-based split, temporal leakage, `TimeSeriesSplit`, one-hot encoding, ordinal encoding, target encoding, cross-fitting, scaling, imputation, missing indicator, log transform, interaction feature, error analysis, residual analysis, date and time features, `ColumnTransformer`, `Pipeline`, deployable artifact, training/serving skew, eval report
