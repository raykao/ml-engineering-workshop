# Day 11 — The supervised learning workflow

> **Month 1 · Week 3 · Session 11 of 120** · ~2 hours
> **Prerequisites:** Day 10 (logistic regression as a probability model trained by minimising log loss), Day 4 (EDA of the CI-runs dataset)
> **You will leave with:** a first honest build-failure model, a baseline it has to beat, and a tested leakage-screening function you'll reuse for the rest of the course

## Learning objectives

- **Frame** a prediction problem precisely: what is predicted, when, by which system, and what action follows.
- **Apply** the "available at prediction time" rule to decide which columns may be used as features.
- **Explain** why we split data into training, validation and test sets, and when to stratify or split by time.
- **Build** majority-class and heuristic baselines, then train a logistic regression with scikit-learn's `fit` / `predict` API.
- **Diagnose** the four common kinds of data leakage, and implement an automated single-feature screen that catches the most expensive one.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 10 |
| 0:10–0:50 | Learn | Framing, features and labels, splits, baselines, the scikit-learn API, data leakage |
| 0:50–1:45 | Build | First model → "0.997 AUC?!" → find the leak → honest model; write `single_feature_auc()` with tests |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

Answer from memory first, then check.

1. On Day 10 you trained logistic regression by minimising log loss. What does the model output for one example, and how is it turned into a yes/no decision?
2. Why is log loss a better training objective for a classifier than accuracy?
3. Your NumPy logistic regression and scikit-learn's gave almost (but not exactly) the same weights. Name one reason they might differ.
4. On Day 4 you found a "suspicious column" in the CI-runs data. Which one was it, and why was it suspicious?

<details>
<summary>Answers</summary>

1. A probability, $\hat{p} = \sigma(w^\top x + b)$, between 0 and 1. You turn it into a decision by comparing it to a threshold (0.5 by default). Choosing that threshold well is Day 12's main topic.
2. Accuracy is flat almost everywhere (small weight changes rarely flip a prediction), so it has no useful gradient. Log loss is smooth and also rewards *confident correct* probabilities and punishes confident wrong ones.
3. scikit-learn applies regularization by default (a penalty on large weights; Day 13), uses a different optimizer and stopping tolerance, and may scale or handle the intercept differently.
4. `build_duration_sec`. Failed runs had much shorter durations, because a failing job stops early. It is an *outcome* of the run, not something you know before it starts. Today you'll see exactly how much damage it does.

</details>

## Learn (40 min)

### 1. Supervised learning in one picture

**Supervised learning** means learning a function from examples where the right answer is already known. Each **example** (a row) has **features** (the inputs, written $x$) and a **label** (the answer, also called the **target**, written $y$). Training searches for a function $f$ so that $f(x) \approx y$ on the examples you have. The payoff comes later, when you apply $f$ to new rows whose label you don't know yet.

```mermaid
flowchart LR
    A[Historical CI runs<br/>features + label] --> B[Split]
    B --> C[Training set]
    B --> D[Validation set]
    B --> E[Test set]
    C -->|fit| F[Model f]
    D -->|choose model,<br/>threshold, settings| F
    F -->|score once| E
    F -->|deploy| G[New run queued<br/>features only] --> H[Predicted failure<br/>probability] --> I[Action]
```

When the label is a category (fail/pass) the task is **classification**. When it's a number (build duration in seconds) it's **regression**. This week is mostly binary classification: the label is 1 (failed) or 0 (passed), and we call "failed" the **positive class**. "Positive" doesn't mean good. It means "the thing we're trying to detect", the same way a "positive" medical test is bad news.

> **Infra analogy.** Training is a build: data and code go in, an artifact (the fitted model) comes out. Inference is running that artifact. **Where it breaks:** a build is deterministic and correct by construction. A model is only *statistically* correct. It will be wrong on some fraction of inputs, and most of this week is about measuring that fraction honestly.

### 2. Frame the problem before you touch the data

Most failed ML projects don't fail at modelling. They fail at framing: the team predicts something nobody can act on, or something that's only known after the fact. Answer four questions in writing before you write any code.

| Question | Build Failure Predictor answer |
| --- | --- |
| **What** is predicted? | The probability that a GitHub Actions workflow run ends in failure. |
| **When** is it predicted? | At the moment the run is *queued*, before any job starts. |
| **Who** (which system) consumes it? | The CI platform's routing layer (think: a small service called by a workflow-dispatch hook). |
| **What action** follows? | Risky runs get the full test matrix first (fail fast), get scheduled on bigger runners, or trigger a reviewer ping. Low-risk runs take the normal path. |

The "when" and "action" rows constrain everything else. Predicting *at queue time* rules out anything that happens during the run. Having a concrete *action* means every mistake has a price: flagging a run that would have passed wastes runner minutes and a reviewer's attention, and missing a failure costs a developer a red build, a context switch and a re-run. On Day 12 you'll turn those prices into a **cost model** and choose the model's operating point from it. That is the real reason to frame carefully: the business decision, not the algorithm, defines what "good" means.

Also write down what you are *not* predicting: which test will fail, why it failed, or how long the run will take. Each would be a different model with different labels.

> **In production.** Google's *Rules of Machine Learning* opens with "don't be afraid to launch a product without machine learning" and "first, design and implement metrics". Platform teams that ship a simple rule first ("dependency bumps from Dependabot always get the full matrix") learn what the action costs and whether anybody uses it, before investing in a model.

### 3. Features, labels and the "available at prediction time" rule

Here's how the CI-runs columns map to roles:

| Column(s) | Role | Known at queue time? |
| --- | --- | --- |
| `failed` | Label | No. That's the point. |
| `repo`, `language`, `runner_os`, `branch_type` | Categorical features | Yes |
| `lines_added`, `lines_deleted`, `files_changed`, `tests_changed`, `dependency_update` | Numeric features about the change | Yes (from the diff) |
| `author_tenure_days`, `author_recent_failures` | Numeric features about the author | Yes, *if computed as of queue time* |
| `hour_of_day`, `day_of_week` | Time features | Yes |
| `repo_flaky_tests`, `cache_hit` | Environment features | Yes (`cache_hit` is sometimes unknown) |
| `build_duration_sec` | **Leaky** | **No.** Only known after the run finishes. |
| `run_id`, `timestamp` | Identifiers | Yes, but they're bookkeeping, not causes |

The rule that keeps you out of trouble:

> **A feature is legal only if, at the exact moment the prediction is made in production, the value exists and equals what's in your training data.**

Both halves matter. `build_duration_sec` fails the first half: it doesn't exist yet. `author_recent_failures` can fail the *second* half. If a nightly job computes "failures in the last 7 days" and you join that table onto historical runs by author, a run from Tuesday morning might get a count that includes Tuesday afternoon's failures, possibly *including its own*. This is called **point-in-time correctness**. Every training row must see the world exactly as it was when that run was queued.

> **In production.** **Feature stores** (Feast, Databricks Feature Store, SageMaker Feature Store) exist largely to solve point-in-time correctness. They do "as-of" joins, giving each training row the feature values that were current at its timestamp and nothing newer. If you've ever debugged a dashboard that joined on the latest snapshot instead of the snapshot at event time, it's the same bug.

### 4. Train, validation, test: why three splits?

You need data the model has never seen to estimate how it will do on future runs. That estimate is called **generalization** performance. The catch: *every time you use a dataset to make a decision, it stops giving you an unbiased estimate.*

- **Training set** (here 60%). The model's parameters (weights) are fitted on it.
- **Validation set** (20%). You use it to make choices: which features, which model family, which settings, which threshold. Each choice nudges you towards whatever happens to work on *these particular* rows.
- **Test set** (20%), also called the **holdout**. You lock it away and score it **once**, at the end, to report a number you can trust.

If you only had train and test, you'd end up making choices on test, and your "final" number would be optimistic by an amount you can't measure. On Day 13 you'll replace the single validation set with **cross-validation**, which reuses the training data more efficiently. The test set's role doesn't change.

> **Infra analogy.** Training data is your dev environment. Validation is staging, where you try things until they work. Test is the sealed acceptance suite for a release candidate, run once for the sign-off. **Where it breaks:** re-running a software test suite a hundred times doesn't change the code. Looking at a test set a hundred times *does* change your model, because *you* adapt to it. Overfitting to the test set happens in your head, not in the CPU.

**Stratification.** About 22% of runs fail. If you split 20,000 rows at random, chance alone could give a test set with 20.5% failures and a training set with 22.6%. A **stratified split** forces each split to keep the same class mix. It's free, so do it for classification by default. (`train_test_split(..., stratify=y)`.)

**Random vs time-based splits.** A random split assumes the rows are **independent and identically distributed (i.i.d.)**: shuffling them loses nothing. CI runs aren't quite like that. Repos change, runners get upgraded, a flaky test gets fixed in June. In production you always predict the *future* from the *past*. A random split lets the model train on November and get tested on March, which is an easier and less honest exam. Today we use a stratified random split so the mechanics are clear. On Day 15 you'll switch to a **time-based split** (train on January–August, validate on September–October, test on November–December), which is the right default for anything with timestamps.

### 5. Baselines: the numbers any model must beat

A **baseline** is the simplest thing that could possibly work. You need at least two:

1. **Majority-class baseline.** Always predict the most common class: "this run will pass". It's right 77.8% of the time on this data. That's why accuracy alone is a terrible yardstick for imbalanced problems (Day 12 goes deeper). Its ranking quality is coin-flip, because it gives every run the same score.
2. **Heuristic baseline.** The rule a platform engineer would write in an afternoon without ML. Ours: `risk = author_recent_failures + 2 × dependency_update`, flag when `risk ≥ 2`.

If your model can't clearly beat the heuristic, you shouldn't ship it. A model has real operating costs (monitoring, retraining, explaining its decisions) that a five-line rule doesn't.

### 6. The scikit-learn API in five minutes

scikit-learn gives every algorithm the same small interface, which is why you can swap models in one line.

- An **estimator** is any object that learns from data. Its **hyperparameters** (settings you choose, such as regularization strength) go in the constructor.
- `fit(X, y)` learns **parameters** (values the algorithm computes, like the weights) from training data and stores them on the object, in attributes ending in an underscore (`coef_`, `intercept_`).
- `predict(X)` returns hard labels (0/1, using a 0.5 threshold for classifiers).
- `predict_proba(X)` returns one probability column per class; `[:, 1]` is P(failed).
- **Transformers** (scalers, encoders, imputers) have `fit(X)` and `transform(X)`. `fit` learns statistics (means, category lists); `transform` applies them.
- A **Pipeline** chains transformers and a final estimator into one estimator. `pipeline.fit` fits every step on training data only. You'll use one today via a helper. Day 15 explains them properly.

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(alpha=1.0, max_iter=2000)  # hyperparameters
model.fit(X_train, y_train)                         # learns coef_, intercept_
proba = model.predict_proba(X_val)[:, 1]            # P(failed) for each run
labels = model.predict(X_val)                       # proba >= 0.5
```

> **Version note.** In scikit-learn 1.10 (the version this course uses), `LogisticRegression`'s regularization strength is `alpha`. Older code and most tutorials use `C`, which is the *inverse*: `C = 1 / alpha`. `C` still works but is deprecated. Bigger `alpha` (smaller `C`) means stronger regularization.

To compare models today you'll use **ROC-AUC** (Area Under the Receiver Operating Characteristic Curve). For now, one interpretation is enough: *it's the probability that a randomly chosen failing run gets a higher score than a randomly chosen passing run.* 0.5 is a coin flip; 1.0 is perfect ranking. It doesn't depend on any threshold, which makes it a good first yardstick. Day 12 covers it properly, along with metrics that do depend on a threshold.

### 7. Data leakage, in depth

**Data leakage** is when information that won't be available at prediction time, or that comes from the data you're evaluating on, gets into training. The result is a model that looks great offline and disappoints (or fails outright) in production. It is the single most expensive mistake in applied ML because it's silent: nothing crashes, and the metric goes *up*.

There are four kinds to know.

| Kind | What happens | CI-flavoured example | How to catch it | Fix |
| --- | --- | --- | --- | --- |
| **Target leakage** | A feature is a consequence or a proxy of the label. | `build_duration_sec`; a `retry_count` column; a `status_badge` scraped after the run. | A single feature predicts suspiciously well; a feature name that sounds like an outcome. | Drop it. Then audit *how* every feature is produced. |
| **Train-test contamination** | The same (or near-duplicate) examples appear in both training and evaluation data. | Re-runs of the same commit land in train *and* test; a dataset was built by concatenating two exports that overlap. | Check ID overlap and exact-duplicate rows across splits. | De-duplicate before splitting; split by group (e.g. by commit or by PR) so all re-runs stay together. |
| **Preprocessing leakage** | A data-dependent step (scaling, imputing, feature selection, target encoding) was fitted on all the data before splitting. | Imputing missing `cache_hit` with the median of the *whole* dataset; picking "the 20 best features" using all rows. | Read the code: is any `fit` called before the split? | Put every data-dependent step inside a `Pipeline` and fit it on training data only. |
| **Temporal leakage** | Training data includes information from after the prediction time, or the model trains on the future to predict the past. | Random split across a year with a mid-year process change; a 7-day failure count that includes the current day. | Is every training timestamp before every test timestamp? Are aggregates computed "as of"? | Time-based splits; point-in-time-correct feature computation. |

The second and third kinds are sneaky because each step looks reasonable on its own. Preprocessing leakage is usually small for a scaler on 20,000 rows. It's catastrophic for feature selection, as you'll show in the lab: selecting features from 5,000 columns of *pure random noise* using all rows produces a cross-validated ROC-AUC of about 0.72. That's higher than your honest model on real data.

#### Horror stories (all real)

- **Science at scale.** Kapoor and Narayanan surveyed ML-based science and found leakage-related errors in 17 fields, affecting 329 papers. In one field (civil-war prediction), every paper that claimed complex ML models beat logistic regression failed to reproduce once the leakage was fixed. Their taxonomy of leakage types is worth reading in full (see Further reading).
- **COVID-19 imaging.** A 2021 systematic review in *Nature Machine Intelligence* screened 2,212 studies on detecting COVID-19 from chest X-rays and CT scans. It kept 62 for detailed review and found **none** of the models were of potential clinical use, largely because of methodological flaws. These included "Frankenstein" datasets assembled from public sources that contained the same images more than once (train-test contamination), and datasets where the "healthy" controls came from a different population (children's scans), so a model could learn to tell children from adults instead of COVID from not-COVID.
- **The hospital in the pixels.** Zech et al. (2018) showed that a pneumonia detector trained on chest X-rays from several hospitals could also tell *which hospital* an image came from, and that pneumonia rates differed by hospital. Part of what looked like medical skill was recognising the scanner and the markers stamped on the image. Its performance dropped on hospitals it hadn't seen.
- **Patient IDs that predict cancer.** In the KDD Cup 2008 breast-cancer competition, the winning team (Rosset, Perlich and colleagues) noticed that patient ID numbers were predictive. The data had been assembled from different sources whose ID ranges correlated with the label. A useless-in-production "feature" carried real signal in the competition data.

The common thread: the leak was *in how the data was collected*, not in the modelling code. That's why the defence is a habit, not a library.

#### The leakage smell test

Stop and investigate if any of these happen:

1. The model is far better than any baseline or published result (here: anything above about 0.75 ROC-AUC should make you nervous, and 0.99 should set off alarms).
2. One feature dominates: it carries most of the model's weight or importance.
3. A feature's name describes something that happens *after* the prediction (`duration`, `status`, `resolved_at`, `closed_by`, `retry`, `final_*`).
4. Offline metrics are great but online metrics (after deployment) are much worse.

> **In production.** Leakage often shows up as training/serving skew. The training pipeline computes a feature from a data warehouse table that is updated *after* the event, while the serving path computes it from live data. The model learned from values it will never see at inference time. The fix is the same as for point-in-time correctness: one feature definition, computed the same way for training and serving.

A cheap automated screen catches the most expensive form, target leakage: **single-feature AUC screening.** Score each column *on its own* as if it were a model, and flag any column whose ROC-AUC is near 1.0 (or near 0.0, which is just as predictive with the sign flipped). On real, noisy labels like CI failures, no honest single feature gets anywhere near that. You'll write this function today and keep it in your toolbox.

## Build (55 min)

You'll reproduce the whole workflow in your `ml-lab` repo. The reference solution is [`labs/week_03/day_011_supervised_workflow.py`](../../../labs/week_03/day_011_supervised_workflow.py), with reusable helpers in [`labs/week_03/workflow.py`](../../../labs/week_03/workflow.py) and [`labs/week_03/leakage.py`](../../../labs/week_03/leakage.py), and tests in [`labs/week_03/test_workflow_and_leakage.py`](../../../labs/week_03/test_workflow_and_leakage.py). Try each step yourself first, then compare.

To see the end state before you start, run the reference from the workshop repository root:

```bash
uv run python labs/week_03/day_011_supervised_workflow.py
```

It finishes in a few seconds. Each step below quotes the output you should see (your numbers should match to about ±0.005 if you use the same seed and split sizes).

### Step 1 — Load the data and write down the framing (5 min)

Create `day_011_supervised_workflow.py` (percent format, `# %%` cells) and paste the framing table from Learn §2 into a markdown cell at the top. Then load the data:

```python
from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import (
    CATEGORICAL_FEATURES, ID_COLUMNS, LEAKY_COLUMNS, NUMERIC_FEATURES, TARGET,
)

df = load_ci_runs()
print(f"rows={len(df):,}  columns={df.shape[1]}  failure rate={df[TARGET].mean():.1%}")
```

Expected:

```text
rows=20,000  columns=19  failure rate=22.2%
ID columns: ['run_id', 'timestamp']
Leaky columns (known only after the run): ['build_duration_sec']
Features available at queue time: 15
```

**What just happened?** You named every column's role *before* modelling. In a real project, `LEAKY_COLUMNS` wouldn't be handed to you. You'd build that list by walking through each column with whoever owns the data, asking "when does this value get written?"

### Step 2 — Split 60 / 20 / 20, stratified (5 min)

Write a `three_way_split(df, val_size=0.2, test_size=0.2, seed=42)` function that calls `train_test_split` twice. The subtle part: the second call splits the *remaining* 80%, so the validation fraction must be rescaled to `0.2 / 0.8 = 0.25`.

```python
from sklearn.model_selection import train_test_split

def three_way_split(df, *, val_size=0.2, test_size=0.2, stratify_col="failed", seed=42):
    rest, test = train_test_split(df, test_size=test_size,
                                  stratify=df[stratify_col], random_state=seed)
    train, val = train_test_split(rest, test_size=val_size / (1 - test_size),
                                  stratify=rest[stratify_col], random_state=seed)
    return train, val, test
```

Expected:

```text
train rows=12,000  failure rate=0.222
val   rows= 4,000  failure rate=0.222
test  rows= 4,000  failure rate=0.222
```

**What just happened?** Stratification kept the failure rate identical across all three splits. From now on, treat `test` as sealed: don't print it, plot it or peek at it until Step 9.

### Step 3 — Baselines (5 min)

```python
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

majority = DummyClassifier(strategy="most_frequent").fit(train[NUMERIC_FEATURES], y_train)

def heuristic_risk(frame):
    return frame["author_recent_failures"] + 2 * frame["dependency_update"]
```

Score the majority baseline with `predict` (accuracy) and `predict_proba` (ROC-AUC). For the heuristic, use the raw `heuristic_risk` score for ROC-AUC and `score >= 2` for accuracy. Expected:

```text
majority class   accuracy=0.778  ROC-AUC=0.500
heuristic rule   accuracy=0.612  ROC-AUC=0.600
```

**What just happened?** The "always pass" model has 77.8% accuracy and zero usefulness: it never flags anything. The heuristic has *lower* accuracy but real ranking ability (0.600). That's your first hint that accuracy is the wrong yardstick here.

### Step 4 — Your first model: logistic regression (10 min)

Logistic regression needs numbers, so categorical columns must be **one-hot encoded** (one 0/1 column per category), numeric columns need missing values filled (**imputation**) and should be on comparable scales (**standardization**: subtract the mean, divide by the standard deviation). Wrap it all in a Pipeline so each step learns only from training data:

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def make_logreg(numeric, categorical, *, alpha=1.0, l1_ratio=0.0):
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("pre", pre),
                     ("model", LogisticRegression(alpha=alpha, l1_ratio=l1_ratio, max_iter=2000))])

X_cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES
model = make_logreg(NUMERIC_FEATURES, CATEGORICAL_FEATURES).fit(train[X_cols], y_train)
val_proba = model.predict_proba(val[X_cols])[:, 1]
```

(The reference `make_logreg` also handles an empty numeric or categorical list.) Expected:

```text
logistic (honest) accuracy=0.779  ROC-AUC=0.673
first five probabilities: [0.169 0.116 0.244 0.149 0.247]
```

**What just happened?** ROC-AUC rose from 0.600 (heuristic) to about 0.67. Accuracy barely moved from the majority baseline, because at a 0.5 threshold the model almost never says "fail": most predicted probabilities are in the 0.1–0.3 range. Hold that thought for Day 12. Is 0.67 good? For noisy real-world events like build failures, it's typical. The generator behind this dataset adds label noise on purpose, so *nothing* honest gets close to 1.0.

### Step 5 — Add one more column… (3 min)

Train the same pipeline with `build_duration_sec` added to the numeric features:

```text
logistic (+duration) accuracy=0.976  ROC-AUC=0.997   <-- whoa
```

**What just happened?** You went from 0.67 to 0.997 by adding one column. If someone on your team posted that in a PR, the right response would be "what did you leak?", not "ship it".

### Step 6 — Investigate (10 min)

Use three lenses.

**(a) The coefficients.** Because the features are standardized, coefficient sizes are roughly comparable:

```python
names = leaky.named_steps["pre"].get_feature_names_out()
coefs = leaky.named_steps["model"].coef_[0]
```

```text
largest coefficients (standardized features):
  num__build_duration_sec          -7.31
  num__files_changed               +1.92
  cat__branch_type_dependabot      +0.38
  cat__branch_type_main            -0.37
  cat__runner_os_ubuntu            -0.29
```

Duration's weight is nearly four times the next one, and negative: short runs fail. `files_changed` jumped to +1.92 because duration also grows with the number of files. Once the model knows the duration, knowing the files changed tells it whether that duration was "short for this size of change". That's a classic sign of a model exploiting a leak.

**(b) A single-feature screen.** Now write the reusable function. For each column, use the column itself as the score and compute ROC-AUC against the label. Report `strength = max(auc, 1 - auc)` so a perfectly *inverted* feature also stands out. Two details make it robust:

- Fill missing numeric values with the median (otherwise `roc_auc_score` fails on NaN).
- Encode categorical columns as the mean label of their category, computed **out-of-fold** (each row's value comes from the *other* folds). Without that, a unique ID column would score a perfect AUC simply by memorising each row's own label. That's a preview of the target-encoding trap you'll meet on Day 15.

```python
def single_feature_auc(X, y, *, n_splits=5, seed=0):
    rows = []
    for col in X.columns:
        s = X[col]
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            values = s.astype(float)
            values = values.fillna(values.median()).to_numpy()
        elif pd.api.types.is_datetime64_any_dtype(s):
            values = s.astype("int64").to_numpy(dtype=float)
        else:
            values = _out_of_fold_target_mean(s, y, n_splits, seed)
        auc = roc_auc_score(y, values)
        rows.append({"feature": col, "auc": auc, "strength": max(auc, 1 - auc)})
    return pd.DataFrame(rows).sort_values("strength", ascending=False, ignore_index=True)
```

See [`leakage.py`](../../../labs/week_03/leakage.py) for the full version, including `_out_of_fold_target_mean` and `flag_suspicious_features(X, y, threshold=0.8)`. Run it on every non-label column of the training set:

```text
single-feature AUC screen (top 6):
               feature   auc  strength        kind
    build_duration_sec 0.010     0.990     numeric
author_recent_failures 0.581     0.581     numeric
           lines_added 0.566     0.566     numeric
    author_tenure_days 0.438     0.562     numeric
           branch_type 0.561     0.561 categorical
     dependency_update 0.555     0.555     numeric

flagged: ['build_duration_sec']
```

One column at 0.99 strength; the next best honest feature at 0.58. That gap is the signature of target leakage.

**(c) A plot.** The script saves `labs/week_03/output/day011_duration_by_label.png`: two histograms of duration, one per label. Failed runs cluster at short durations because they stop early. Duration is an *effect* of failure, not a cause, and it doesn't exist at queue time.

**Now write tests.** In `test_workflow_and_leakage.py`, build a toy DataFrame with a near-copy of the label, an inverted copy, pure noise, a unique-ID string column and a column with NaNs. Assert that the two leaks rank first, that the inverted one has `auc < 0.01` but `strength > 0.99`, and that the unique ID is *not* flagged. Add tests that the CI data flags exactly `["build_duration_sec"]`, and that `three_way_split` gives the right sizes, keeps the failure rate within ±0.01 and never puts the same `run_id` in two splits. Then run:

```bash
uv run pytest labs/week_03/test_workflow_and_leakage.py -q
```

```text
........                                                                 [100%]
8 passed
```

**What just happened?** You turned a one-off investigation into a reusable guardrail. On Day 19 a check like this becomes a data-validation step in CI, so a leaky column added by someone else fails the build before anybody trains on it.

### Step 7 — Check the other kinds of leakage (5 min)

Write two more small helpers: `count_overlap(a, b, columns)` (how many rows of `b` have values in `columns` that also appear in `a`) and `is_time_ordered(earlier, later)`.

```text
run_id overlap train/test: 0
exact duplicate feature rows train/test: 0
random split is time-ordered? False
```

**What just happened?** No contamination: no shared runs and no duplicate feature rows. But the random split is *not* time-ordered. The model trains on December runs and is tested on February runs. That's fine for learning the mechanics today, and exactly what Day 15's time-based split fixes.

### Step 8 — Preprocessing leakage on pure noise (7 min)

This one is worth seeing with your own eyes. Make 1,000 rows of 5,000 random features with random labels. There is nothing to learn.

```python
rng = np.random.default_rng(0)
X_noise = rng.normal(size=(1_000, 5_000))
y_noise = rng.integers(0, 2, size=1_000)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

# WRONG: choose features using all rows, then cross-validate
selected = SelectKBest(f_classif, k=20).fit(X_noise, y_noise).transform(X_noise)
wrong = cross_val_score(LogisticRegression(max_iter=1000), selected, y_noise, cv=cv, scoring="roc_auc")

# RIGHT: selection happens inside the pipeline, refitted on each training fold
right_pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
right = cross_val_score(right_pipe, X_noise, y_noise, cv=cv, scoring="roc_auc")
```

Expected:

```text
select-then-split (leaky):  ROC-AUC=0.716
select-inside-pipeline:     ROC-AUC=0.490
```

**What just happened?** Out of 5,000 noise columns, some correlate with the labels *by chance*. Choosing them with all the rows, including the rows later used for evaluation, bakes that chance correlation into every fold. Pure noise "beat" your real model. Inside a pipeline, selection only sees each fold's training rows, and the honest answer (≈0.5, no signal) comes back. The lesson generalizes: any step that looks at the data, including humans eyeballing plots of the full dataset to pick features, has to happen on training data only.

### Step 9 — Open the test set, once (3 min)

```text
FINAL honest model on test: ROC-AUC=0.682  accuracy=0.785
```

**What just happened?** The test score (0.682) is close to validation (0.673). The difference is noise: on Day 12 you'll put a confidence interval of roughly ±0.02 around numbers like these. If you re-ran with a different random seed for the split you'd see anything from about 0.68 to 0.71. That spread is a reminder to report uncertainty, not just a single number.

Commit your script and tests to `ml-lab`.

## Reflect (15 min)

### Check your understanding

1. In one sentence each, state the what / when / who / action framing for the Build Failure Predictor.
2. A teammate proposes adding `queue_wait_seconds` (time between the run being queued and the first job starting) as a feature. Is it legal? What would you ask before deciding?
3. Why does a stratified split matter more for a 2% failure rate than for a 50% one?
4. Your model scores 0.91 ROC-AUC on validation and 0.69 after deployment. List three hypotheses, at least two of them leakage-related.
5. Why did the single-feature screen encode categorical columns *out-of-fold*? What would a unique `run_id` string have scored otherwise?
6. Which kind of leakage is "fit a `StandardScaler` on the whole dataset, then split"? Why is it usually small for scaling but large for feature selection?

<details>
<summary>Answers</summary>

1. *What:* probability that a workflow run fails. *When:* at queue time, before any job starts. *Who:* the CI platform's routing layer. *Action:* risky runs get the full matrix first, bigger runners or a reviewer ping.
2. It depends on *when* the prediction is made. If you predict at queue time, the wait hasn't happened yet, so it's illegal. If you predict at job start, it's legal, but then ask whether wait time is affected by something that also predicts failure, and make sure it's computed the same way in training and serving.
3. With 2% positives, a 4,000-row test set has about 80 failures. Random variation could easily give 60 or 100, which changes every metric. Stratification removes that source of variance. At 50% the relative fluctuation is tiny.
4. (a) Target leakage: a feature isn't available, or has a different value, at serving time. (b) Temporal leakage: a random split hid a shift over time, or features were computed with future data. (c) Contamination: re-runs or duplicates in both splits. (d) Not leakage: real drift since training (Month 3).
5. With in-sample encoding, each unique ID's "category mean" is that row's own label, giving a perfect AUC of 1.0 for a useless column. Out-of-fold encoding gives unseen IDs the fold's base rate, so the score is ≈0.5.
6. Preprocessing leakage. A scaler learns two numbers per column (mean and standard deviation), which barely change between 80% and 100% of 20,000 rows. Feature selection makes a *discrete choice using the labels*, so it can pick columns whose only merit is chance correlation with the evaluation rows.

</details>

### Journal prompt

Think of a system you've run in production (an autoscaler, an alerting rule, a capacity forecast). Which signal would have been "leaky" if you'd tried to predict an incident from it, because it's only known after the incident starts? How would you have detected that before deploying?

### Study with NotebookLM

Add to your **Week 3** notebook: this session file; the scikit-learn [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html) page; Kapoor and Narayanan, [Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048).

Prompts:

- "Using Kapoor and Narayanan's taxonomy, classify each leakage example in my Day 11 notes and suggest one I haven't considered for a CI-failure dataset."
- "Quiz me with 8 short scenarios. For each, I'll say whether a feature is legal at prediction time and which leakage type applies."
- "Explain why a test set must be used only once, as if to a site reliability engineer, and point out where the analogy to a software test suite breaks."

## Stretch goals (optional)

1. **Group-aware splitting.** Real CI data has re-runs of the same commit. Add a synthetic `commit_sha` column (e.g. reuse each value for 1–3 rows), then compare `train_test_split` with `GroupShuffleSplit`. Use `count_overlap(train, test, ["commit_sha"])` to prove the grouped split has no shared commits.
2. **Make the screen catch subtler leaks.** Add a column that is `build_duration_sec` plus heavy noise (so its single-feature strength is around 0.75). Does your 0.8 threshold catch it? What would you add to the screen? (Hint: compare model ROC-AUC with and without each feature.)
3. **Point-in-time features.** Recompute `author_recent_failures` yourself as a rolling 7-day count of *previous* failures per repo (use `groupby` + `rolling` on `timestamp`, `closed="left"`). Then compute it the wrong way (including the current row) and measure how much the leaky version inflates ROC-AUC.

## Further reading

- scikit-learn, [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html): inconsistent preprocessing, data leakage, randomness.
- Kapoor and Narayanan, [Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048) (2022): eight types of leakage, and 329 affected papers.
- Roberts et al., [Common pitfalls and recommendations for using machine learning to detect and prognosticate for COVID-19 using chest radiographs and CT scans](https://www.nature.com/articles/s42256-021-00307-0), *Nature Machine Intelligence* (2021).
- Zech et al., [Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002683), *PLOS Medicine* (2018).
- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml): framing, baselines, and training/serving skew.
- MLU-Explain, [The Importance of Data Splitting](https://mlu-explain.github.io/train-test-validation/): interactive train/validation/test explainer.

## New terms

supervised learning, example, feature, label (target), classification, regression, positive class, cost model, point-in-time correctness, feature store, generalization, training set, validation set, test set (holdout), stratified split, independent and identically distributed (i.i.d.), time-based split, baseline, majority-class baseline, heuristic baseline, estimator, hyperparameter, parameter, transformer (scikit-learn), Pipeline, ROC-AUC, one-hot encoding, imputation, standardization, data leakage, target leakage, train-test contamination, preprocessing leakage, temporal leakage, training/serving skew, single-feature AUC screening
