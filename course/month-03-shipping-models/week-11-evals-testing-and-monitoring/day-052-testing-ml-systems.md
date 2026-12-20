# Day 52 — Testing ML systems: data validation, behavioral tests, the ML Test Score rubric

> **Month 3 · Week 11 · Session 52 of 120** · ~2 hours
> **Prerequisites:** Day 19 (the Month 1 eval gate and data validator), Day 47 (the service), Day 51 (slices and intervals)
> **You will leave with:** a pandera schema that rejects corrupted data with precise messages, a behavioural test suite that catches a bug accuracy cannot see, and an honest ML Test Score for the system you have built so far.

## Learning objectives

- **Explain** why an ML system needs tests for data and behaviour in addition to code, and where each kind of test runs.
- **Write** a declarative data schema with pandera, including column checks and table-level checks, and **verify** it by corrupting data on purpose.
- **Write** minimum-functionality, invariance and directional tests for a tabular model and **interpret** a failure.
- **Score** a system with the ML Test Score rubric (Breck et al., 2017) and **read** the result correctly (the final score is the *minimum* of four sections).

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:45 | Learn | What is different about testing ML, schemas, behavioural tests, the rubric |
| 0:45–1:40 | Build | Run the lab, corrupt data, break the model, score your system |
| 1:40–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Your unit tests pass, the build is green, the container is healthy and the model's AUC is unchanged, but predictions are wrong for one customer segment. Name two places you would look.
2. A deployment pipeline checks "image builds, pod becomes Ready". What does it *not* check about a model?
3. What did the Month 1 `validate_data.py` check, and what does it not do well?

<details>
<summary>Answers</summary>

1. Slice metrics (Day 51) and input data: a feature upstream changed units, an encoding or a category. Also training/serving skew (Day 47's parity checks).
2. Whether the predictions are any good. Readiness proves the process is alive and loaded a file, not that the file contains a sensible model.
3. It checked schema, ranges and missingness with hand-written loops. It works, but the expectations are scattered across code, difficult to reuse in training/serving and report only the first failure.

</details>

## Learn (35 min)

### What is different about testing ML

In ordinary software, behaviour is *written*: you read the code and write tests for the cases you meant. In an ML system, behaviour is *learned* from data: the "logic" lives in the weights and nobody wrote down the cases. A bug can sit in the **data** (a unit change, a new category, a join that quietly drops rows), in the **training code**, in the **model's behaviour** on inputs you did not think of, or in **serving** (preprocessing that differs from training). Code tests alone catch only the last two, and only partly.

Breck et al. (Google, 2017) and the earlier "Hidden Technical Debt in Machine Learning Systems" (Sculley et al., 2015) make the point that the *model* is a small box in a large system, and most production failures are in the surrounding glue and data. The practical consequence for a platform engineer: you need test layers you do not have for stateless services.

| Layer | Question | Needs labels? | Runs |
| --- | --- | --- | --- |
| Data validation | Is this data what the model expects? | No | Training, CI, a sample of live traffic |
| Unit tests (featurisation, losses) | Does this code do what I meant? | No | CI |
| Behavioural tests | Does the model respond sensibly to controlled changes? | No | CI after training |
| Slice and eval tests | Is quality sufficient, overall and on important segments? | Yes | CI gate (Day 19) |
| Parity tests | Does the served artefact match the trained one? | No | CI after export (Days 42–43) |
| Monitoring | Is the live data and quality still OK? | Eventually | Production (Days 50, 53) |

> **In production:** none of these replaces another. Data validation is the cheapest and catches the most; a behavioural test is the only one here that looks *inside* an accuracy number.

### Data validation as a schema

A data **schema** states what each column must look like (type, allowed values, range, nullability) plus properties of the whole table (minimum rows, plausible label rate, missing fraction). **pandera** is a Python library for expressing that as an object you can import and apply anywhere. Three ideas matter:

- **Lazy validation** (`validate(df, lazy=True)`) collects *all* failures rather than stopping at the first, so one CI run tells you everything that is wrong.
- **Column checks** are per column; **table checks** (`checks=[...]` on the schema) are functions of the whole frame. Use table checks for the things that tell you the *dataset* is wrong rather than a row.
- A schema is an **executable contract** between the data producer and the model. Version it. Keep dtype and domain checks strict, but keep numeric bounds as *plausibility* limits (catching unit mistakes such as seconds vs milliseconds), not business rules.

[`validation.py`](../../../labs/week_11/validation.py) defines `CI_RUNS_SCHEMA` and a `validate(df) -> list[str]` helper. (Import it as `import pandera.pandas as pa`, the module path recent pandera versions recommend for pandas data frames.) A module `__main__` validates a dataset from the command line and exits 1 on problems, which is what Day 54's retraining workflow uses as its first gate.

> **Where it breaks:** a schema can only reject what you wrote down. It will not notice that `lines_added` is now 1.6× larger, because every value is still a valid integer. That is *drift*, the subject of Day 53, and why validation and monitoring are separate layers.

### Behavioural tests

Accuracy summarises how a model does on a sample. It does not tell you whether the model has learned the *right things*. **Behavioural testing** (Ribeiro et al., ACL 2020, "CheckList") probes a model with controlled inputs and checks properties that need no label:

- **Minimum functionality test (MFT):** a simple, unambiguous case the model must get right. "A one-line change to a docs file with tests, on a cached Ubuntu build, must score below the base failure rate."
- **Invariance test (INV):** a change that should *not* change the output. Column order, integer vs float encoding of a count, an irrelevant column.
- **Directional expectation test (DIR):** a change that should move the output in a known direction. Ten times more lines added should not *lower* the failure risk; touching tests should not raise it.

CheckList was designed for text models, but the idea transfers to any model: pick perturbations that encode domain knowledge, apply them to *real rows*, and count violations. Two practical points:

1. Tests on a statistical model cannot demand zero violations. A **violation budget** (for example 5% for directional tests) turns "should" into a measurable property, and the budget is itself a decision you document.
2. Tests operate on **raw inputs through the full pipeline** (featurisation included), so they also catch preprocessing bugs. [`behavioral.py`](../../../labs/week_11/behavioral.py) takes any `predict(df) -> probabilities` function; point it at the ONNX Runtime service from Week 10 and you are testing exactly what ships.

### The ML Test Score

Breck, Cai, Nielsen, Salib and Sculley, "What's your ML Test Score? A rubric for ML production systems" ([paper](https://storage.googleapis.com/gweb-research2023-media/pubtools/4156.pdf)), is a checklist of 28 tests in four sections of seven: **Data**, **Model**, **Infrastructure** and **Monitoring**. Scoring is simple:

- 0.5 point for a test that is run **manually** at least once with documented results;
- 1 point for a test that is **automated** and runs repeatedly;
- sum each section, then take the **minimum** of the four as the final score.

| Final score | Meaning (paper's wording, paraphrased) |
| --- | --- |
| 0 | A research project, not a productionised system |
| (0, 1] | Might have serious holes in reliability |
| (1, 2] | A first pass at basic productionisation; needs more investment |
| (2, 3] | Reasonably tested, but more tests and monitoring may be warranted |
| (3, 5] | A strong level of automated testing and monitoring |
| > 5 | Exceptional |

Taking the minimum is the point: a system with perfect infrastructure and no data tests scores badly, because the weakest area is where it will fail. The rubric is most useful as a *prioritised to-do list*, not as a grade. Note that the paper was written in 2017 and focuses on classical supervised systems; treat it as a thorough checklist rather than a complete modern standard.

## Build (60 min)

### Step 1: validation, with deliberate corruption

```bash
uv run python labs/week_11/day_052_testing_ml.py
```

(About 30 seconds.) The first half validates the clean Month 1 data and then breaks it in eight ways, one at a time. A real run printed:

| Corruption | What pandera reported |
| --- | --- |
| none | `clean data: no problems` |
| drop a column | `missing column: tests_changed` |
| hour 24 appears | `hour_of_day: in_range(0, 23) (400 failing)` |
| new runner OS | `runner_os: isin(['ubuntu', 'windows', 'macos']) (400 failing)` |
| counts become floats | `lines_added: dtype('int64') (1 failing)` |
| every label is a failure | `<table>: failure rate outside (0.05, 0.5) (1 failing)` |
| duplicate `run_id` | `run_id: field_uniqueness (200 failing)` |
| 20% of `cache_hit` missing | `<table>: more than 15% of cache_hit is missing (1 failing)` |
| 200-row extract | `<table>: fewer than 1000 rows (1 failing)` |

Two things to notice. Every message names the column or table and the count of failing rows, so the on-call engineer starts from a specific place. And the generator's normal 7% missing `cache_hit` passes by design; a 2% increase would also pass. Missingness is a *threshold* decision, and tightening it (or comparing it with the previous month, Day 53) is a judgement about how much a model depends on that column.

> **Not executed in the reference run:** applying the schema to live serving traffic. The design is to validate a *sample* of requests asynchronously and count failures as a metric (Day 50), rather than adding validation latency to the request path; the Week 10 service already validates the request shape with pydantic.

### Step 2: behavioural tests on two models

The second half trains the Month 1 logistic regression and a gradient-boosting model and runs ten tests on 500 real test rows (base failure rate 0.222):

```
logreg
  PASS MFT tiny safe change scores below the base rate      scores 0.020
  PASS MFT huge untested Windows/Rust change at 23:00 ...   scores 0.999
  PASS INV column order does not matter                     0/500
  PASS INV adding one line moves the score by under 0.01    1/500 (budget 1%)  largest change 0.0181
  PASS DIR a cache hit does not raise risk vs a miss        0/500 (budget 5%)  mean change -0.0325
  ...
hgb
  FAIL INV adding one line moves the score by under 0.01    28/500 (budget 1%)  largest change 0.0639
  PASS DIR a cache hit does not raise risk vs a miss        25/500 (budget 5%)  mean change -0.0161
```

(abridged; run the script for all ten.) What each result teaches:

- **Logistic regression passes all ten.** The one "+1 line" violation in 500 comes from rows with 0 lines added: going from 0 to 1 is a large step on the log scale the model's features use. The budget of 1% absorbs it.
- **Gradient boosting fails "+1 line"** with 28 of 500 rows moving more than 0.01 (largest 0.0639). A tree model is a piecewise-constant function: when a row sits next to a split threshold, one more line can flip a leaf. Is that a bug? It is a *property*, and it is worth knowing before you promise a customer that "small changes give small score changes".
- **The directional tests expose noise in the tree model.** 7, 18, 25 and 24 of 500 rows violate the four directional expectations (mean changes are still in the right direction), all within the 5% budget; the cache-hit test sits at exactly 25/500 = 5%. A model can be right on average and still contradict your expectation on a noticeable fraction of individual rows.

**Mutation test.** To check that the suite can catch bugs, the lab inverts the `cache_hit` column (a classic encoding mistake: 1 means hit in training and miss in serving). Both minimum-functionality tests still pass and so would accuracy on most data. Only the directional test fails: **500 of 500** rows violate it, with the mean change flipping from −0.0325 to +0.0325. This is the strongest argument for behavioural tests: the model is "fine" on every aggregate you checked and quietly wrong about one feature. Planting a bug and checking that your tests fail is called **mutation testing**, and it is how you test the tests.

> **Where it breaks:** behavioural tests encode *your* beliefs. If your belief is wrong ("more tests changed never increases risk" may not hold in a real repository), the test is wrong, not the model. Review expectations with a domain expert and write down the reason beside each test.

### Step 3: score your system with the ML Test Score

The lab then scores the Month 1–3 build-failure predictor *as it ships in this workshop* ([`ml_test_score.py`](../../../labs/week_11/ml_test_score.py): each test has a status and a note, and a unit test checks that every piece of cited evidence exists in the repository):

| Section | Automated | Manual | None | Score |
| --- | --- | --- | --- | --- |
| Data | 2 | 0 | 5 | 2.0 |
| Model | 1 | 3 | 3 | 2.5 |
| Infrastructure | 3 | 2 | 2 | 4.0 |
| Monitoring | 3 | 0 | 4 | 3.0 |

**Final score = minimum = 2.0: "a first pass at basic productionisation".** The sum of the four sections would have been 11.5, which sounds far better and is exactly the misreading the paper's minimum rule prevents.

The weakest section is Data, with five untested items: whether every feature is beneficial (ablation), whether any feature's cost is too high, whether features meet meta-level requirements (policy), privacy controls on the data pipeline, and how fast new features can be added. Some of these are honestly not applicable to a synthetic dataset, but writing "not applicable" is a decision you record, not an omission.

Now do the same for your own work. Copy the check list, mark each of the 28 tests **none / manual / automated**, add a one-line piece of evidence for each, and compute the four section scores. Resist generosity: "I ran it once in a notebook" is manual at best and only if the result is written down.

Pick the **cheapest gain** in your weakest section and do it before Day 54. In the reference run, "models can be rolled back" is a cheap win: Day 54 rehearses a rollback with MLflow aliases.

### Extension tasks

1. Add a fifth directional test for `author_recent_failures` (more recent failures should not lower risk). Run it on both models. What does the tree model do?
2. Add a pandera check that compares `runner_os` proportions with a stored reference within ±15 points. Is that validation or drift detection? Where should it run?
3. Run the behavioural suite against the ONNX model from Day 42 through `onnxruntime`. Does everything pass identically?

## Reflect (15 min)

### Check your understanding

1. Why does pandera's `lazy=True` matter in CI?
2. The inverted-`cache_hit` model has the same accuracy as the original to three decimals. Which test layers would catch it, and which would not?
3. Why is the ML Test Score's final value the *minimum* of the sections and not the sum?
4. A directional test fails on 8% of rows against a 5% budget. List two reasons that are *not* "the model is broken".
5. Why validate raw inputs through the whole pipeline rather than testing the estimator on already-featurised arrays?

<details>
<summary>Answers</summary>

1. It reports every failure in one run, so a developer fixes all of them at once rather than discovering them one pipeline run at a time.
2. A directional (behavioural) test catches it; so would a careful slice or SHAP review. A schema would not (the values are valid), and an aggregate accuracy check would not (it barely moves).
3. Reliability is limited by the weakest area. A strong infrastructure score cannot compensate for untested data, because a failure in the weak area still takes the system down.
4. The expectation may be wrong for part of the data (a real interaction in the domain), or the model has genuine noise (tree split thresholds) for which the budget is set too tight. The budget and expectation are hypotheses to review.
5. Because many bugs are in preprocessing (encodings, scaling, column order, missing-value handling). Testing the estimator alone skips them.

</details>

### Journal prompt

In `ml-lab/journal/day-052.md`: *"Which of the 28 tests would have caught the worst production incident I have seen (in any system)? Which one will I add first?"* Include your four section scores.

### Study with NotebookLM

Add to your Week 11 notebook:

- this session file and your journal entry,
- [`validation.py`](../../../labs/week_11/validation.py), [`behavioral.py`](../../../labs/week_11/behavioral.py) and [`ml_test_score.py`](../../../labs/week_11/ml_test_score.py) (upload the files),
- the [ML Test Score paper](https://storage.googleapis.com/gweb-research2023-media/pubtools/4156.pdf) and the [pandera documentation](https://pandera.readthedocs.io/) (as URLs).

Prompts to run:

1. "Compare the 28 ML Test Score items with the SRE production-readiness checklists I know. Which ones have no analogue in stateless services?"
2. "Give me ten more invariance and directional tests for a loan-approval model and explain the domain belief behind each."
3. "What are the limits of behavioural testing for a model with thousands of input features?"

## Stretch goals (optional)

- Implement a metamorphic test for a model with a natural symmetry (for example, swapping two equivalent runner labels) and discuss what a violation would mean.
- Generate a pandera schema from a good dataset with `infer_schema`, then edit it by hand. What does the inferred schema get wrong?
- Read the "Hidden Technical Debt in Machine Learning Systems" paper and map each debt category to a test in the rubric.

## Further reading

- Breck, E., Cai, S., Nielsen, E., Salib, M., Sculley, D. (2017). *The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction.* IEEE Big Data. ([PDF](https://storage.googleapis.com/gweb-research2023-media/pubtools/4156.pdf))
- Ribeiro, M. T., Wu, T., Guestrin, C., Singh, S. (2020). *Beyond Accuracy: Behavioral Testing of NLP Models with CheckList.* ACL.
- Sculley, D. et al. (2015). *Hidden Technical Debt in Machine Learning Systems.* NeurIPS.
- [pandera documentation](https://pandera.readthedocs.io/).

## New terms

**Data schema**, **lazy validation**, **pandera**, **behavioural testing**, **minimum functionality test (MFT)**, **invariance test**, **directional expectation test**, violation budget, **mutation testing**, **ML Test Score**, training/serving skew
