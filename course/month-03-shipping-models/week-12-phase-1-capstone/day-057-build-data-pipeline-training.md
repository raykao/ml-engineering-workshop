# Day 57 — Build: data pipeline, training, tracking

> **Month 3 · Week 12 · Session 57 of 120** · ~2 hours
> **Prerequisites:** Day 56 (your design doc and `evals.yaml`), Days 16–18 (MLflow tracking, registry and DVC), Day 43 (parity), Day 52 (pandera validation)
> **You will leave with:** a one-command pipeline that validates data, trains, exports a release bundle and tracks every run; proof that it reproduces; and a challenger that the gate rejects for three independent, instructive reasons.

## Learning objectives

- **Build** a pipeline in which each stage is a small function with a typed input and output, so a stage can be swapped without touching the others.
- **Validate** input data with a schema before training, and **show** that corrupted data is rejected.
- **Prove reproducibility**: two runs from the same code and data produce the same scores and the same data fingerprint.
- **Log** what you will need in six months: parameters, metrics, the data fingerprint, the git commit, the fitted model and the release bundle.
- **Read** a gate report for a challenger and **separate** quality failures from export failures.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:35 | Learn | Pipeline shape, validation, reproducibility, tracking, what to log |
| 0:35–1:40 | Build | Run the lab; then build your own pipeline against your Day 56 spec |
| 1:40–2:00 | Reflect | Check your understanding + journal + NotebookLM |

Today is project work. The Learn block is short; most of the time is yours. The reference code is there to read and borrow from, but the goal is that *your* pipeline passes *your* spec.

## Warm-up (10 min)

1. You deploy the same container image twice and get identical behaviour. Which two extra things must be pinned for the same to be true of a trained model?
2. A pipeline logs "AUC = 0.71" and nothing else. Six months later someone asks how to reproduce it. What is missing?
3. Why validate data *before* training instead of relying on the model to cope?

<details>
<summary>Answers</summary>

1. The **code and dependency versions** (the lock file, the git commit) and the **data and seeds** (a fingerprint of the exact rows, plus fixed random seeds). The image digest pins the code, but a model is a function of code *and* data.
2. The data version or fingerprint, the git commit, the parameters, the split, the seed, the library versions, and the artifact itself. A single metric is a claim without evidence.
3. A model happily trains on garbage: negative line counts, an unseen category, a shifted column. It will not crash; it will quietly learn something wrong. A schema failure is a cheap, early, loud error.

</details>

## Learn (25 min)

### The pipeline is a chain of small, typed stages

[`pipeline.py`](../../../labs/week_12/pipeline.py) has one function per stage:

| Stage | Function | Output | What guards it |
| --- | --- | --- | --- |
| Validate and split | `validated_splits()` | `Splits` (raw and featurized train/test frames) | pandera schema (`labs/week_11/validation.py`); raises `DataValidationError` |
| Train | `train_sklearn(splits, family)` | a fitted scikit-learn `Pipeline` | seeded; featurization lives *inside* the pipeline |
| Package | `package_bundle(...)` | `model.onnx`, `manifest.json`, `MODEL_CARD.md`, `SHA256SUMS` | the ONNX export is re-run through ONNX Runtime to compute the metrics that go in the manifest |
| Track | `track(...)` | an MLflow run (optionally a registered model version) | parameters, metrics, tags, artifacts |
| Orchestrate | `train_and_package(...)` | a `Candidate` | everything above, in order |

Two design choices are worth copying:

1. **The preprocessing is part of the model.** Imputation and one-hot encoding live inside the pipeline, so what is trained, exported and served is one object. Preprocessing done in a notebook and re-implemented in the service is the most common source of **training-serving skew**, where the model sees different inputs in production than in training.
2. **The bundle is the unit of release.** Everything downstream (the gate, the image, the monitor) takes a bundle path. That is also how you substitute your own model: produce a bundle with the same shape and nothing else needs to change.

> **In production:** the stage boundaries are where you put caches, retries and alerts. A validation failure should page the data owner, not the model owner, and it should fail *this* stage with a message that says which rule broke on how many rows.

### Validation as a gate on the data

The Day 52 schema is reused unchanged. In the lab you corrupt a copy of the data in three ways and watch the schema catch each:

- one `failed` label set to `2` (not 0 or 1),
- five rows with `lines_added = -3`,
- three rows with `runner_os = "plan9"`.

Validation answers "is this data *shaped* like the data I trained on?". It does not answer "is this data *good*?". A schema cannot see a label that is systematically wrong, or a population that is missing. Those are the questions in section 2 of your design doc.

### Reproducibility, concretely

Reproducing a model run needs four ingredients to be pinned, and the lab checks each:

- **Code**: the git SHA, logged as a tag on every run.
- **Dependencies**: `uv.lock`, which also pins the ONNX exporter version recorded in the manifest.
- **Data**: a **fingerprint**, a content hash of the rows (`data_fingerprint`), logged as a parameter. Two frames with the same rows hash the same on any machine, and changing one value changes it.
- **Randomness**: the data generator and the model use fixed seeds.

The check is empirical: run the pipeline twice and compare scores. Do this at least once for *your* pipeline; it is the cheapest test in this whole capstone and it catches hidden nondeterminism early.

> **Where it breaks:** bit-for-bit reproducibility is not always possible. Multi-threaded floating-point reductions, GPU kernels and some library versions give results equal only to a tolerance. Decide in advance what "reproduces" means (here, identical to numerical precision for logistic regression) and write the tolerance down, as you did for ONNX parity.

### What to track

For each run, the lab logs (see `track` in `pipeline.py`):

| Kind | What | Why you will want it |
| --- | --- | --- |
| Params | model family, train/test row counts, decision threshold, **data fingerprint**, spec version | Which exact data and which contract produced this run |
| Metrics | ROC AUC, PR AUC, test rows | The numbers the gate will check |
| Tags | `git_sha`, SHA-256 of `model.onnx` | Link a deployed artifact to the code that built it, and back |
| Model | the fitted pipeline, with an input/output **signature** | Reload it later; know what it expects |
| Artifacts | the whole bundle, plus the `evals.yaml` that was in force | The release candidate and the rules it was judged by |
| Registry | `register_model` under one name | Gives versions and **aliases** (Day 54) a stable home |

Storing the spec with the run matters more than it looks: when a threshold changes next quarter, you can still see what a past model was judged against.

In the MLflow version this repository pins (3.18), scikit-learn models are serialised with **skops** rather than pickle by default (outside Databricks), which is why `track` passes `skops_trusted_types`: skops refuses to load unknown types unless you list them. This is Day 41's lesson applied to your own registry.

## Build (60 min)

### Step 1: run the lab

```bash
uv run python labs/week_12/day_057_build_data_train_track.py
```

It takes a few minutes (three trainings, three MLflow runs). It uses a throwaway SQLite MLflow store under `labs/week_12/output/day57/`.

### Step 2: validation catches corrupted data

Captured output:

```text
clean data problems: none
  caught: failed: isin([0, 1]) (1 failing)
  caught: lines_added: in_range(0, 1000000) (5 failing)
  caught: runner_os: isin(['ubuntu', 'windows', 'macos']) (3 failing)
fingerprint(clean) : c7567c09aa7b
fingerprint(bad)   : 04dd462adcc8
```

The failure messages name the column, the rule and the number of failing rows. The fingerprints differ, which is the point of a fingerprint.

### Step 3: two runs, same result

```text
roc_auc a / b: 0.714 0.714
identical scores: True
```

(`np.allclose` on the test-set probabilities of both runs.)

### Step 4: a second family, tracked in the same experiment

```text
  run_id params.family  metrics.roc_auc  metrics.pr_auc tags.git_sha
0bf237f5        logreg           0.7140          0.4579      ad25cc6
d6817b56        logreg           0.7140          0.4579      ad25cc6
95596958           hgb           0.7043          0.4366      ad25cc6
```

(Run IDs and the SHA differ on your machine.) Open the MLflow UI on the lab's store to see them side by side:

```bash
uv run mlflow ui --backend-store-uri sqlite:///labs/week_12/output/day57/mlflow.db --port 18300
```

### Step 5: the challenger meets the gate

A HistGradientBoosting model has a slightly *lower* AUC (0.704) than logistic regression here. The lab runs it through the gate *as a challenger* to the logistic-regression champion. It fails three checks, for three different reasons:

| Check | Value | Failure type | Reading |
| --- | --- | --- | --- |
| Behavioural: "adding one line moves the score by under 0.01 (99 % of rows)" | 9 of 10 pass | **Model behaviour** | More than 1 % of rows move by at least 0.01 when one line is added. A step-function model (a tree) is a plausible reason: its output jumps where a threshold is crossed. The lab does not isolate the cause. Smoothness is a property you can require, and here the tree does not meet it |
| Parity vs training pipeline | max difference 0.0699; 15.3 % of rows differ by more than 1e-4; label agreement 0.9982 | **Export fidelity** | The ONNX tree ensemble does not reproduce the scikit-learn one. This is the tree gap from Day 43, with the same maximum difference (0.0699): a tree is a step function, so float32 rounding of the inputs flips comparisons on rows sitting at a threshold. Day 43 proved the converter is not at fault by showing scikit-learn disagrees with *itself* on float32-rounded inputs |
| Non-inferior to champion | delta −0.0097, 95 % CI [−0.0163, −0.0029] | **Quality vs champion** | The paired bootstrap shows the challenger is *credibly worse*, not just noisy |

All the *other* checks pass: integrity, size (0.12 MB), AUC and its interval, recall, baseline margin, slices, latency. A challenger can be a fine model, a faithful export, and still not be better; or a good model with a broken export. A gate that reports each failure separately tells you which problem you have.

### Step 6: build your own pipeline

Create `pipeline.py` (or `train.py`) in your `ml-lab` capstone package, using the structure above. Acceptance criteria:

| # | Criterion | How you will demo it |
| --- | --- | --- |
| 1 | One command runs validate, train, export and track | The command and its exit code |
| 2 | A corrupted input is rejected with a message naming the rule and count | The failing output |
| 3 | Two runs give identical scores (or equal within a stated tolerance) | A script or test that compares them |
| 4 | Each MLflow run logs the data fingerprint, git SHA, spec version and bundle | The run's page |
| 5 | A bundle is written with `model.onnx`, `manifest.json`, `MODEL_CARD.md` and `SHA256SUMS` | `ls` of the folder (ONNX export is Day 58; stub the file if you are not there yet) |
| 6 | At least one test per stage | `pytest` output |

Option A: build it by reading the reference and then writing your own version. Option B (your Month 2 PyTorch model): keep the stage shape, and log the model with `mlflow.pytorch.log_model`; for the bundle, use the Day 42 PyTorch exporter in place of `export_sklearn`. Option C: your own data; spend the first half of the hour on the schema and the split.

### Extension tasks

1. Day 43 gave two ways to handle the tree parity gap: train on float32-rounded features, or use a statistical parity policy for trees. Try each in `train_and_package(family="hgb")` and the spec (a per-family parity policy is a *spec change*, so it goes through review). Record what you find, including if it does not work.
2. Add a **time-based split**: train on the earlier 80 % of the runs by timestamp, test on the latest 20 %. Compare AUC and its interval with the random split, and discuss which one the spec should use.
3. Add the `drifted=True` dataset as a second *evaluation* set in the pipeline and log the AUC on it as a metric. What does this number predict, and what does it not?

## Reflect (15 min)

### Check your understanding

1. Why is the data fingerprint a *parameter* rather than a tag, or vice versa? Does it matter?
2. The same logistic regression gives 0.714 twice. Does this prove the pipeline is reproducible on another machine?
3. Why does the challenger's parity failure matter even though its AUC (0.704) clears the floor?
4. Why log `evals.yaml` with every run?
5. Which of the three challenger failures would a plain "AUC ≥ 0.68" gate have caught?

<details>
<summary>Answers</summary>

1. It matters little for storage; both are searchable. A parameter is *input* that defines the run (data, config) and appears in comparison tables, which is where you want to see "same data or not" at a glance. Tags suit descriptive metadata. The important thing is that it is logged at all.
2. No: it shows reproducibility on one machine with one set of library versions. Another machine can use different BLAS kernels or library versions. The lock file reduces that risk; a CI run on a different machine is the real test (Day 59 does exactly this).
3. The service serves the ONNX file, so the *served* model differs from the one you evaluated in training. Metrics computed on the ONNX file happen to be good here, but a 15 % disagreement with the training pipeline means anything you learned from the training object (SHAP values, behaviour analysis) may not transfer.
4. So a past model can always be judged against the rules it was actually held to, and so a later threshold change is visible as a change rather than a rewrite of history.
5. None. The AUC floor and its interval passed. Only the behavioural, parity and champion checks caught anything, which is the argument for having them.

</details>

### Journal prompt

In `ml-lab/journal/day-057.md`: *"What does my pipeline log, and what question about a model from three months ago would I still not be able to answer?"* Add whichever field is missing.

### Study with NotebookLM

Add to your Week 12 notebook:

- this session file and your pipeline code,
- [`pipeline.py`](../../../labs/week_12/pipeline.py) (upload the file),
- the [MLflow Tracking documentation](https://mlflow.org/docs/latest/ml/tracking/) and [MLflow Model Registry documentation](https://mlflow.org/docs/latest/ml/model-registry/) (as URLs).

Prompts to run:

1. "Explain training-serving skew with three concrete causes and how a pipeline design avoids each."
2. "What are the sources of nondeterminism in model training, and which can I eliminate?"
3. "Which of my logged fields would I need to reproduce a run, and which are merely nice to have?"

## Stretch goals (optional)

- Add a `--dvc` or content-addressed cache option so unchanged data skips validation. (Day 18 covers DVC.)
- Log a small **evaluation report** (the gate's Markdown) as an MLflow artifact on every run.
- Write a test that fails if the pipeline's output bundle ever includes a pickle file.

## Further reading

- [MLflow Tracking documentation](https://mlflow.org/docs/latest/ml/tracking/).
- [MLflow Model Registry documentation](https://mlflow.org/docs/latest/ml/model-registry/).
- [pandera documentation](https://pandera.readthedocs.io/en/stable/).
- [skops: persistence documentation](https://skops.readthedocs.io/en/stable/persistence.html).
- Sculley, D. et al. (2015). *Hidden Technical Debt in Machine Learning Systems.* NeurIPS.

## New terms

**Training-serving skew**, **data fingerprint**, **release bundle**, **model signature**, **experiment tracking**, **registered model**
