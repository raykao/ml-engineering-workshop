# Day 17 — MLflow Models and the Model Registry

> **Month 1 · Week 4 · Session 17 of 120** · ~2 hours
> **Prerequisites:** Day 16 (an MLflow experiment with eight sweep runs, each with a logged model)
> **You will leave with:** a registered `build-failure-predictor` with three versions, a `champion` alias that moved only after a scripted comparison, and the champion served over a Representational State Transfer (REST) endpoint you have called with `curl`.

## Learning objectives

- **Explain** what an MLflow Model is: the `MLmodel` file, flavors, the `pyfunc` interface, signatures, input examples and captured environments.
- **Register** a model, create versions, and manage aliases (`champion`, `challenger`, `previous`) and tags.
- **Load** a model by alias and explain how alias-based loading separates deployment from promotion.
- **Implement** a promotion decision as code: compare a challenger with the champion on held-out data, with tolerances and a bootstrap confidence interval.
- **Serve** a registered model as a REST endpoint with `mlflow models serve`, and call it in both JavaScript Object Notation (JSON) request formats.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 16 |
| 0:10–0:50 | Learn | MLflow Model format, serialization, signatures, environments, the registry and aliases, promotion, serving |
| 0:50–1:45 | Build | Register, inspect, load by alias, run a champion/challenger comparison, serve and `curl` |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. In MLflow 3, what is a *logged model*, and how is it linked to the run that produced it?
2. Why did Day 16 choose the best run on validation data, and keep the test split untouched?
3. Two of yesterday's runs scored validation precision–recall area under the curve (PR-AUC) of 0.4539 and 0.4532. Would you call one better? What would you need to know?

<details>
<summary>Answers</summary>

1. A logged model is a first-class object with its own identifier (ID, `m-…`) and Uniform Resource Identifier (URI, `models:/m-…`), created by `mlflow.<flavor>.log_model(...)`. It records `source_run_id`, the run that created it, and can carry its own metrics (logged with `model_id=`). It's stored under the experiment's `models/` folder, not inside the run's artifacts.
2. Validation is used for choices: model family, hyperparameters, threshold. Every choice leaks a little information, so the validation score of the winner is optimistic (the winner's curse). The test split gives an unbiased estimate of the one model you finally pick. Today it's what the champion/challenger comparison runs on.
3. Not without an estimate of the noise. With 4,000 rows, a difference of 0.0007 is far inside the sampling noise. Today you'll measure that noise with a bootstrap.

</details>

## Learn (40 min)

### From "a run" to "a deployable thing"

Yesterday's runs ended with a fitted scikit-learn `Pipeline` object in memory, plus a copy logged to MLflow. To *deploy* it, someone else's process has to load it on another machine, maybe months later, and get the same predictions. That takes four things, and they map neatly onto a container image:

| Needed to reproduce predictions | Container analogy | In an MLflow Model |
| --- | --- | --- |
| Learned parameters (weights) | Compiled binary | `model.skops` (or `model.pkl`, `model.pt`, …) |
| Code that uses them | Entrypoint | The **flavor**'s loader, plus any custom code |
| Library versions | Base image + lockfile | `requirements.txt`, `python_env.yaml`, `conda.yaml` |
| Input/output contract | Application programming interface (API) spec (OpenAPI) | The **signature** and an **input example** |

An **MLflow Model** is a directory that bundles all four, described by a YAML (YAML Ain't Markup Language) file called `MLmodel`. Here's the top of the one you'll download today, slightly trimmed:

```yaml
flavors:
  python_function:
    env: {conda: conda.yaml, virtualenv: python_env.yaml}
    loader_module: mlflow.sklearn
    model_path: model.skops
    predict_fn: predict_proba
    python_version: 3.12.3
  sklearn:
    serialization_format: skops
    sklearn_version: 1.10.0
    skops_trusted_types: [labs.week_04.pipeline.add_features, numpy.dtype]
mlflow_version: 3.18.2
model_id: m-76ef065242a84d25b6d686e836f2fb95
signature:
  inputs: '[{"type": "string", "name": "repo", "required": true}, ...
            {"type": "long", "name": "lines_added", "required": true}, ...
            {"type": "double", "name": "cache_hit", "required": false}]'
  outputs: '[{"type": "tensor", "tensor-spec": {"dtype": "float64", "shape": [-1, 2]}}]'
```

### Flavors and `pyfunc`

A **flavor** is a convention for saving and loading one kind of model. The `sklearn` flavor knows how to load a scikit-learn estimator and give it back to you as a real `Pipeline` (`mlflow.sklearn.load_model`). There are flavors for XGBoost, PyTorch, Transformers, ONNX (Open Neural Network Exchange) and more.

Every built-in flavor also writes a second, generic flavor: **`python_function`**, usually called **pyfunc**. Pyfunc is MLflow's universal interface. Whatever the framework, `mlflow.pyfunc.load_model(uri).predict(dataframe)` works. That's what lets one serving tool, one batch-scoring job or one Spark user-defined function handle any model. It's the equivalent of every image exposing the same port and health check.

What pyfunc's `predict` calls is configurable. By default the sklearn flavor calls `predict`, which returns hard 0/1 labels. Our consumers need probabilities so they can apply the cost-based threshold, so the labs log with `pyfunc_predict_fn="predict_proba"`. Pyfunc then returns an array of shape `(n, 2)`, the probabilities of pass and fail. Decide this deliberately. Changing it later changes your API.

### Serialization, and why MLflow now refuses some models

Weights have to be written to disk somehow. Python's default, **pickle**, can serialise almost anything, but *loading a pickle runs arbitrary code*. A model file from an untrusted source is effectively an executable. (Day 41 covers this supply-chain risk properly.)

MLflow 3.18 therefore saves scikit-learn models with **skops** by default. Skops stores objects in a format that loads only the types you allow-list. In practice:

- At *save* time, MLflow refuses a model containing types it doesn't trust by default. Our pipeline contains a custom function (`add_features`), and tree models contain internal classes. The labs pass `skops_trusted_types=[...]` to `log_model`. Find the needed list with `skops.io.get_untrusted_types(data=skops.io.dumps(pipe))` and *read it* before trusting it.
- The trusted types are recorded in `MLmodel` and reused at load time, so consumers don't have to repeat them.
- Custom code is referenced by import path (`labs.week_04.pipeline.add_features`), not copied. Whoever loads the model must be able to import that module. Locally this just works. In a Docker image you must ship the package too. Keep feature code in an installable package, not a notebook.

### Signatures and input examples

A **model signature** is the model's input and output schema: column names, types and whether each is required. MLflow infers it from sample data (`infer_signature(X_val, pipe.predict_proba(X_val))`) and **enforces** it at prediction time:

- a missing required column → error,
- a value that can't be safely converted (the string `"lots"` for `lines_added`) → error,
- extra columns → dropped with a warning.

Note `cache_hit` above: `"required": false`, because the validation data contained missing values for it. Integer columns are typed `long`, and a JSON `null` in a `long` column would fail, so a signature inferred from a sample with no missing values can be stricter than production traffic. Infer signatures from realistic data.

An **input example** is a few real rows saved next to the model (`input_example.json`, plus `serving_input_example.json` in the REST request format). It's documentation that can't go stale, because MLflow validates it against the model when you log it.

> **In production:** treat the signature as a public API contract. Adding a required column is a breaking change for every caller, just like adding a required field to an API request. Version and announce it.

### Capturing the environment

A model trained with scikit-learn 1.10 may not load, or may silently behave differently, under 1.8. MLflow writes the environment next to the weights: `requirements.txt` for pip, `python_env.yaml` (Python version + build tools) for virtualenv/uv, and `conda.yaml`.

By default MLflow *infers* requirements. In 3.18, if it detects a uv project it exports your **entire** `uv.lock`. For this repository that means 237 pinned packages, including Jupyter and DVC (Data Version Control). The labs pass an explicit, pinned `pip_requirements` list instead, giving a five-line `requirements.txt`:

```text
mlflow==3.18.2
scikit-learn==1.10.0
pandas==3.1.2
numpy==2.5.5
skops==0.16.0
```

Smaller environments build faster, have fewer vulnerabilities and conflict less. When you serve the model, `--env-manager` decides what to do with this file:

- `local`: reuse the current environment. Fast, used in today's lab.
- `virtualenv` or `uv`: build a fresh, isolated environment from it. Reproducible.
- `conda`: use conda.

### The Model Registry: versions, aliases, tags

The **Model Registry** is a catalogue of named models. If you know container registries, you already know most of it:

| Registry concept | Container registry analogy | Notes |
| --- | --- | --- |
| **Registered model** `build-failure-predictor` | Repository `myorg/api` | Has a description and tags |
| **Model version** 1, 2, 3, … | Image digest | Immutable; points at one logged model (`source: models:/m-…`) and its run |
| **Alias** `@champion` | Movable tag `:prod` | Exactly one version per alias; moving it is the deployment decision |
| Version **tags** | Image labels / annotations | Free-form metadata: `threshold=0.17`, `gate=passed` |

You load by alias with `models:/build-failure-predictor@champion`, or by exact version with `models:/build-failure-predictor/3`.

Older MLflow used fixed **stages** (`Staging`, `Production`, `Archived`) for this. Stages are deprecated. Aliases are more flexible: you can have `champion`, `challenger`, `previous` and `shadow` all at once, and name them to fit your process.

**Champion/challenger** is the standard promotion pattern. The *champion* is what production uses now. A *challenger* is a candidate that must prove itself against the champion on the same held-out data before it takes over. The losing champion keeps an alias (`previous`), so rollback is one alias move.

Where the analogy holds and where it breaks:

- **Holds:** consumers reference the alias, not the version, so promotion and rollback need no consumer change. That's the same reason you deploy `:prod` and move the tag, or better, pin digests through GitOps.
- **Breaks:** a loaded model doesn't re-resolve its alias. `mlflow models serve -m models:/…@champion` resolves the alias once at startup. Moving the alias doesn't hot-swap a running server. You restart or redeploy, exactly like an image tag with `imagePullPolicy: IfNotPresent`. Real platforms (Databricks Model Serving, Azure Machine Learning online endpoints, KServe) make the rollout an explicit deployment step.
- **Breaks:** an image either passes its tests or it doesn't. A model is never "correct", only *better or worse than another model on some data, within some noise*. Promotion needs a statistical comparison, not just a green build.

### Promotion as code: non-inferiority with a noise estimate

The lab's promotion rule lives in [gate.py](../../../labs/week_04/gate.py). For each metric there's a direction and a **tolerance**:

| Metric | Better when | Challenger may be worse by at most |
| --- | --- | --- |
| ROC-AUC (receiver operating characteristic area under the curve) | higher | 0.005 |
| PR-AUC | higher | 0.005 |
| Brier score | lower | 0.003 |
| Cost per run | lower | 0.01 |

This is a **non-inferiority** check: "not meaningfully worse on anything". It fits routine retrains, where the goal is to stay current without regressing. A *superiority* check ("better by at least X") fits a claim like "the new model family is an improvement".

How big should the tolerance be? Big enough to ignore noise, small enough to catch real regressions. To estimate noise, the lab uses a **paired bootstrap**. Resample the test rows with replacement many times, compute the metric for *both* models on each resample, and look at the distribution of the difference:

$$\Delta^{(b)} = \text{PR-AUC}\big(\text{challenger on sample } b\big) - \text{PR-AUC}\big(\text{champion on sample } b\big), \quad b = 1,\dots,300$$

The 2.5th and 97.5th percentiles of $\Delta^{(b)}$ form a 95% **confidence interval** for the difference. In words: if we'd seen a slightly different set of test runs, this is the range of differences we'd plausibly have measured. If the interval contains 0, the data can't tell the models apart. "Paired" means both models are scored on the same resampled rows, which cancels most of the noise that comes from *which* runs happen to be in the test set.

> **In production:** the promotion function belongs in version control and runs automatically, on a schedule or in continuous integration (CI, Day 19). A human approves the alias move, ideally through a protected environment. Log the comparison table to the challenger's run so the decision is auditable later. Day 54 extends this to shadow deployments and online A/B tests.

### Serving: your first inference endpoint

`mlflow models serve -m <uri>` starts a small web server (FastAPI on uvicorn) around any pyfunc model. Its endpoints:

| Endpoint | Purpose |
| --- | --- |
| `GET /ping`, `GET /health` | Liveness/readiness |
| `GET /version` | MLflow version |
| `POST /invocations` | Predictions |

`/invocations` accepts JSON in several shapes. The two you'll use for tabular data mirror pandas' `to_json(orient=…)` formats:

```json
{"dataframe_split": {"columns": ["repo", "language", "..."], "data": [["svc-users", "go", "..."]]}}
{"dataframe_records": [{"repo": "svc-web", "language": "typescript", "...": "..."}]}
```

It also accepts `inputs` / `instances` (tensor-style) and Comma-Separated Values (CSV) with `Content-Type: text/csv`. The response is `{"predictions": ...}`. With our `predict_proba` choice, that's one `[p_pass, p_fail]` pair per row. A request that violates the signature gets Hypertext Transfer Protocol (HTTP) status 400 with an `INVALID_PARAMETER_VALUE` error explaining what's wrong.

`mlflow models build-docker -m <uri> -n <image>` packages the same server into an image that listens on port 8080. Remember the custom-code caveat: your feature module must be installed in the image. Day 48 compares this with production model servers.

## Build (55 min)

Reference solution: [labs/week_04/day_017_model_registry.py](../../../labs/week_04/day_017_model_registry.py), [serve_champion.sh](../../../labs/week_04/serve_champion.sh) and [gate.py](../../../labs/week_04/gate.py). The script uses the same tracking store as Day 16: `MLFLOW_TRACKING_URI` if set, otherwise `labs/week_04/output/mlflow.db`. If that store has no Day 16 sweep, the script runs it first.

### Step 1 — Register the best model and alias it `champion` (10 min)

```bash
uv run python labs/week_04/day_017_model_registry.py
```

It takes about 10 seconds. MLflow's own `Successfully registered model…` and `Created version 'N'…` messages go to stderr, so they may appear in a block at the top. The script's first lines are:

```text
registered build-failure-predictor v1 from run logreg-alpha=100.0
champion -> version 1, source models:/m-76ef065242a84d25b6d686e836f2fb95, threshold tag 0.17
```

Your model ID will differ.

Read section 1 of the script. It finds the best Day 16 run with the same query as yesterday, looks up that run's logged model, and calls `mlflow.register_model(logged.model_uri, MODEL_NAME, tags={...})`. Then it sets the `champion` alias. The cost-optimal threshold (0.17) from validation is stored as a version **tag**. The threshold is part of the deployed decision, so it must travel with the version.

**What just happened?** Registration didn't copy the model. Version 1's `source` is `models:/m-76ef…`, a pointer to the logged model from Day 16, much as an image tag points at a digest. The script only registers when no champion exists, so rerunning it is safe.

### Step 2 — Look inside the MLflow Model (10 min)

Section 2 downloads the champion to `labs/week_04/output/champion_model/`:

```text
['MLmodel', 'conda.yaml', 'input_example.json', 'model.skops', 'python_env.yaml', 'requirements.txt', 'serving_input_example.json']
flavors:
  python_function:
    loader_module: mlflow.sklearn
    predict_fn: predict_proba
  sklearn:
    serialization_format: skops
    sklearn_version: 1.10.0
mlflow_version: 3.18.2
model_id: m-76ef…
requirements.txt: ['mlflow==3.18.2', 'scikit-learn==1.10.0', 'pandas==3.1.2', 'numpy==2.5.5', 'skops==0.16.0']
```

Open `MLmodel` and `serving_input_example.json` in your editor. Find the signature, `cache_hit`'s `"required": false` and the `skops_trusted_types`.

**What just happened?** You're looking at the deployable unit. Everything a server needs is in this folder, plus one thing that isn't: the `labs.week_04.pipeline` module that `add_features` lives in.

### Step 3 — Load by alias; watch the signature reject bad input (5 min)

```text
input schema columns: ['repo', 'language', 'runner_os', 'branch_type', 'lines_added'] ...
   p_fail   flag  actual
0   0.120  False       0
1   0.133  False       0
2   0.114  False       1
3   0.072  False       0
4   0.127  False       1
missing column: rejected -> Model is missing inputs ['runner_os'].
wrong type: rejected -> Incompatible input types for column lines_added. Can not safely convert str to int64.
```

**What just happened?** `mlflow.pyfunc.load_model("models:/build-failure-predictor@champion")` asked the registry which version holds the alias, then loaded it. Note rows 2 and 4: real failures the model scored below the 0.17 threshold. A recall of about 0.78 means roughly one failure in five slips through.

### Step 4 — Two challengers, one gate (15 min)

Section 4 scores the champion on the untouched **test** split, then builds two challengers. Each is logged, registered as a new version, aliased `challenger` and compared with the champion:

- **hgb-depth3**: a shallow HistGradientBoosting (HGB) pipeline trained on the same data. A different model family.
- **champion-refresh**: the champion's exact recipe (`logreg`, `alpha=100`) retrained on train + validation, which is more recent data. That's what a scheduled retrain looks like.

Expected output:

```text
champion test metrics: {'roc_auc': 0.7139, 'pr_auc': 0.4568, 'brier': 0.1512, 'threshold': 0.17, 'f1': 0.4387, 'precision': 0.305, 'recall': 0.7812, 'cost_per_run': 0.6338, 'base_rate': 0.2205}

### hgb-depth3 (v2) vs champion v1: ❌ FAIL

| metric | champion | candidate | delta | allowed | result |
| --- | ---: | ---: | ---: | ---: | :---: |
| roc_auc | 0.7139 | 0.7057 | -0.0081 | ≥ -0.005 | ❌ |
| pr_auc | 0.4568 | 0.4405 | -0.0163 | ≥ -0.005 | ❌ |
| brier | 0.1512 | 0.1532 | +0.0020 | ≤ +0.003 | ✅ |
| cost_per_run | 0.6338 | 0.6475 | +0.0137 | ≤ +0.01 | ❌ |

PR-AUC delta -0.0163, 95% bootstrap CI [-0.0295, -0.0027]
REJECTED v2; champion stays v1

### champion-refresh (v3) vs champion v1: ✅ PASS

| metric | champion | candidate | delta | allowed | result |
| --- | ---: | ---: | ---: | ---: | :---: |
| roc_auc | 0.7139 | 0.7140 | +0.0001 | ≥ -0.005 | ✅ |
| pr_auc | 0.4568 | 0.4579 | +0.0011 | ≥ -0.005 | ✅ |
| brier | 0.1512 | 0.1510 | -0.0002 | ≤ +0.003 | ✅ |
| cost_per_run | 0.6338 | 0.6338 | +0.0000 | ≤ +0.01 | ✅ |

PR-AUC delta +0.0011, 95% bootstrap CI [-0.0016, +0.0036]
PROMOTED v3 to champion; v1 kept as 'previous'
aliases: {'champion': 3, 'previous': 1}
  v1: trained_on=train gate=-
  v2: trained_on=train gate=failed
  v3: trained_on=train+val gate=passed
rollback is one alias move away: models:/build-failure-predictor@previous
```

**What just happened?** Read the two confidence intervals carefully:

- HGB's PR-AUC interval, [−0.030, −0.003], lies entirely below zero. It's genuinely worse on this data, so the gate correctly rejects it.
- The refresh's interval, [−0.002, +0.004], contains zero. Its "+0.0011 improvement" is noise. It was promoted because it is **not worse** and was trained on fresher data, *not* because it's better. If someone writes "v3 improves PR-AUC" in a release note, that's wrong. Non-inferiority promotions should be described as such.

The script tags each version `gate=passed|failed`, so the registry records why each version is or isn't champion.

> **Rerunning:** the script doesn't re-register version 1 if a champion exists, but each run registers two new challengers and compares them with the *current* champion (v3 after the first run). Version numbers keep growing, just as image digests accumulate. To start clean, delete `labs/week_04/output/mlflow.db` and `labs/week_04/output/mlartifacts/` and rerun Day 16 then Day 17.

### Step 5 — The registry in the UI (5 min)

If your tracking server from Day 16 is still running and you used it for today (`export MLFLOW_TRACKING_URI=http://127.0.0.1:5000`), switch the header toggle to **Model training** and choose **Model registry** in the sidebar. Otherwise start a UI on the local store:

```bash
uv run mlflow ui --backend-store-uri sqlite:///labs/week_04/output/mlflow.db --port 5000
```

Open `build-failure-predictor`. You'll see three versions, the `@champion` and `@previous` aliases, each version's tags and a link from each version back to its source run.

### Step 6 — Serve the champion and call it (10 min)

```bash
bash labs/week_04/serve_champion.sh
```

The script starts `mlflow models serve -m models:/build-failure-predictor@champion --env-manager local --host 127.0.0.1 -p 5001` in the background, waits for `/ping`, sends three requests and shuts the server down. Expected output (probabilities rounded here):

```text
GET /version -> 3.18.2
POST /invocations (dataframe_split, two runs):
{"predictions": [[0.9613, 0.0387], [0.0120, 0.9880]]}
POST /invocations (dataframe_records, one run):
{"predictions": [[0.5974, 0.4026]]}
POST /invocations (missing columns -> schema error):
HTTP 400
```

Then do it by hand. In one terminal:

```bash
uv run mlflow models serve -m "models:/build-failure-predictor@champion" \
  --env-manager local --host 127.0.0.1 -p 5001
```

In another, send the input example MLflow saved with the model:

```bash
curl -s http://127.0.0.1:5001/invocations -H 'Content-Type: application/json' \
  -d @labs/week_04/output/champion_model/serving_input_example.json
```

**What just happened?** The first `dataframe_split` row is a small change on `main` by a long-tenured author: 4% failure risk. The second is a 1,200-line change with zero tests changed, on a Windows Rust runner, at 11 p.m., by a new author with recent failures: 99%. Both of the dataset's hidden interactions fire at once. `--env-manager local` skipped building a fresh environment from `requirements.txt`. In production you'd build an image instead (`mlflow models build-docker`), so that the environment you tested is the one you run.

Now move the alias back and forth, and notice what does **not** change:

```python
from mlflow import MlflowClient
from labs.week_04.tracking import configure_tracking
configure_tracking()
c = MlflowClient()
c.set_registered_model_alias("build-failure-predictor", "champion", 1)   # roll back
print(c.get_model_version_by_alias("build-failure-predictor", "champion").version)  # -> 1
c.set_registered_model_alias("build-failure-predictor", "champion", 3)   # roll forward again
```

The server you started by hand is still serving whichever version `@champion` pointed to *when it started*. Restart it to pick up a move.

### Step 7 — In your `ml-lab` repo (5 min)

Add a `promote.py` to your portfolio repository that takes a candidate model URI. It should score the candidate and `models:/<name>@champion` on your test split, print the gate table and bootstrap interval, and move the alias only if the gate passes and `--yes` is given. You'll call it from CI on Day 19 and from your capstone on Day 20.

## Reflect (15 min)

### Check your understanding

1. What's the difference between the `sklearn` flavor and the `python_function` flavor of the same saved model? When would you load each?
2. Your colleague's model fails to save with an error listing `sklearn.tree._tree.Tree` as an untrusted type. What's going on, and what should they do?
3. A caller sends `"cache_hit": null` and gets predictions; another sends `"lines_added": null` and gets HTTP 400. Explain both, using the signature.
4. Why store the decision threshold as a tag on the model *version* rather than in the serving code?
5. A challenger's PR-AUC is +0.004 better, with a 95% bootstrap interval of [−0.001, +0.009]. Your gate is non-inferiority with tolerance 0.005. Promote? What would you write in the release note?
6. You moved `@champion` from v3 back to v1 an hour ago, but the production endpoint's predictions haven't changed. What's the most likely reason?

<details>
<summary>Answers</summary>

1. The `sklearn` flavor loads the native object (`mlflow.sklearn.load_model` returns the `Pipeline`, with `predict`, `predict_proba`, `named_steps` and so on). Use it when you need framework-specific access, such as inspecting coefficients. `python_function` wraps it in the generic pyfunc interface (`predict(DataFrame)` only, calling whatever `predict_fn` was configured, with signature enforcement). Use pyfunc for serving and batch scoring, so the consumer doesn't care which framework made the model.
2. MLflow saves scikit-learn models with skops by default, and skops refuses object types that aren't on its trusted list. Tree models contain an internal `Tree` class. They should check the list with `skops.io.get_untrusted_types(...)`, confirm every entry comes from a library they trust, and pass it as `skops_trusted_types` to `log_model`.
3. `cache_hit` is `double` with `"required": false` in the signature, because missing values were seen when it was inferred, so `null` becomes NaN (and the pipeline's imputer handles it). `lines_added` is `long` and required. A `null` can't be represented as an integer, so schema enforcement rejects it with a 400.
4. The threshold was chosen for that specific model's probability scale, on validation data. A different version, especially a different family, needs a different threshold. Storing it on the version keeps the pair together, so promotion and rollback move them atomically. Code-level thresholds drift out of sync with models.
5. Yes, it passes non-inferiority, since the delta is well above −0.005. But the interval includes 0, so the note should say "no meaningful change in PR-AUC (+0.004, 95% CI [−0.001, +0.009]); promoted as a non-inferior refresh on newer data", not "improves PR-AUC".
6. The serving process resolved `@champion` once at startup and is still running v3. It needs to be restarted or redeployed. In production, make the rollout an explicit deployment step that records which version is live.

</details>

### Journal prompt

In `ml-lab/journal/day-017.md`: *"Map my team's container promotion process (build → registry → tag → deploy → rollback) step by step onto the MLflow Model Registry. Where does the mapping hold, and where would a machine-learning-specific step (statistical comparison, threshold, data freshness) have to be added?"*

### Study with NotebookLM

Add to your Week 4 notebook:

- this session file,
- the MLflow [Models](https://mlflow.org/docs/latest/ml/model/) and [Model Registry](https://mlflow.org/docs/latest/ml/model-registry/) documentation pages (as web addresses, or URLs: Uniform Resource Locators),
- [labs/week_04/gate.py](../../../labs/week_04/gate.py) (upload the file).

Prompts to run:

1. "Explain the MLflow Model format to a platform engineer: list every file in an MLflow Model directory and the container-image concept it corresponds to."
2. "Using the Model Registry docs, explain aliases vs the deprecated stages, and draft a promotion workflow with champion, challenger and previous aliases."
3. "Give me three worked examples of champion/challenger comparisons with bootstrap confidence intervals, and ask me whether to promote in each case and how to word the release note."

## Stretch goals (optional)

- Build and run the serving image: `uv run mlflow models build-docker -m "models:/build-failure-predictor@champion" -n build-failure:v3`, then `docker run -p 5001:8080 build-failure:v3`. Expect it to fail at load time with an import error for `labs.week_04.pipeline`. Fix it by making the feature code installable inside the image (for example, a small wheel added to `pip_requirements`, or `code_paths` with a matching import path), and explain why the first attempt failed.
- Add a third challenger: XGBoost (installed in this environment) via `mlflow.xgboost` or inside the scikit-learn `Pipeline`. Does it pass the gate? What's its bootstrap interval?
- Replace the paired bootstrap's 300 resamples with 2,000 and time both. How much does the interval change? When is 300 enough?

## Further reading

- MLflow, [MLflow Models](https://mlflow.org/docs/latest/ml/model/), covering format, flavors, signatures and input examples.
- MLflow, [Model Registry](https://mlflow.org/docs/latest/ml/model-registry/), covering versions, aliases and tags.
- MLflow, [Serving MLflow models](https://mlflow.org/docs/latest/ml/deployment/), covering `mlflow models serve`, request formats and `build-docker`.
- skops, [Secure persistence](https://skops.readthedocs.io/en/stable/persistence.html), which explains why pickle is unsafe and how skops trusts types.
- B. Efron and R. Tibshirani, [*An Introduction to the Bootstrap*](https://www.taylorfrancis.com/books/mono/10.1201/9780429246593/introduction-bootstrap-bradley-efron-tibshirani), the classic reference (library or preview access). Chapter 13 covers bootstrap confidence intervals.

## New terms

MLflow Model, `MLmodel` file, flavor, pyfunc (python_function), pickle, skops, model signature, input example, Model Registry, registered model, model version, model alias, model stage (deprecated), champion/challenger, non-inferiority test, tolerance, paired bootstrap, confidence interval, scoring server
