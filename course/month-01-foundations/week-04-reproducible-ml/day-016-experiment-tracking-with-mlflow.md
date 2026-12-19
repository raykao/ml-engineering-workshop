# Day 16 — Experiment tracking with MLflow

> **Month 1 · Week 4 · Session 16 of 120** · ~2 hours
> **Prerequisites:** Day 15 (a scikit-learn `Pipeline` with engineered features, a time-based split and a written evaluation report)
> **You will leave with:** a local MLflow tracking server holding a nine-run experiment (eight sweep runs plus one autologged run), each with parameters, metrics, datasets, plots, an evaluation report and a versioned model, plus a script that finds the best run with a query instead of a guess.

## Learning objectives

- **Explain** why machine learning (ML) work needs experiment tracking, and what has to be recorded for a result to be reproducible.
- **Define** MLflow's tracking concepts: experiments, runs, parameters, metrics, tags, artifacts, datasets and MLflow 3 logged models.
- **Compare** manual logging with autologging and decide which to use when.
- **Describe** the tracking server architecture (backend store, artifact store, proxied artifact access) and map it to infrastructure you already run.
- **Query** runs programmatically with `mlflow.search_runs` to select a model by a stated rule.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 15 |
| 0:10–0:50 | Learn | The "which notebook?" problem, MLflow concepts, autolog vs manual, server architecture, querying runs |
| 0:50–1:45 | Build | Start a tracking server, log an eight-config sweep, compare in the UI, query the best run |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Your Day 15 `Pipeline` bundles preprocessing and the model. Name two bugs this prevents compared with scaling the data by hand before `fit`.
2. Why did you split the continuous integration (CI) runs by time rather than at random?
3. In your Day 15 evaluation report, which number would you use to choose between two models, and which number would you use to choose the decision threshold?
4. Write down, from memory, the exact hyperparameters and the validation score of your best Day 15 model. How confident are you?

<details>
<summary>Answers</summary>

1. Fitting the scaler or imputer on all the data before splitting leaks test-set statistics into training (data leakage). And at prediction time you might forget a step or apply it in a different order. The `Pipeline` fits every step only on the training fold and replays exactly the same steps at prediction time.
2. In production the model always predicts *future* runs from *past* ones. A random split lets the model peek at runs from the same week it is tested on, so its score is optimistic. A time split simulates deployment.
3. Use a threshold-free metric such as precision–recall area under the curve (PR-AUC) or receiver operating characteristic area under the curve (ROC-AUC) to compare models. Choose the threshold from the cost model (false alarm vs missed failure) on validation data.
4. If you hesitated, that is today's motivation. Most people remember the score roughly and the hyperparameters not at all, and they can't say which data or code version produced it.

</details>

## Learn (40 min)

### The "which notebook produced the good model?" problem

Here's how a typical first ML project goes. You try logistic regression, then gradient boosting. You tweak a learning rate and add a feature. Somewhere along the way you see a validation PR-AUC of 0.46 and think "that's the one". Two days later you can't reproduce it. Was it before or after you changed the imputer? Was that the version of the CSV with the duplicate rows removed? Was the notebook cell run out of order?

In infrastructure terms, you've been shipping binaries with no build logs, no commit SHA (Secure Hash Algorithm digest) and no record of which base image they used. Nobody would accept that for a container image. ML needs the same discipline, and it needs a bit more because an ML result depends on more inputs:

| Input | Infra analogy | Why it matters in ML |
| --- | --- | --- |
| Code | Source commit | Feature logic, model choice |
| Data | (no good analogy, which is the point of Day 18) | The same code on different data gives a different model |
| Configuration | Build args, Helm values | Hyperparameters, split boundaries, thresholds |
| Environment | Base image, lockfile | Library versions change defaults and numerics |
| Randomness | — | Seeds for splits, initialisation, bagging |
| Outputs | Build artifact + test report | Metrics, plots, the model file itself |

**Experiment tracking** means recording all of this automatically, for every training attempt, in a system you can search. It turns "I think it was the second notebook" into a query.

### What MLflow is

**MLflow** is an open-source platform for the ML lifecycle, originally from Databricks and now hosted by the Linux Foundation. It has several parts, and this week uses the first three:

- **Tracking**: an Application Programming Interface (API) and user interface (UI) for logging and comparing runs. *Today.*
- **Models**: a standard on-disk format for packaging a model with its dependencies and input schema, so any tool can load it. *Day 17.*
- **Model Registry**: named, versioned models with movable aliases such as `champion`. *Day 17.*
- **Evaluation and GenAI features**: `mlflow.genai.evaluate`, tracing and prompt management for large language model (LLM) applications. *Months 4–5.*

MLflow isn't the only tracker. Weights & Biases, Neptune and Comet are popular commercial options. But MLflow is open source, self-hostable and built into Databricks and Azure Machine Learning, which makes it the right default for this course.

### Tracking concepts

MLflow's data model is small. If you map each concept to something you know, it sticks.

- An **experiment** is a named group of runs about one question ("predict build failures"). Think of it as a repository or a pipeline definition.
- A **run** is one execution of training code, with a unique ID, start/end time and status. Think of it as one CI build. Each run belongs to one experiment.
- **Parameters** are the inputs you chose, such as `alpha=100.0` or `model=logreg`. They're logged once per run and stored as **strings**, which matters when you query them.
- **Metrics** are numbers you measured, such as `val_pr_auc=0.4539`. A metric can be logged many times with a `step` (say once per training epoch), so MLflow keeps the full history and can plot curves. You'll use this in Month 2.
- **Tags** are free-form key/value labels like `sweep=day16` or `model_family=hgb`. MLflow also adds system tags such as `mlflow.runName`, `mlflow.source.name` and, when you run from a committed Git checkout, `mlflow.source.git.commit`. They work like labels on a Kubernetes object.
- **Artifacts** are files of any kind: plots, reports, confusion matrices, sample predictions. They're stored in blob storage, not in the database (more below).
- **Datasets**: `mlflow.log_input(dataset, context="training")` records *which* data a run used. It stores a name, a digest (a content hash), a source and a schema, not the data itself. The digest is like an image digest: if two runs show the same digest, they trained on the same bytes.
- A **logged model** (new in MLflow 3) is a model saved with `mlflow.<flavor>.log_model(...)`. It is a first-class object with its own ID (`m-<hex>`) and URI (`models:/m-...`). It's linked to the run that created it and can carry its own metrics. Before MLflow 3, a model was just a folder inside the run's artifacts. Now one run can produce several models, and a model's evaluation metrics live on the model itself.

```mermaid
flowchart LR
  E[Experiment: build-failure] --> R1[Run: logreg-alpha=100]
  E --> R2[Run: hgb-...]
  R1 --> P[Params: model, alpha, n_train]
  R1 --> M[Metrics: val_roc_auc, val_pr_auc, ...]
  R1 --> T[Tags: sweep=day16]
  R1 --> A[Artifacts: plots/, eval/]
  R1 --> D[Datasets: ci_runs_train, ci_runs_val]
  R1 --> LM[LoggedModel m-76ef...]
  LM --> LMM[Metrics linked to val dataset]
```

> **In production:** decide on a naming convention for experiments, run names and tags on day one, just as you would for cloud resources. `team/project` experiment names and tags like `git_sha`, `data_version` and `trigger=ci|manual` make the tracking server searchable a year later.

### Manual logging vs autologging

MLflow can log for you. `mlflow.sklearn.autolog()` patches scikit-learn's `fit` so that every call logs parameters, training metrics and (optionally) the model. **Autologging** exists for scikit-learn, XGBoost, PyTorch Lightning, Transformers, LangChain and more.

It's a great way to get started, but look at what it actually records. In today's lab, autologging a single `Pipeline.fit` logs **68 parameters**, every constructor argument of every step (`features__accept_sparse`, `preprocess__cat__handle_unknown`, …). It logs only **training-set** metrics. On the gradient boosting pipeline, autolog reports `training_roc_auc` = 0.801, while the same model scores about 0.70 on validation. A dashboard of autologged training metrics will consistently flatter your models.

Manual logging means writing `mlflow.log_params`, `mlflow.log_metrics` and `mlflow.log_figure` yourself. It takes a few more lines, and you decide exactly what "the score" means. The lab's `train_and_log` function does this:

```python
with mlflow.start_run(run_name=name):
    mlflow.set_tags({"model_family": model, "sweep": "day16"})
    mlflow.log_params({"model": model, **params, "n_train": len(X_train)})
    mlflow.log_input(train_ds, context="training")
    mlflow.log_input(val_ds, context="validation")
    pipe = build_pipeline(model, **params).fit(X_train, y_train)
    metrics = evaluate(y_val, pipe.predict_proba(X_val)[:, 1])
    info = mlflow.sklearn.log_model(pipe, name="model", ...)          # MLflow 3: name=, not artifact_path=
    mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()},
                       model_id=info.model_id, dataset=val_ds)          # metrics on run AND model
    mlflow.log_figure(fig, "plots/pr_and_roc.png")
    mlflow.log_text(report_md, "eval/report.md")
```

A sensible rule: use autolog for exploration, where you want everything with no effort. Use manual logging for anything you'll compare or promote, where every metric should be computed on held-out data by *your* evaluation function. You can combine them, because manual calls inside an autologged run just add more data.

> **MLflow 3 API notes (verified on 3.18):** `log_model(name="model")` replaces the deprecated `artifact_path=` argument, which still works but prints a deprecation warning. `mlflow.sklearn.log_model` now saves with **skops** by default rather than pickle, and refuses to save any object type you haven't explicitly trusted. You'll meet this on Day 17.

### Tracking server architecture

On a laptop, MLflow can write straight to a local database file. A team needs a shared server, and its architecture will look familiar:

```mermaid
flowchart LR
  subgraph Clients
    NB[Notebook / script]
    CI[CI job]
  end
  NB -- REST: params, metrics, tags --> S[MLflow tracking server]
  CI -- REST --> S
  NB -- artifact upload via proxy --> S
  S -- SQL --> B[(Backend store<br/>SQLite / PostgreSQL / MySQL)]
  S -- read/write --> AS[(Artifact store<br/>local dir / Azure Blob / S3 / GCS)]
  U[Browser UI] --> S
```

- The **backend store** holds metadata: experiments, runs, params, metrics, tags and the model registry. It's a Structured Query Language (SQL) database, configured with `--backend-store-uri` (for example `sqlite:///mlflow.db` or `postgresql://...`). This is the small, queryable, transactional part.
- The **artifact store** holds files: models, plots, reports. It's object storage, configured with `--artifacts-destination` (for example `wasbs://container@account.blob.core.windows.net/mlflow` or `s3://bucket/mlflow`). This is the large, cheap, immutable-ish part.
- With **proxied artifact access** (the default, `--serve-artifacts`), clients upload and download artifacts *through* the server over Hypertext Transfer Protocol (HTTP), using `mlflow-artifacts:/` URIs. Clients need no storage credentials, and only the server's identity needs access to the blob container. The alternative, where clients write directly to storage, scales better for huge artifacts but hands storage credentials to every client.

The infra mapping is almost one-to-one. On Azure, you'd run the server as a container on Azure Kubernetes Service (AKS) or Azure Container Apps, with Azure Database for PostgreSQL as the backend and a Blob container as the artifact store. Use a managed identity for storage access, put an authenticating proxy or ingress in front, and scale horizontally with `--workers` and replicas. MLflow ships a basic username/password app (`mlflow server --app-name basic-auth`) and host-header protection (`--allowed-hosts`), but most teams put single sign-on (SSO) in front of it.

Managed options, if you'd rather not run it yourself:

- **Databricks** hosts managed MLflow with Unity Catalog as the model registry (Day 38).
- **Azure Machine Learning** workspaces expose an MLflow-compatible tracking endpoint. You point the standard MLflow client at the workspace's tracking Uniform Resource Identifier (URI), and Azure handles storage and access control.
- Amazon SageMaker also offers managed MLflow servers.

> **Gotcha: where does MLflow write by default?** If you set no tracking URI at all, MLflow 3.18 uses `sqlite:///mlflow.db` **in your current working directory**. For new experiments, artifacts go to `./mlruns` in the same directory. Run a script from a different folder and you get a second, disconnected store. Every lab this week therefore sets the tracking URI explicitly (an environment variable, falling back to `labs/week_04/output/mlflow.db`) and gives each experiment an explicit artifact location.

Where the analogy breaks: a CI system's build logs are mostly write-once and read rarely. Tracking data is read *constantly*, because you compare runs, sort by metrics and reload models. Treat the backend as a production database: back it up and migrate it deliberately (`mlflow db upgrade`), and don't run it on a laptop's SQLite file once a team depends on it.

### Comparing runs and querying them

The MLflow UI lets you select runs and click **Compare**. That gives parallel-coordinates plots (which hyperparameters lead to good scores?), scatter plots of one metric against another, and side-by-side parameter diffs. The **Chart view** on the experiment page plots any metric across all runs. It's the fastest way to see whether a sweep found anything at all.

For anything repeatable, use the API. `mlflow.search_runs` returns a pandas DataFrame, and its filter syntax looks like a SQL `WHERE` clause:

```python
mlflow.search_runs(
    experiment_ids=[exp_id],
    filter_string="params.model = 'hgb' and metrics.val_roc_auc > 0.70",
    order_by=["metrics.val_pr_auc DESC"],
    max_results=5,
)
```

The rules: `metrics.*` compare as numbers, `params.*` and `tags.*` compare as strings (`params.alpha = '100.0'`, not `= 100`), and `attributes.*` covers run fields such as `status` and `start_time`. You can't do arithmetic or OR-across-fields in the filter. Fetch the rows and do that in pandas.

### Selecting the best run without fooling yourself

Today's sweep compares eight configurations and picks the one with the best **validation** PR-AUC. That's the right procedure, but be careful how you read the result.

- The top three logistic regression runs score 0.4539, 0.4532 and 0.4507 on 4,000 validation rows. On Day 17 you'll measure the sampling noise with a bootstrap: about ±0.003 for a PR-AUC *difference* between two similar models on this data size. The top three are statistically indistinguishable.
- If you try enough configurations, the best validation score will be optimistic even when no configuration is truly better. Each score is the true score plus noise, and the maximum of several noisy numbers is biased upward. This is the **winner's curse** of model selection. The defence is the one you already know: keep a **test set** you never use for selection, and score only the final choice on it. The lab splits 60/20/20 by time for exactly this reason.

In symbols, if each observed score is $s_i = \mu_i + \varepsilon_i$ with noise $\varepsilon_i$, then even when all $\mu_i$ are equal, $\mathbb{E}[\max_i s_i] > \mu$. In words: picking the winner among noisy measurements selects for lucky noise. The more configurations you try, the bigger the bias.

> **In production:** write the selection rule down *before* the sweep: "highest `val_pr_auc` among finished runs tagged `sweep=day16`". Then implement it as a query (`best_run()` in [tracking.py](../../../labs/week_04/tracking.py)). A rule in code can be reviewed and rerun. A choice made by eyeballing a dashboard can't.

## Build (55 min)

Reference solution: [labs/week_04/day_016_mlflow_tracking.py](../../../labs/week_04/day_016_mlflow_tracking.py), with helpers in [tracking.py](../../../labs/week_04/tracking.py) and the self-contained model code in [pipeline.py](../../../labs/week_04/pipeline.py). `pipeline.py` is a compact version of your Day 15 work: `build_pipeline()` (engineered features → one-hot encoding / median imputation + scaling → estimator), `time_split()` and `evaluate()`. If your own Day 15 code is tidier, use it in your `ml-lab` repository instead.

### Step 1 — Start a local tracking server (5 min)

In a second terminal, from the repository root:

```bash
mkdir -p labs/week_04/output/server
uv run mlflow server \
  --backend-store-uri sqlite:///labs/week_04/output/server/mlflow.db \
  --artifacts-destination labs/week_04/output/server/mlartifacts \
  --host 127.0.0.1 --port 5000
```

Check it's alive, then open <http://127.0.0.1:5000> in a browser:

```bash
curl -s http://127.0.0.1:5000/health     # -> OK
```

**What just happened?** You started the same three-part architecture from the Learn section, all on one machine. SQLite is the backend store, a local directory is the artifact store, and the server proxies artifact traffic. Swap the two URIs for PostgreSQL and a Blob container and you have the production layout.

### Step 2 — Look at what gets logged per run (5 min)

Open [tracking.py](../../../labs/week_04/tracking.py) and read `train_and_log()`. For each configuration it:

1. logs params and tags,
2. logs the train and validation **datasets** with `mlflow.data.from_pandas` + `log_input`,
3. fits the pipeline and evaluates on validation with `evaluate()` (ROC-AUC, PR-AUC, Brier score, cost-optimal threshold, F1, precision, recall, cost per run),
4. logs the fitted pipeline as an MLflow 3 logged model, with a signature and input example (explained on Day 17),
5. logs the metrics with `model_id=` and `dataset=`, so they attach to both the run and the model,
6. logs two figures (ROC + precision–recall curves, confusion matrix) and an evaluation report as JavaScript Object Notation (JSON) and Markdown.

Also note `configure_tracking()`. It reads `MLFLOW_TRACKING_URI` and falls back to a SQLite file under `labs/week_04/output/`, so the script runs with or without a server and never writes to the repository root.

### Step 3 — Run the sweep against the server (10 min)

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 uv run python labs/week_04/day_016_mlflow_tracking.py
```

It takes about 30–40 seconds. Each run prints a "🏃 View run … at: http://127.0.0.1:5000/#/experiments/1/runs/…" link. Expected output, abridged:

```text
train 12,000 rows  failure rate 22.0%  2026-01-01 -> 2026-08-05
val    4,000 rows  failure rate 22.7%  2026-08-05 -> 2026-10-17
test   4,000 rows  failure rate 22.1%  2026-10-17 -> 2026-12-31
logreg-alpha=1.0                                        val_roc_auc=0.7101 val_pr_auc=0.4532
logreg-alpha=100.0                                      val_roc_auc=0.7108 val_pr_auc=0.4539
logreg-alpha=1000.0                                     val_roc_auc=0.7097 val_pr_auc=0.4507
hgb-learning_rate=0.1-max_iter=200                      val_roc_auc=0.7028 val_pr_auc=0.4255
hgb-learning_rate=0.05-max_iter=300-max_leaf_nodes=15   val_roc_auc=0.7037 val_pr_auc=0.4288
hgb-learning_rate=0.05-max_iter=200-max_depth=3         val_roc_auc=0.7037 val_pr_auc=0.4378
rf-n_estimators=200-min_samples_leaf=20                 val_roc_auc=0.7010 val_pr_auc=0.4376
rf-n_estimators=200-min_samples_leaf=5-max_features=0.5 val_roc_auc=0.6861 val_pr_auc=0.4146
```

**What just happened?** You ran eight training jobs, each recorded as a run. The results repeat a Week 3 lesson in a more honest setting. With a strict time split, regularised logistic regression (`alpha` is the regularisation strength in scikit-learn 1.10, the inverse of the older `C`) slightly beats HistGradientBoosting (HGB) and random forest (RF). More model capacity doesn't help when the signal is mostly linear and the data is noisy.

### Step 4 — Compare runs in the UI (10 min)

In the browser:

1. Open the **build-failure** experiment. MLflow 3.18's UI has two modes, chosen in the header: **GenAI** (traces, evaluations, prompts) and **Model training**. Pick **Model training**. You'll get **Runs**, **Models** and **Traces** in the sidebar. The Runs table shows each run's datasets, source script and model.
2. Next to the search box, the icon toggle switches between table, chart and artifact views. In the **chart view**, find `val_pr_auc`. The three `logreg` bars are nearly identical.
3. Back in the table, tick the eight sweep runs and click **Compare**. In the parallel-coordinates plot, choose `model`, `alpha` and `val_pr_auc`. The best line goes through `logreg`.
4. Open the best run. Its tabs are **Overview**, **Model metrics**, **System metrics**, **Traces** and **Artifacts**. On Overview, find the metrics, parameters, tags, **Datasets** (with their digests) and **Logged models (1)**. On Artifacts, open `plots/` and `eval/report.md`.
5. Click **Models** in the sidebar. These are the experiment's logged models, one per sweep run, each with its source run. The model page shows the metrics you attached with `model_id=`.

**What just happened?** The UI is a convenience over two stores. Look on disk:

```bash
ls labs/week_04/output/server/mlartifacts/1/            # one folder per run + models/
ls labs/week_04/output/server/mlartifacts/1/models/     # m-<id>/artifacts/ holds each model
```

Run artifacts (`plots/`, `eval/`) live under the run ID. In MLflow 3, models live under `models/m-…/`, separate from the run. That's the logged-model concept showing up on disk.

### Step 5 — Autologging vs manual logging (5 min)

The script's section 3 autologs one HGB fit. Expected output:

```text
autolog logged 68 params, e.g. ['features', 'features__accept_sparse', 'features__check_inverse']
autolog metrics: {'training_accuracy_score': 0.81, 'training_f1_score': 0.758, 'training_log_loss': 0.431,
                  'training_precision_score': 0.811, 'training_recall_score': 0.81,
                  'training_roc_auc': 0.801, 'training_score': 0.81}
```

Find the `autolog-demo-hgb` run in the UI. Compare its `training_roc_auc` (0.80) with the HGB sweep runs' `val_roc_auc` (about 0.70). That gap is overfitting, the train–validation gap from Day 13. Autolog shows you only the flattering side of it.

### Step 6 — Query runs instead of eyeballing them (10 min)

Sections 4 and 5 of the script use the API. Expected output:

```text
8 sweep runs in the experiment (re-running the script adds more)
                            tags.mlflow.runName  metrics.val_roc_auc  metrics.val_pr_auc  metrics.val_cost_per_run  metrics.val_threshold
                             logreg-alpha=100.0               0.7108              0.4539                    0.6418                   0.17
                               logreg-alpha=1.0               0.7101              0.4532                    0.6380                   0.18
                            logreg-alpha=1000.0               0.7097              0.4507                    0.6390                   0.20
hgb-learning_rate=0.05-max_iter=200-max_depth=3               0.7037              0.4378                    0.6500                   0.19
        rf-n_estimators=200-min_samples_leaf=20               0.7010              0.4376                    0.6495                   0.19

hgb runs with val_roc_auc > 0.70: 3
best run   : logreg-alpha=100.0 (…run id…)
val_pr_auc : 0.4539
model id   : m-…
model uri  : models:/m-…
metrics on the LoggedModel: ['val_base_rate', 'val_brier', 'val_cost_per_run', 'val_f1'] ...
artifacts  : ['eval', 'plots']
```

Try a few queries of your own in an interactive window (in VS Code, run the script's cells with `# %%`):

```python
mlflow.search_runs([exp_id], filter_string="params.model = 'logreg' and params.alpha = '1000.0'")
mlflow.search_runs([exp_id], filter_string="metrics.val_cost_per_run < 0.645", order_by=["metrics.val_cost_per_run"])
mlflow.search_logged_models(experiment_ids=[exp_id], order_by=[{"field_name": "metrics.val_pr_auc", "ascending": False}], output_format="list")[0].source_run_id
```

**What just happened?** Notice that the run with the best PR-AUC (`alpha=100`) is *not* the one with the lowest cost per run (`alpha=1`, 0.6380). Different metrics rank models differently, which is why you write the selection rule down first. Notice also that the run's own artifacts are just `eval` and `plots`. The model is a separate logged model with its own URI, `models:/m-…`, which you'll register tomorrow.

### Step 7 — The same script without a server (5 min)

Stop nothing. Just run the script again *without* the environment variable:

```bash
uv run python labs/week_04/day_016_mlflow_tracking.py
```

The first two lines now show the fallback:

```text
tracking URI : sqlite:////…/labs/week_04/output/mlflow.db
experiment id: 1 (file:///…/labs/week_04/output/mlartifacts)
```

The numbers are identical (every seed is fixed), but they land in a different store. Days 17–20 use this local store by default. If you'd rather keep everything in the server, `export MLFLOW_TRACKING_URI=http://127.0.0.1:5000` in your shell for the rest of the week. Either way, check that no `mlruns/` or `mlflow.db` appeared at the repository root.

### Step 8 — Port it to your `ml-lab` repo (5 min)

In your portfolio repository, wrap your Day 15 training code in the same pattern: `configure_tracking()` → `start_run` → log params, datasets, metrics on validation, figures, report, model. Add `output/`, `mlruns/` and `mlflow.db` to `.gitignore`. Commit the code, not the store.

## Reflect (15 min)

### Check your understanding

1. A colleague logs `mlflow.log_param("alpha", 100)` and later runs `search_runs(filter_string="params.alpha > 50")`. What goes wrong, and how should they filter instead?
2. Your tracking server runs on AKS with PostgreSQL and a Blob container, using proxied artifacts. Which component needs the storage account role assignment, and what do laptop clients need?
3. Autolog reports `training_roc_auc = 0.80` for a model that scores 0.70 on validation. Which number goes on the dashboard your manager sees, and why?
4. Two runs show the same dataset digest but different `val_pr_auc`. List three things that could explain the difference.
5. In MLflow 3, where is a logged model stored relative to its run, and what URI do you use to load it?
6. You swept 200 configurations and the best validation PR-AUC is 0.47, versus 0.45 for your default. What should you do before claiming an improvement?

<details>
<summary>Answers</summary>

1. Params are stored as strings, so `> 50` is a string comparison and gives wrong results (or no match). Filter on equality (`params.alpha = '100.0'`), log the value as a metric if you need numeric comparisons, or fetch the runs and filter in pandas after casting.
2. Only the tracking server's identity (for example a managed identity with Storage Blob Data Contributor) needs the role, because clients upload and download through the server's proxy. Clients need network access to the server and whatever authentication sits in front of it, but no storage credentials.
3. The validation number, computed by your own evaluation code on held-out data. Training metrics measure memorisation as much as generalisation. The gap between them is a diagnostic, not a result.
4. Different hyperparameters or model family; different code (for example a changed feature function, which shows up in the Git commit); a different random seed; a different library version (environment); a different split of the same data (for example a different `test_frac`). The dataset digest only proves the input bytes were the same.
5. In the experiment's artifact root under `models/<model_id>/artifacts/`, separate from the run's own artifact folder, and linked to the run by `source_run_id`. Load it with `models:/<model_id>`, or by registry name, version or alias once registered (Day 17).
6. Expect some winner's-curse optimism. Score the chosen configuration once on the untouched test set, measure uncertainty (Day 17's bootstrap), and preferably confirm on another time window. Report the number of configurations you tried.

</details>

### Journal prompt

In `ml-lab/journal/day-016.md`: *"If my best model from this month had to be rebuilt by a teammate six months from now, what would they need that MLflow alone does not give them?"* Keep your answer. Day 18 (data versioning) and Day 19 (CI) fill most of the gaps.

### Study with NotebookLM

Add to your Week 4 notebook:

- this session file,
- the MLflow [Tracking documentation](https://mlflow.org/docs/latest/ml/tracking/) and [tracking server architecture](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/) pages (as web URLs),
- [labs/week_04/tracking.py](../../../labs/week_04/tracking.py) (upload the file).

Prompts to run:

1. "Create a one-page study guide that maps each MLflow tracking concept (experiment, run, param, metric, tag, artifact, dataset, logged model) to a CI/CD (continuous integration and continuous delivery) concept, and says where each mapping breaks."
2. "Using the tracking server architecture page, explain the difference between proxied artifact access and direct artifact access, and when I would choose each."
3. "Quiz me with five `search_runs` filter strings, some invalid, and ask me to predict what each returns."

## Stretch goals (optional)

- Add a ninth configuration to `SWEEP` (for example `("hgb", {"learning_rate": 0.03, "max_iter": 500, "max_depth": 3})`) and rerun. Did it change the winner? Use the UI's Compare view to explain why or why not.
- Log a metric with history: fit HGB with `warm_start=True`, increasing `max_iter` in a loop, and call `mlflow.log_metric("val_pr_auc", v, step=i)` each time. Look at the resulting curve in the UI.
- Write `docker-compose.yml` for a team tracking server: `mlflow server` + PostgreSQL + Azurite (the Azure Storage emulator) as the artifact store, with `--artifacts-destination wasbs://…`. Note which credentials the server needs and which clients don't.

## Further reading

- MLflow, [Tracking](https://mlflow.org/docs/latest/ml/tracking/), the concepts and APIs used today.
- MLflow, [Tracking server architecture](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/), covering backend store, artifact store and proxied access.
- MLflow, [Search runs](https://mlflow.org/docs/latest/ml/search/search-runs/), the full filter syntax.
- MLflow, [Automatic logging](https://mlflow.org/docs/latest/ml/tracking/autolog/), what each autolog integration records.
- Microsoft Learn, [MLflow and Azure Machine Learning](https://learn.microsoft.com/en-us/azure/machine-learning/concept-mlflow), which explains using a workspace as a tracking server.
- D. Sculley et al., [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) (NeurIPS 2015), the classic paper on why ML systems need this infrastructure.

## New terms

experiment tracking, MLflow, experiment, run, parameter, metric, tag, artifact, dataset (MLflow), logged model, autologging, backend store, artifact store, proxied artifact access, tracking URI, winner's curse
