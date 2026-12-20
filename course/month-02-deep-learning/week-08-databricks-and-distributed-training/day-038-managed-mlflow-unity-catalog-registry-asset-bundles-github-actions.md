# Day 38 — Managed MLflow on Databricks; Unity Catalog model registry; Databricks Asset Bundles + GitHub Actions

> **Month 2 · Week 8 · Session 38 of 120** · ~2 hours
> **Prerequisites:** Day 16 (MLflow tracking), Day 17 (model registry and aliases), Day 19 (GitHub Actions for ML), Day 36 (workspace and Git folders), Day 37 (Unity Catalog names)
> **You will leave with:** a training script that tracks, packages, registers and *gates* a PyTorch model with MLflow, on a laptop and on Databricks, unchanged; a self-contained model you have loaded in a process that cannot import your repository; a Databricks bundle (`databricks.yml`) that deploys the whole pipeline as code; and GitHub Actions workflows that deploy it with short-lived OIDC credentials and no stored secret

## Learning objectives

- **Explain** what "managed MLflow" adds on Databricks: workspace-hosted tracking, Unity Catalog as the model registry, and governance on models as UC objects.
- **Package** a PyTorch model plus its preprocessing as an MLflow `pyfunc` model that carries its own code, and **prove** it is self-contained.
- **Implement** an evaluation gate with aliases (`candidate`, `champion`, `previous`) and **read** the failure modes of simple gates.
- **Write** a bundle that defines a schema, an experiment, a registered model and a serverless job, and **validate** it.
- **Configure** GitHub Actions to validate and deploy it using OpenID Connect (OIDC) workload identity federation, with pinned actions.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 37 |
| 0:10–0:40 | Learn | Managed MLflow; UC registry; packaging; bundles; OIDC |
| 0:40–1:20 | Build | Train, register and gate locally; prove the model is self-contained |
| 1:20–1:45 | Build | Read the bundle and the workflows; validate them |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. What is a Delta table, physically?
2. Why does a Spark window use `rowsBetween(-50, -1)`?
3. What three privileges do you need to read `prod.ml.ci_runs_silver`?
4. What did the rolling-failure-rate feature do to test AUC, and what did we conclude?

<details>
<summary>Answers</summary>

1. Parquet files plus a `_delta_log` of commits listing which files belong to each version.
2. The frame covers the previous 50 rows and excludes the current one, so a row never sees its own label.
3. `USE CATALOG`, `USE SCHEMA`, `SELECT`.
4. +0.0003, inside the noise: report it as no detectable gain.

</details>

## Learn (30 min)

### 1. What "managed MLflow" means

**MLflow** is open source (Day 16). On Databricks it is **managed**: you do not run a tracking server or a database for it, and it integrates with the platform's identity and governance. Three differences from the laptop setup of Day 16–17:

| | Laptop (what we ran so far) | Databricks |
| --- | --- | --- |
| Tracking URI | `sqlite:///…/mlflow.db` | `databricks` (the workspace is the tracking server) |
| Experiment name | any string | an **absolute workspace path**, e.g. `/Users/you@example.com/ci-failure-net` |
| Model registry | local SQLite registry | **Unity Catalog**: `mlflow.set_registry_uri("databricks-uc")`, names `catalog.schema.model` |
| Who may do what | whoever has the file | UC privileges: `CREATE MODEL` on the schema to register; `EXECUTE` to use a model; ownership; audit and lineage |

In MLflow 3 (the version used here is 3.18) the Unity Catalog registry is the default on Databricks, and setting it explicitly is harmless and clearer. Two rules from the Databricks documentation ([models in Unity Catalog](https://docs.databricks.com/aws/en/machine-learning/manage-model-lifecycle/)) shape the code:

- **A model signature is required** to register into UC. A signature records the input and output columns and types; Day 38's script builds it with `infer_signature`.
- **Use aliases, not stages.** The old *stages* (`Staging`, `Production`) belong to the legacy workspace registry. UC uses *aliases*: a mutable, named pointer to a version, which is what Day 17 taught. Our pipeline uses `candidate`, `champion` and `previous`.

MLflow 3 also introduced the **logged model** as a first-class object: `log_model(name="model", …)` returns an object with a `model_uri` of the form `models:/<model_id>`. We register that URI. (Older code uses `artifact_path=`; it is deprecated in favour of `name=`.)

> **Infra analogy.** The UC registry is a container registry with RBAC and audit, where the "image" is a model and aliases are tags you move (`:champion` is `:latest` that someone has to be allowed to move). Where it breaks: a model version is *more* than a binary. It is a binary plus a signature, a lineage to the exact run and data, and metrics that should be treated as part of the release.

### 2. Packaging a model so it runs somewhere else

Registering `state_dict()` is not enough. To score a raw CI row you need the *preprocessor* (imputer, scaler, encoder fitted on the training data), the network, and the code that glues them together. The MLflow **pyfunc** flavour is a generic wrapper: a Python class with a `predict(context, model_input)` method, plus **artifacts** (files) that travel with it and **code paths** (Python source) that are copied into the model and put on `sys.path` at load time.

[`ci_serving.py`](../../../labs/week_08/ci_serving.py) is that class. It takes a *raw* DataFrame with the 17 input columns and returns a DataFrame with `failure_probability`. Inside, it loads three artifacts: `preprocessor.joblib`, `weights.pt` and `config.json`. The training script stages only the modules it needs (`stage_code`) into the model's `code/labs/` directory, and pins runtime requirements with `pip_requirements` (the CPU-suffixed torch version is stripped, so the model can be loaded on a different platform).

The test of a packaged model is not that it loads in the process that trained it, because that process has the whole repository on its `sys.path`. The test is to load it where the repository does not exist. [`serve_check.py`](../../../labs/week_08/serve_check.py) with `--isolate` removes the repository from `sys.path`, drops the editable-install hook and purges `labs` modules, then loads the model by URI and scores rows.

> **In production.** This is the difference between "works on my machine" and a deployable artifact. A model that only loads inside your repo cannot be served by Databricks Model Serving, a batch job on a different cluster, or a colleague's laptop.

> **Security note.** `pyfunc` stores the Python class with `cloudpickle`, and the preprocessor is a `joblib` file, which is pickle. MLflow warns on load that deserializing can execute arbitrary code. Only load models from registries you trust and control; UC's access control is what makes "trust" enforceable. Day 41 shows how `safetensors` removes this risk for weights.

### 3. The evaluation gate

A pipeline that always promotes its newest model is a deployment pipeline, not a *release* pipeline. A **gate** is an automatic check that decides whether a candidate may become the champion. Ours uses the **validation** AUC (so the test set stays unseen) and two rules, implemented as a pure function `decide_promotion` that is unit-tested without MLflow:

1. The candidate must reach a floor: `--min-auc` (default 0.68; the `prod` bundle target sets 0.70).
2. It must not be worse than the current champion by more than `--max-regression` (0.005).

Every new version gets the alias `candidate`. Only a version that passes gets `champion`, and the previous champion is kept as `previous` for a one-step rollback. The version's `val_auc` and `gate` outcome are recorded as model-version **tags**, so that the *next* run can read the champion's score from the registry rather than from a file.

Gates have known weaknesses. Say them out loud when you design one:

- **Ratchet drift.** A tolerance of 0.005 lets each new champion be slightly worse than the last. Many tiny regressions inside the tolerance accumulate into a large one. (We saw this in exploratory runs: re-running the same seed passed within tolerance.) Fixes: compare against a *fixed* reference as well as the champion, or track a held-out "golden" metric over time.
- **Validation reuse.** If you tune against the same validation set the gate uses, the gate measures your tuning, not the model.
- **A single metric.** AUC says nothing about calibration or slices (Day 35). A production gate would also check those.
- **A gate that never blocks is not a gate.** Test that it does block (below).

### 4. Declarative Automation Bundles

**Declarative Automation Bundles** let you describe a Databricks project as files: jobs, pipelines, experiments, schemas, registered models, permissions and the code to deploy. Databricks renamed them in 2026; the earlier name was **Databricks Asset Bundles (DABs)**, which is what the syllabus and most existing tutorials call them. The CLI commands, the `bundle` command group and the `databricks.yml` file did not change.

> **Infra analogy.** A bundle is Terraform-for-the-workspace scoped to one project: a declarative desired state, `validate` as the linter, `deploy` as `apply`, with *targets* playing the role of workspaces/environments. Where it breaks: a bundle also *uploads your code* (it syncs files to the workspace), so it is a deployer as well as a provisioner, and the job it creates is only run when you `bundle run` it or a trigger fires.

The commands ([bundle documentation](https://docs.databricks.com/aws/en/dev-tools/bundles/)):

| Command | What it does |
| --- | --- |
| `databricks bundle validate` | Loads the config, resolves variables and checks it against the schema; also contacts the workspace |
| `databricks bundle deploy` | Uploads the files and creates or updates the resources |
| `databricks bundle run <job_key>` | Runs a job from the bundle and waits for it |
| `databricks bundle destroy` | Removes what the bundle deployed |

Concepts used in our bundle:

- **Targets** (`dev`, `prod`) are named deployment environments, with their own host, variables and **mode**. `mode: development` prefixes the names of deployed resources with your username (the [deployment modes page](https://docs.databricks.com/aws/en/dev-tools/bundles/deployment-modes) describes the `[dev <you>]` prefix), pauses schedules and tags jobs, so you cannot collide with anyone. `mode: production` requires an explicit `root_path` and encourages a `run_as` identity that is a *service principal*, not a person.
- **Variables** (`${var.catalog}`) parametrize the bundle. **Resource references** (`${resources.registered_models.ci_failure_model.name}`) let one resource use another's resolved name, which matters because development mode *renames* resources (check the deployed name in Catalog Explorer; Unity Catalog identifiers have stricter rules than workspace objects, so the prefix is adapted): never hard-code a name that the bundle owns.
- **Resource keys are unique across resource types.** The bundle CLI rejects the same key used for, say, an experiment and a model. (We found this the hard way: it is why the keys are `ci_failure_experiment` and `ci_failure_model`.)
- **Serverless jobs** define a base `environment` (`environment_version` and a list of pip dependencies) and each task points at it with `environment_key`. There is no cluster section.

### 5. GitHub Actions to Databricks without a secret

The bad pattern: a long-lived Databricks personal access token in a GitHub secret. It never expires, it is tied to a person, and anyone who can edit a workflow can exfiltrate it.

The good pattern, from the [GitHub OIDC guide for Databricks](https://docs.databricks.com/aws/en/dev-tools/auth/provider-github): **OIDC workload identity federation**.

```mermaid
sequenceDiagram
    participant GH as GitHub Actions job
    participant IDP as GitHub OIDC provider
    participant DB as Databricks (account + workspace)
    GH->>IDP: request ID token (needs permissions: id-token: write)
    IDP-->>GH: signed JWT (iss, aud, sub = repo:ORG/REPO:environment:prod)
    GH->>DB: present JWT as credential for service principal CLIENT_ID
    DB->>DB: check federation policy (issuer, audience, subject)
    DB-->>GH: short-lived Databricks access token
    GH->>DB: databricks bundle validate / deploy / run
```

Setup has two halves.

**In Databricks (an account admin does this once):**

1. Create a **service principal** and grant it access to the workspace and the UC objects it must write (`USE CATALOG`, `USE SCHEMA`, `CREATE MODEL`, and so on).
2. Create a **federation policy** on the service principal that says which GitHub identities are trusted:

```bash
databricks account service-principal-federation-policy create <service-principal-id> --json '{
  "oidc_policy": {
    "issuer":   "https://token.actions.githubusercontent.com",
    "audiences": ["<your-databricks-account-id>"],
    "subject":  "repo:ORG/REPO:environment:prod"
  }
}'
```

The **subject** is the part that matters: it pins the policy to one repository *and one GitHub environment*, so a workflow on a branch, a fork or a different environment gets no credential. Using a GitHub **environment** (with required reviewers) is the recommended way to scope it. GitHub changed the subject format for repositories created, renamed or transferred on or after 15 July 2026: they embed numeric IDs, for example `repo:octo-org@123456/octo-repo@456789:environment:prod`. Copy the exact subject from a failed run's error message or from the [GitHub OIDC documentation](https://docs.github.com/en/actions/concepts/security/openid-connect) rather than guessing.

**In GitHub:**

- Give the job `permissions: id-token: write` (and `contents: read`).
- Set three environment variables: `DATABRICKS_AUTH_TYPE: github-oidc`, `DATABRICKS_HOST` and `DATABRICKS_CLIENT_ID` (the service principal's application ID, which is an identifier, not a secret, so use repository *variables*, not secrets).
- Install the CLI with the official action, [`databricks/setup-cli`](https://github.com/databricks/setup-cli).

OIDC authentication needs a recent CLI (v1.27 or later at the time of writing). Pull-request workflows from **forks** are not given an OIDC token by GitHub, so they can run tests but not talk to Databricks. And on Free Edition, account-level APIs (federation policies, service principals at the account) are not available: this part is for a paid workspace, or you use the documented fallback of an OAuth token for a service principal kept as a secret.

> **Pinning.** The Databricks docs show `databricks/setup-cli@main`. That follows the default branch, so a change there changes your pipeline. We pin the release tag `v1.32.0` (the setup-cli action has tags matching CLI releases). For third-party actions, a tag is acceptable; a full commit SHA is stricter. Which of these to require is a policy decision for your organization.

> **Gotcha (and a bug in Month 1).** `astral-sh/setup-uv` stopped publishing floating major tags after v7, so `@v10` does not resolve. The workflows here pin `@v10.4.2`. If you copy Day 19's workflow and the job fails at "Set up job" with *unable to find version*, this is why.

## Build (45 min)

### Step 1 — Train, register, gate

[`train_register.py`](../../../labs/week_08/train_register.py) is the whole pipeline in one file. It reuses the Week 5 training code (`labs.week_05.train`) and the Day 37 silver layer (`prepare`), tracks to MLflow, registers, applies the gate, and writes a model card. Locally it uses SQLite; on Databricks `configure_mlflow()` switches to the workspace and Unity Catalog on its own.

Run it three times in sequence against a clean local registry:

```bash
# 1. a first model: no champion yet
uv run python -m labs.week_08.train_register
# 2. an impossible floor: the gate must block
uv run python -m labs.week_08.train_register --min-auc 0.9
# 3. a deliberately worse model (1 epoch, different seed)
uv run python -m labs.week_08.train_register --epochs 1 --seed 5
```

Output from the reference run (each run takes about 18 seconds; run IDs omitted):

```text
model      : ci_failure_net v1
val AUC    : 0.6978   test AUC 0.7205 [0.6998, 0.7389]   logreg 0.7241
gate       : PASSED - no champion yet and the candidate clears the floor
aliases    : {'candidate': 1, 'champion': 1}

model      : ci_failure_net v2
gate       : BLOCKED - candidate val AUC 0.6978 is below the floor 0.9000
aliases    : {'candidate': 2, 'champion': 1}

model      : ci_failure_net v3
val AUC    : 0.6906   test AUC 0.7168
gate       : BLOCKED - candidate val AUC 0.6906 is worse than champion 0.6978 by more than 0.0050
aliases    : {'candidate': 3, 'champion': 1}
```

(Abridged: runs 2 and 3 also print a `val AUC` line, omitted here where unremarkable.)

**What just happened?**

1. Version 1 became both `candidate` and `champion`: there was no champion and it cleared the floor.
2. Version 2 was registered (so you can inspect it) but did *not* become champion: the impossible floor of 0.9 blocked it. Registration and promotion are separate decisions. Consumers load `models:/ci_failure_net@champion`, so they never see version 2.
3. Version 3 was the *regression* case: a worse network is blocked relative to the champion, and the reason says why.
4. **The deep model loses to logistic regression again.** Test AUC 0.7205 vs 0.7241 for the logistic regression baseline logged alongside it. This is Day 24's finding, now an *auditable* number in every run: the model card states "does not beat logistic regression". The point of the pipeline is not that the MLP is better; it is that you can see, for every version, what it is and is not.

Look at what was logged (open `uv run mlflow ui --backend-store-uri sqlite:///labs/week_08/output/mlflow.db --port 18281`, then stop it): parameters, per-epoch curves, the metrics above, `gate.json`, `model_card.md` and the model. Each model version carries `val_auc` and `gate` tags.

### Step 2 — Prove the model is self-contained

```bash
uv run python labs/week_08/serve_check.py --isolate \
    --tracking-uri sqlite:///labs/week_08/output/mlflow.db \
    --model-uri models:/ci_failure_net@champion --csv labs/data/ci_runs.csv
```

Output from the reference run (the long path is shortened):

```text
repo importable before load: False
labs imported from : …/artifacts/ci-failure-net/models/m-ea93c74d…/artifacts/code/labs
 failure_probability
              0.1253
              0.2494
              0.2521
              0.3260
              0.2185
```

**What just happened?** The process first made the course repository un-importable (`repo importable before load: False`), then loaded the *champion* by alias and scored five raw rows. The `labs` package it used came from `…/code/labs` *inside the model artifact*, which is the evidence that the model carries its own code. The five rows are the tail of the CSV, so the probabilities show the interface works, not that the model is good.

Inspect the artifact (about 1.9 MB): `MLmodel` (the flavor and a signature of 17 raw input columns, with `python_version` 3.12.3 and the MLflow version), `artifacts/{config.json,preprocessor.joblib,weights.pt}`, `code/labs/…`, `requirements.txt`, `conda.yaml`, `python_env.yaml` and an input example. MLflow also copied the project's `uv.lock` and `pyproject.toml` into the model (we saw this in the reference run). Check what a copied lock file reveals, such as private index URLs, before sharing a model.

### Step 3 — Read the bundle

[`bundle/databricks.yml`](../../../labs/week_08/bundle/databricks.yml) declares the bundle, its variables and two targets:

```yaml
bundle:
  name: ci-failure-net
include:
  - resources/*.yml
variables:
  catalog:     {default: workspace}       # the catalog a Free Edition workspace starts with
  schema_name: {default: ci_ml}
  min_auc:     {default: "0.68"}
targets:
  dev:
    mode: development
    default: true
  prod:
    mode: production
    workspace:
      root_path: /Workspace/Shared/.bundle/${bundle.name}/${bundle.target}
    variables: {min_auc: "0.70"}
    run_as: {service_principal_name: "<service principal application ID>"}
```

(Abbreviated; the file has the full host placeholders and `sync` rules.) [`bundle/resources/ci_failure_net.yml`](../../../labs/week_08/bundle/resources/ci_failure_net.yml) defines the resources:

```yaml
resources:
  schemas:
    ci_ml: {name: "${var.schema_name}", catalog_name: "${var.catalog}"}
  experiments:
    ci_failure_experiment:
      name: /Users/${workspace.current_user.userName}/${bundle.target}-ci-failure-net
  registered_models:
    ci_failure_model:
      name: ci_failure_net
      catalog_name: ${var.catalog}
      schema_name: ${resources.schemas.ci_ml.name}
      grants: [{principal: account users, privileges: [EXECUTE]}]
  jobs:
    train_ci_failure_net:
      environments:
        - environment_key: default
          spec: {environment_version: "4", dependencies: [mlflow>=3.0, scikit-learn, joblib, cloudpickle, torch]}
      tasks:
        - task_key: build_silver          # ingest: raw -> bronze -> silver (Spark)
          environment_key: default
          spark_python_task: {python_file: ../../job_entry.py, parameters: [ingest, --catalog, "${var.catalog}", …]}
        - task_key: train_register        # train, register, gate
          depends_on: [{task_key: build_silver}]
          environment_key: default
          spark_python_task: {python_file: ../../job_entry.py, parameters: [train, --experiment, …, --min-auc, "${var.min_auc}"]}
```

Things to notice:

- The job has **two tasks with a dependency**: `build_silver` (Day 37's Spark code, writing UC tables) then `train_register` (this session's script, reading `catalog.schema.ci_runs_silver`).
- The task parameters use resource *references* so they follow whatever name the bundle deployed, including in development mode.
- Both tasks run [`job_entry.py`](../../../labs/week_08/job_entry.py), a tiny dispatcher with `ingest` and `train` subcommands. Files deployed by a bundle are not a Git folder, so the repository root is *not* automatically on the Python path; `job_entry.py` adds it. The `sync.paths` entry makes the bundle upload the repository, minus `.venv`, `.git`, outputs and course text.
- The `prod` target is gated by `min_auc: "0.70"` and runs as a service principal. The same code, with a stricter floor.
- Models and schemas are *resources*: the bundle creates the UC schema and the registered model and grants `EXECUTE`. In `dev` mode the names are prefixed per developer.

### Step 4 — The workflows

[`workflows/databricks-validate.yml`](../../../labs/week_08/workflows/databricks-validate.yml) runs on pull requests that touch `labs/week_08/**`. It has two jobs: `test` (lint and the local tests, which need no Databricks), and `validate` (`environment: dev`, OIDC variables, `databricks bundle validate -t dev`). [`workflows/databricks-deploy.yml`](../../../labs/week_08/workflows/databricks-deploy.yml) runs on push to `main` (or manually) with `environment: prod`, `DATABRICKS_BUNDLE_TARGET: prod`, and the steps `bundle validate`, `bundle deploy`, `bundle run train_ci_failure_net`. Its `concurrency` group never cancels an in-flight deployment.

Design choices to defend in a review:

| Choice | Why |
| --- | --- |
| `id-token: write` at workflow level, nothing else writable | Least privilege: the job can mint an OIDC token and read the repo, and that is all |
| `environment: prod` on the deploy job | A required reviewer on the environment is the human approval; the federation policy trusts only this environment's subject |
| `DATABRICKS_CLIENT_ID` is a *variable* | It identifies the service principal; it is not a credential |
| Actions pinned to tags (`checkout@v7`, `setup-uv@v10.4.2`, `setup-cli@v1.32.0`) | Reproducible builds |
| `cancel-in-progress: false` for deploys | Cancelling half a `bundle deploy` leaves state half-applied |
| The model gate lives *inside the job* | The bundle deploys the pipeline; the pipeline decides whether the model is promoted |

Check them yourself, offline:

```bash
~/go/bin/actionlint labs/week_08/workflows/*.yml           # no output means clean
uv run pytest labs/week_08 -q -k "workflows or bundle"       # pins, OIDC, no DATABRICKS_TOKEN, unique keys
```

The tests assert that each workflow pins its actions to tags, sets `DATABRICKS_AUTH_TYPE: github-oidc`, never mentions `DATABRICKS_TOKEN`, that every parameter in the job reaches `train_register`'s argument parser, and that resource keys are unique across types. `actionlint` was clean on both files in the reference run.

> **Not executed in the reference run:** `databricks bundle validate`, `deploy` and `run`, and both workflows' Databricks steps. They need a workspace, a service principal and a federation policy; the host has none. `bundle validate` also contacts the workspace (it looks up the current user) so it cannot run offline: we installed CLI v1.32.0 and confirmed it parses the config and fails only at that network call. Instead, both YAML files were validated against the JSON schema printed by `databricks bundle schema`, and a deliberate typo in a key was caught. Expected behaviour per the [bundle documentation](https://docs.databricks.com/aws/en/dev-tools/bundles/) and [bundle resources reference](https://docs.databricks.com/aws/en/dev-tools/bundles/resources).

### Step 5 — Run it on Databricks (paid or Free workspace)

> **Not executed in the reference run:** requires a Databricks workspace and the Databricks CLI. Expected behaviour per the documentation above.

1. Install the CLI and authenticate: `databricks auth login --host https://<your-workspace>.cloud.databricks.com`.
2. Replace the `host` placeholders in `databricks.yml` (or export `DATABRICKS_HOST`).
3. From `labs/week_08/bundle/`: `databricks bundle validate -t dev`, then `databricks bundle deploy -t dev`.
4. `databricks bundle run -t dev train_ci_failure_net`. **Expected:** the job runs two tasks; the first creates `workspace.ci_ml.ci_runs_bronze` and `…_silver`; the second logs a run in your experiment and registers `workspace.ci_ml.ci_failure_net` (possibly with a development-mode name prefix) with aliases as above.
5. If the job fails on the PyPI install on **Free Edition**, remember its restricted outbound access (Day 36): check the task's error, and consider listing only what the environment lacks.
6. In *Catalog Explorer → Models*, find the model, open the version, and check the signature, tags, aliases and **lineage** back to the run.
7. Clean up: `databricks bundle destroy -t dev`.

## Reflect (15 min)

### Check your understanding

1. Name three differences between local MLflow and MLflow on Databricks.
2. Why must a UC model have a signature, and why use aliases instead of stages?
3. What does `--isolate` prove, and why can't you prove it in the training process?
4. Our gate allows a regression of up to 0.005 against the champion. How can that still lead to a bad model over time?
5. Why does the OIDC subject include the GitHub *environment*, and what does that protect against?
6. Why is `DATABRICKS_CLIENT_ID` a repository variable rather than a secret?
7. In development mode the deployed model name differs from the `ci_failure_net` you typed in the YAML, and your job fails to find it. What did you do wrong, and what is the fix?

<details>
<summary>Answers</summary>

1. Tracking URI (workspace vs SQLite file), experiment names (absolute workspace paths), registry (Unity Catalog `catalog.schema.model` with privileges and lineage vs a local registry), plus identity and audit.
2. The signature lets UC and serving validate inputs and outputs. Aliases are mutable pointers that match how deployment works (`champion` moves), whereas stages are a fixed legacy vocabulary tied to the workspace registry.
3. That the model carries every module and file it needs: it loaded with the repository unimportable. In the training process the repository is on `sys.path`, so a missing `code_paths` entry would go unnoticed.
4. Ratchet drift: each champion is compared only with its predecessor, so repeated small regressions inside the tolerance compound. Compare against a fixed reference too, or watch the metric over time.
5. It pins trust to one repository *and* one environment (with approvals). A workflow on another branch, environment or fork cannot mint a token that matches the policy, so it cannot deploy.
6. It is an identifier (the service principal's application ID), not a credential. The credential is the short-lived OIDC token that GitHub issues to a job matching the federation policy.
7. You hard-coded a name the bundle owns. Pass the resolved reference `${resources.registered_models.<key>.name}` as the job parameter, as the bundle does.

</details>

### Journal prompt

In `ml-lab/journal/day-038.md`: *"Describe the release process for a model (or any artifact) at a team you know. Who approves? Where does the approval live: in a ticket, a pull request, a button? What would an automatic gate catch, and what would it miss? If you had to defend a federation policy to a security team, what would you say about the subject?"*

### Study with NotebookLM

Add to your Week 8 notebook: this session, the [Databricks bundles documentation](https://docs.databricks.com/aws/en/dev-tools/bundles/), the [GitHub OIDC guide for Databricks](https://docs.databricks.com/aws/en/dev-tools/auth/provider-github), the [`databricks/setup-cli` repository](https://github.com/databricks/setup-cli) and [models in Unity Catalog](https://docs.databricks.com/aws/en/machine-learning/manage-model-lifecycle/).

Prompts to run:

1. "Explain OIDC workload identity federation between GitHub Actions and Databricks step by step, with the claims in the token and what the federation policy checks."
2. "Compare a Databricks bundle with Terraform and with a Helm chart: what each declares, what each deploys and where state lives."
3. "List ways a model-promotion gate can be gamed or can silently fail, and how to detect each."

## Stretch goals (optional)

- Fix the **ratchet drift**: record a fixed `reference` alias (the first accepted model) and require the candidate to stay within a larger tolerance of it. Add a test that a chain of small regressions is eventually blocked.
- Add slice and calibration checks (Day 35) to the gate, with the thresholds in the bundle variables.
- Add a `model_serving_endpoints` resource to the bundle for the champion, and read the docs on what Free Edition allows.
- Write a `workflow_dispatch` workflow that uses `databricks repos update` to refresh a production Git folder, and compare it with bundle deployment.
- Replace `pyfunc`/`cloudpickle` with a `safetensors` weights file plus a JSON config (a preview of Day 41).

## Further reading

- Databricks, [Declarative Automation Bundles](https://docs.databricks.com/aws/en/dev-tools/bundles/) (formerly Asset Bundles) and the [resources reference](https://docs.databricks.com/aws/en/dev-tools/bundles/resources).
- Databricks, [Authenticate with GitHub OIDC](https://docs.databricks.com/aws/en/dev-tools/auth/provider-github).
- GitHub, [`databricks/setup-cli`](https://github.com/databricks/setup-cli) and [OpenID Connect in GitHub Actions](https://docs.github.com/en/actions/concepts/security/openid-connect).
- Databricks, [Manage model lifecycle in Unity Catalog](https://docs.databricks.com/aws/en/machine-learning/manage-model-lifecycle/).
- MLflow, [`mlflow.pyfunc` API reference](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.pyfunc.html) and [MLflow models](https://mlflow.org/docs/latest/ml/model/) (including `code_paths`).
- Tomorrow: [Day 39](day-039-distributed-training-concepts-ddp-fsdp-model-parallel-when-you-need-them.md), distributed training.

## New terms

**managed MLflow**, **experiment path**, **model signature**, **alias**, **pyfunc**, **code paths**, **model card**, **evaluation gate**, **ratchet drift**, **Declarative Automation Bundle (Databricks Asset Bundle)**, **target**, **bundle variable**, **resource reference**, **OIDC workload identity federation**, **federation policy**, **subject claim**, **service principal**, **action pinning**
