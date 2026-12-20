# Day 36 — Databricks fundamentals: workspace, compute, notebooks, Git folders with GitHub

> **Month 2 · Week 8 · Session 36 of 120** · ~2 hours
> **Prerequisites:** Day 16 (MLflow tracking), Day 19 (GitHub Actions for ML), Day 30 (config and seeds), Day 35 (evaluation)
> **You will leave with:** a working mental model of a Databricks account, workspace and compute; a notebook you can run on a laptop *and* in a workspace; a Git-folder workflow that keeps your GitHub repository as the source of truth; and a clear picture of what the free tier can and cannot do

## Learning objectives

- **Describe** the Databricks object hierarchy (account, workspace, Unity Catalog metastore) and the control-plane/compute-plane split.
- **Choose** between serverless compute, classic compute and SQL warehouses for a workload.
- **Write** a notebook in Databricks *source format* so it diffs cleanly in Git, and **run** the same file locally.
- **Explain** how Git folders connect a workspace to GitHub, and why "the repo is the source of truth, the workspace is a checkout" is the rule.
- **State** the limits of Databricks Free Edition so you can plan Days 36–40 around them.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 35 |
| 0:10–0:45 | Learn | Platform map; compute; notebooks; Git folders; Free Edition |
| 0:45–1:25 | Build | Run the "hello" notebook locally; the workspace walkthrough |
| 1:25–1:45 | Build | Write code that runs in both places |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Why is "the model scored 0.72 AUC" not an evaluation? Name two other things you would ask for.
2. What does a reliability table show?
3. Why look at *confident* mistakes first?
4. Why do overlapping slices count as one finding?

<details>
<summary>Answers</summary>

1. It has no interval and no breakdown. Ask for a confidence interval, slice results, calibration, robustness probes or an error analysis.
2. For each bin of predicted probability, the observed failure rate. A calibrated model's bins sit on the diagonal.
3. A confident error is a label error, an ambiguous example or a real blind spot, and each needs a different fix.
4. They contain the same rows, so they carry the same information.

</details>

## Learn (35 min)

### 1. Why a platform at all?

Everything so far ran on one machine: your laptop or a CI runner. That stops working for three reasons that are mostly *not* about ML:

1. **Data gravity.** The data lives in a warehouse or object store, is too big or too sensitive to copy to a laptop, and has an owner who wants to know who touched it.
2. **Compute you don't want to babysit.** Training and feature jobs need machines that start on demand, scale, and go away.
3. **Governance.** Someone has to answer "who can read this table, which model was trained on it, and who deployed it?"

**Databricks** is a data and AI platform built around the **lakehouse** idea: keep data in open file formats on cloud object storage (Parquet, managed as **Delta Lake** tables), put one governance layer over it (**Unity Catalog**), and run SQL, Spark, Python and ML workloads on the same data. You will meet Delta and Unity Catalog on Day 37; today is the *workspace*.

> **Infra analogy.** Think of it as a managed platform made of three things you already know: an identity/billing boundary (like an Azure tenant and subscription), a managed compute service (like Azure Batch or AKS with autoscaling, but wired to a notebook UI), and a catalog/policy layer over storage (like Purview plus RBAC on a storage account). Where the analogy breaks: those are separate Azure services you compose; Databricks sells them as one product with one permission model, which is its pitch and its lock-in.

### 2. The object hierarchy and the two planes

Verified against the [Databricks architecture overview](https://docs.databricks.com/aws/en/getting-started/high-level-architecture):

| Object | What it is | Analogy |
| --- | --- | --- |
| **Account** | The top-level construct: identities (users, groups, **service principals**), billing, and the list of workspaces and metastores | Tenant plus billing account |
| **Workspace** | The collaboration environment where people run notebooks, jobs and ML training | A subscription/resource group with a web UI |
| **Unity Catalog metastore** | The governance system for tables, volumes and ML models, with a three-level namespace `catalog.schema.object` | A shared metadata and RBAC layer over storage |

Databricks runs in two **planes**:

- The **control plane** is the backend services Databricks manages: the web application, the job scheduler, the notebook service. It lives in Databricks' account, not yours.
- The **compute plane** is where your data is processed. For **serverless** compute it is Databricks-managed and sits in a serverless compute plane in Databricks' account; for **classic** compute it is virtual machines in *your* cloud account, in your network.

That split is the thing to remember when a security review asks "where does my data go?": the compute plane is where data is read and processed, and with classic compute that is your network. The Azure flavour of the product ([Azure Databricks](https://learn.microsoft.com/en-us/azure/databricks/)) is a first-party Azure service with the same concepts; the examples here use the cloud-neutral names.

### 3. Compute: three families

From the [compute documentation](https://docs.databricks.com/aws/en/compute/):

| Family | What it is | Use it for | You manage |
| --- | --- | --- | --- |
| **Serverless compute** | On-demand compute Databricks provisions and scales for notebooks, jobs and pipelines | Most things, especially when you want zero setup | Almost nothing: you pick a base **environment** (Python version and libraries) |
| **Classic compute** | Clusters you create and configure: **standard** (multi-user, user isolation) or **dedicated** (one user or group) access mode, with instance types, autoscaling and pools | GPUs, custom libraries, init scripts, specific VM sizes, long-running jobs with tuned machines | Instance type, size, runtime version, autoscaling, auto-termination |
| **SQL warehouses** | Compute tuned for SQL and BI, in serverless or classic form | Dashboards, BI tools, ad-hoc SQL | Size (T-shirt sizes) |

Two more terms you will see constantly:

- The **Databricks Runtime (DBR)** is the managed image on classic compute: Spark, Python, a curated set of libraries. The **Runtime for Machine Learning** adds PyTorch, scikit-learn, MLflow and friends. Serverless compute uses *environment versions* instead, which pin the Python version and a default library set.
- **All-purpose compute** is interactive (notebooks, shared); **jobs compute** is created for one scheduled run and torn down. Jobs compute is cheaper per unit of work, which is why production runs belong in jobs, not on the notebook cluster someone left running.

> **In production.** The expensive mistake is an idle all-purpose cluster. Auto-termination is a setting; set it. Cost control is the same discipline as for any cloud VM: tags, budgets, and policies that cap what users may create.

### 4. Notebooks, and why you will use source format

A Databricks **notebook** is an ordered list of cells (Python, SQL, Markdown) executed on attached compute. In a notebook, three objects exist before you type anything: `spark` (a `SparkSession`), `dbutils` (file, secret and widget utilities) and `display()` (rich output). **Magic commands** switch a cell's language or behaviour: `%sql`, `%md`, `%pip`, `%run`.

Notebooks come in two file formats. The default `.ipynb` stores outputs, execution counts and metadata as JSON, which makes diffs noisy. **Source format** stores a notebook as a plain `.py` file:

```python
# Databricks notebook source
# MAGIC %md
# MAGIC # A Markdown cell: every line starts with "# MAGIC"

# COMMAND ----------

print("A Python cell")     # cells are separated by this exact marker line
```

The first line is a marker; `# COMMAND ----------` separates cells; non-Python cells are `# MAGIC` lines. A source-format file is a normal Python file (it runs, lints and diffs like any other), and Databricks renders it as a notebook when it sees the header ([format documentation](https://docs.databricks.com/aws/en/notebooks/notebook-export-import)). That is exactly what you want in Git: no outputs committed, one line changed per edit.

> **Gotcha.** A `notebook_task` in a job needs the source-format header; without it the file is a plain script, not a notebook. (Day 38 uses plain Python files for job tasks, which avoids the question.)

### 5. Git folders: the workspace is a checkout

**Databricks Git folders** (formerly *Repos*) are a Git client inside the workspace. From [the documentation](https://docs.databricks.com/aws/en/repos/): you clone a remote repository into a folder, switch branches, commit, push, pull and resolve conflicts from the UI, and the same operations are available through an API for CI/CD. GitHub, GitHub Enterprise Cloud and Server, GitLab, Bitbucket and Azure DevOps are supported.

The model is the one you already use for any deployment:

```mermaid
flowchart LR
    A["GitHub repo<br/>(source of truth)"] -->|"clone / pull"| B["User Git folder<br/>/Workspace/Users/you/ml-lab"]
    B -->|"commit + push<br/>on a feature branch"| A
    A -->|"merge to main triggers CI"| C["Production Git folder<br/>(read-only for humans)"]
    A -->|"Day 38: bundle deploy"| D["Jobs and models<br/>in the workspace"]
```

Rules that follow from the docs ([CI/CD with Git folders](https://docs.databricks.com/aws/en/repos/ci-cd)):

- **Each developer works on their own branch in their own folder** under `/Workspace/Users/<email>/`.
- **Production Git folders are updated only by automation.** An admin creates them outside user folders; a *service principal* with a Git credential pulls the deployment branch when a pull request merges. Humans get run-only access. In CI this is a `databricks repos update` call, authenticated with the OIDC flow you will see on Day 38.
- **For the training pipeline itself, Databricks recommends bundles.** The same page says to use Declarative Automation Bundles to package and deploy CI/CD workflows, and to use a production Git folder only if you want to deploy just code. That is Day 38.
- **The root of a Git folder is on the Python path**, so `from labs.week_08.dbx import on_databricks` works in a notebook inside the folder without `sys.path` edits ([Python modules in Git folders](https://docs.databricks.com/aws/en/ldp/import-workspace-files)). Code that is not in a Git folder (a bundle-deployed job, for example) does not get that for free, which is why `labs/week_08/job_entry.py` adds the repository root itself.

Connecting to GitHub needs a credential: either the Databricks GitHub app (Linked accounts in your user settings) or a personal access token. For automation, give a *service principal* its own Git credential rather than reusing a person's ([service principal automation](https://docs.databricks.com/aws/en/repos/automate-with-sp)).

### 6. Databricks Free Edition

[Free Edition](https://docs.databricks.com/aws/en/getting-started/free-edition) is a no-cost workspace for learning; it replaced the legacy Community Edition, which was retired in 2025. Sign-up is by email, Google or Microsoft account. The [limitations page](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations) is the authority; as of this writing the ones that matter for this course are:

| Limit | Consequence for you |
| --- | --- |
| **Serverless compute only**; no custom compute configurations | No GPU clusters, no init scripts, no instance types. Day 39's real multi-GPU work cannot run here |
| Outbound internet is restricted to trusted domains | `pip install` from PyPI and the Hugging Face Hub may or may not be reachable; check before relying on them |
| One SQL warehouse (2X-Small), at most 5 concurrent job tasks per account, one active pipeline per pipeline type, no GPU serving endpoints | Fine for a lab, not for a team |
| A fair-usage quota: exceed it and compute is shut down for the rest of the day (data and settings are kept) | A long training run can exhaust the day's budget |
| No R or Scala, no account console or account-level APIs | The bundle OIDC federation policy in Day 38 is an *account-level* operation; you can read it, not run it, on Free Edition |
| Unity Catalog is preconfigured; the default catalog is named `workspace` | Our bundle defaults use `workspace` for exactly this reason |
| No SLA or support | It's for learning |

> **Rule.** Read the limitations page the day you plan to depend on a feature. Limits and quotas change; the course text will age faster than that page.

## Build (40 min)

### Step 1 — Run the notebook locally

The lab file [`day_036_hello_databricks.py`](../../../labs/week_08/notebooks/day_036_hello_databricks.py) is a source-format notebook with six cells: three Markdown, three Python. The helper [`dbx.py`](../../../labs/week_08/dbx.py) holds the glue: `on_databricks()` (is `DATABRICKS_RUNTIME_VERSION` in the environment?), `configure_mlflow()` (SQLite locally; the workspace tracking server and the Unity Catalog registry on Databricks), and a small runner that executes a source notebook on your machine and skips the `# MAGIC` cells.

```bash
uv run python -m labs.week_08.run_notebook labs/week_08/notebooks/day_036_hello_databricks.py
```

Output from the reference run:

```text
python        : 3.12.3 Linux-7.0.0-42-generic-x86_64-with-glibc2.39
on Databricks : False
runtime       : (not on Databricks)
spark available: False
tracking : sqlite:////home/raykao/Projects/github.com/raykao/ml-engineering-workshop.worktrees/month-02/labs/week_08/output/mlflow.db
registry : sqlite:////home/raykao/Projects/github.com/raykao/ml-engineering-workshop.worktrees/month-02/labs/week_08/output/mlflow.db
run id   : 956435f1e3044531a6a1664e29bcde06
```

**What just happened?** The same file that Databricks renders as a notebook ran as a script. Three decisions were made by looking at the *environment* rather than at a flag: Spark was not found (`NameError`, caught), `on_databricks()` was false, and MLflow therefore used a local SQLite file, in which the experiment and run were recorded. Your paths and run ID will differ. On Databricks the same cells will pick `databricks` and `databricks-uc`.

> **Gotcha.** `DATABRICKS_RUNTIME_VERSION` is a widely used convention for "am I on a Databricks cluster or serverless environment?", not a documented API contract, and it is *not* set everywhere (Model Serving containers, for example). It is fine for choosing a tracking backend; don't build security decisions on it.

### Step 2 — The workspace walkthrough

> **Not executed in the reference run:** requires a Databricks workspace (the host has none). Expected behaviour per the [Free Edition documentation](https://docs.databricks.com/aws/en/getting-started/free-edition) and the [Git folders documentation](https://docs.databricks.com/aws/en/repos/git-operations-with-repos).

1. **Create the workspace.** Sign up for Free Edition (email, Google or Microsoft). Databricks creates a workspace with serverless compute and default storage.
2. **Link GitHub.** *Settings → Linked accounts → Git integration → GitHub* and authorize the Databricks GitHub app (or add a fine-grained personal access token limited to your `ml-lab` repository).
3. **Clone.** *Workspace → Create → Git folder*, paste your `ml-lab` repository URL, and create it. You get a folder under `/Workspace/Users/<you>/`.
4. **Open the notebook.** Open `labs/week_08/notebooks/day_036_hello_databricks.py`. It should render as six cells. If it renders as one block of text, the first line is not exactly `# Databricks notebook source`.
5. **Attach and run.** Pick **Serverless** in the compute selector and *Run all*. Expected: `on Databricks : True`, a `runtime` value (the environment's version string), `spark available: True`, and a one-row table with `catalog = workspace` and a schema (typically `default`). MLflow should report tracking `databricks` and registry `databricks-uc`.
6. **Round-trip a change.** Edit a Markdown cell, then use the Git folder's *Commit & Push* to a new branch, open a pull request on GitHub, and confirm the diff shows only that line. That diff is the payoff of source format.

If any step behaves differently from what is written here, trust the workspace and the current docs, and write the difference in your journal; that is the realistic way these platforms change under you.

### Step 3 — Write once, run in both places

Three habits make code portable between the laptop and Databricks. All of them appear in Days 37–40.

1. **Detect, don't configure.** Look at the environment (`spark` exists? `on_databricks()`?), not at a flag you must remember to flip.
2. **Keep the platform out of the logic.** Put training and data-prep logic in plain Python modules (`labs/week_08/data_prep.py`, `train_register.py`) that import neither `pyspark` nor `dbutils`; keep Spark in separate files (`labs/week_08/spark/`). Logic you can test on a laptop is logic you can trust on a cluster.
3. **Name things in one place.** A Unity Catalog object is `catalog.schema.name`; a local one is `name`. `qualified_model_name()` is the single function that knows the difference.

## Reflect (15 min)

### Check your understanding

1. What is the difference between an account, a workspace and a metastore?
2. A security reviewer asks where your data is processed. What is your answer for classic compute, and for serverless compute?
3. You need an A100 for a fine-tuning run. Which compute family, and can you do it on Free Edition?
4. Why store notebooks in source format in Git?
5. A teammate edits the production Git folder directly in the UI to hot-fix a bug. What is wrong with that, and what is the right path?
6. `on_databricks()` returns `True` in your notebook but `False` in a model-serving container that runs the same module. What should that tell you about using it?

<details>
<summary>Answers</summary>

1. The account is the top-level identity/billing construct and contains workspaces and metastores. A workspace is the collaboration and compute environment. A metastore is the Unity Catalog governance layer for data and models, attached to one or more workspaces in a region.
2. Classic compute processes data in virtual machines in *your* cloud account and network. Serverless compute runs in a Databricks-managed serverless compute plane in Databricks' account, inside a network boundary for your workspace.
3. Classic compute with a GPU instance type (or the serverless GPU option on a paid workspace). Not on Free Edition, which is serverless-only with no custom configurations and no GPU serving.
4. A plain `.py` file diffs by line, carries no outputs or execution counts, lints and runs like any Python file, and is what Databricks needs to render a notebook. `.ipynb` JSON produces noisy diffs and can leak outputs (data) into Git.
5. Production Git folders should be updated only by automation after a reviewed merge; a manual edit means production no longer matches any commit. The right path is a branch, a pull request, review, merge, then the automated pull or bundle deploy.
6. It is a convention set by the Databricks Runtime and serverless environments, not an API guarantee; other Databricks-hosted runtimes may not set it. Use it for low-stakes choices (which MLflow backend) and prefer explicit configuration for anything that matters.

</details>

### Journal prompt

In `ml-lab/journal/day-036.md`: *"Compare Databricks to a platform you know: Azure ML, Synapse, Fabric, or a Kubernetes-based stack you or a customer runs. For each of identity, compute, data catalog and CI/CD, write what is the same and what is different. Where would you be most nervous about lock-in?"*

### Study with NotebookLM

Create a Week 8 notebook: this session and the Databricks pages linked below, [High-level architecture](https://docs.databricks.com/aws/en/getting-started/high-level-architecture), [Compute](https://docs.databricks.com/aws/en/compute/) and [Git folders](https://docs.databricks.com/aws/en/repos/).

Prompts to run:

1. "Draw a text diagram of account, workspace, metastore, control plane and compute plane, and label what runs where."
2. "When would I choose serverless compute over classic compute, and when the reverse? Give me a decision list."
3. "Quiz me: ten questions on Git folders and CI/CD with Databricks, with the reasoning in the answers."

## Stretch goals (optional)

- Export a notebook from the workspace as source format and diff it against the repository file. What did Databricks add?
- Install the [Databricks CLI](https://docs.databricks.com/aws/en/dev-tools/cli/) and run `databricks auth login` against your Free Edition workspace; run `databricks clusters spark-versions` or `databricks current-user me` to confirm. (You will need the CLI on Day 38.)
- Compare the Free Edition limits with the paid tier: which of them would block *your* team's workload?

## Further reading

- Databricks, [Free Edition limitations](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations).
- Databricks, [Serverless compute for notebooks](https://docs.databricks.com/aws/en/compute/serverless/notebooks) and [limitations](https://docs.databricks.com/aws/en/compute/serverless/limitations).
- Databricks, [CI/CD with Databricks Git folders](https://docs.databricks.com/aws/en/repos/ci-cd).
- Microsoft Learn, [Azure Databricks documentation](https://learn.microsoft.com/en-us/azure/databricks/) if you work in an Azure context.
- Tomorrow: [Day 37](day-037-lakehouse-data-delta-lake-unity-catalog-spark-dataframes-for-ml-data-prep.md), the data layer.

## New terms

**lakehouse**, **account**, **workspace**, **control plane**, **compute plane**, **serverless compute**, **classic compute**, **SQL warehouse**, **Databricks Runtime (DBR)**, **all-purpose compute**, **jobs compute**, **notebook**, **source format**, **magic command**, **Git folder**, **production Git folder**, **service principal**, **Free Edition**
