# Day 18 — Data and artifact versioning with DVC

> **Month 1 · Week 4 · Session 18 of 120** · ~2 hours
> **Prerequisites:** Day 16–17 (MLflow tracking and registry), comfortable with Git branches and tags
> **You will leave with:** a scripted DVC (Data Version Control) project in which the dataset, the three-stage pipeline, its parameters and its metrics are versioned together, so that `git checkout v1.0 && dvc checkout` brings back the exact data, model and numbers of an older release.

## Learning objectives

- **Explain** why Git alone doesn't version datasets and models well, and how content-addressed storage solves it.
- **Use** DVC's core commands: `dvc init`, `dvc add`, `dvc remote`, `dvc push` / `pull`, `dvc checkout`.
- **Define** a pipeline in `dvc.yaml` with stages, dependencies, outputs, parameters and metrics, and predict which stages `dvc repro` will rerun after a change.
- **Compare** experiments with `dvc params diff`, `dvc metrics diff` and `dvc exp`.
- **Choose** between DVC and Git Large File Storage (LFS) for a given repository, and write a data card for a dataset version.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:50 | Learn | Git's limits, content addressing, DVC data versioning, remotes, pipelines, experiments, LFS, data cards |
| 0:50–1:45 | Build | Run and dissect the scripted DVC demo; reproduce an old version; try it on your `ml-lab` repo |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Yesterday you registered `build-failure-predictor` v1. Which of these can you get back from the registry alone: the weights, the code version, the hyperparameters, the exact training rows?
2. An image tag `myapp:prod` and an image digest `myapp@sha256:4f1c…` both identify an image. Which one can change over time, and why are digests safer for reproducible deployments?
3. Your training data is a 2 GB comma-separated values (CSV) file that changes weekly. What would go wrong if you committed it to Git?

<details>
<summary>Answers</summary>

1. The weights (the model artifact), the hyperparameters (logged params of the source run) and the code version (the run's `mlflow.source.git.commit` tag, when run from a Git repo). The **exact training rows aren't**. The run may have logged a dataset name and digest, but not the data itself. That's today's gap.
2. The tag can be moved to point at a different image. The digest is a hash of the image's content, so it can only ever mean one image. Deploying by digest guarantees that what you tested is what runs.
3. Every version is stored in full forever, because Git can't produce useful diffs of most large or binary files. Clones get slow and huge, hosting providers reject files above their size limits (GitHub blocks files over 100 MB), and diffs of a 2 GB CSV are unreadable.

</details>

## Learn (40 min)

### Why Git isn't enough for data

A model is a function of **code + data + configuration**. Git versions code and configuration very well. For data it falls short in four ways:

- **Size:** Git keeps every version of every file in every clone. A weekly 2 GB dataset adds roughly 100 GB of history per year to every clone.
- **Binary diffs:** Git's compression works on similar text. Parquet files, images and model weights barely compress across versions, so each version is stored nearly in full.
- **Hosting limits:** GitHub warns above 50 MB and blocks files over 100 MB.
- **Partial access:** to train on one version you need just that version, not all of history.

So the data has to live somewhere else, typically object storage. But you still want Git's model: commit, branch, tag, checkout. The trick is to keep a *small, text pointer* in Git that names the data by its content.

### Content-addressed storage: you already know this

You already use **content-addressed storage** every day. A container image layer is stored under the hash of its bytes (`sha256:…`). Two images sharing a base layer store it once. Pulling an image you already have is a no-op, and a digest can never point at different content. Git itself stores objects by hash too.

**DVC (Data Version Control)** applies the same idea to data files:

| Container world | DVC |
| --- | --- |
| Layer blob stored as `sha256:<digest>` | File stored in the cache at `.dvc/cache/files/md5/<first 2 chars>/<rest of hash>` |
| Image manifest listing layer digests | A small `.dvc` file (or `dvc.lock`) listing file hashes, committed to Git |
| Registry (Azure Container Registry (ACR), Docker Hub) | DVC **remote**: a folder, Azure Blob, Amazon S3 (Simple Storage Service), Google Cloud Storage (GCS), SSH (Secure Shell), … |
| `docker push` / `docker pull` | `dvc push` / `dvc pull` |
| Same layer is stored once | Same file content is stored once, however many commits reference it |

When you run `dvc add data/ci_runs.csv`, DVC does four things:

1. It hashes the file (MD5, message digest 5, used here as a fingerprint rather than for security).
2. It moves the file's content into the local **DVC cache** under that hash, and links or copies it back into your workspace.
3. It writes a pointer file, `data/ci_runs.csv.dvc`, which you commit:

   ```yaml
   outs:
   - md5: fbfbe529c813b0ebdf9c708747c948a4
     size: 1929572
     hash: md5
     path: ci_runs.csv
   ```

4. It adds `/ci_runs.csv` to `data/.gitignore`, so Git never sees the real file.

The Git commit now pins the data version, exactly as a manifest pins layers. `git checkout <old commit>` brings back the old pointer. Then **`dvc checkout`** makes the workspace file match it, taking the content from the cache (or `dvc pull` first, if the cache doesn't have it).

### Remotes: the cache's registry

The local cache lives on your laptop. A **DVC remote** is shared storage where `dvc push` uploads cache entries and `dvc pull` downloads them. A teammate's fresh clone gets the pointers from Git and the bytes from the remote. In the lab the remote is a local folder. In a team it's object storage:

```bash
# Azure Blob Storage (needs the extra: uv add "dvc[azure]")
dvc remote add -d storage azure://ml-data/build-failure
dvc remote modify storage account_name mystorageacct
# Authentication defaults to Azure's DefaultAzureCredential (az login, managed identity,
# workload identity federation in pipelines). Secrets, if you must use them, go in .dvc/config.local:
#   dvc remote modify --local storage connection_string '...'

# Amazon S3 (needs: uv add "dvc[s3]")
dvc remote add -d storage s3://my-ml-bucket/build-failure
```

`.dvc/config` is committed. `.dvc/config.local` is git-ignored and holds credentials. Prefer identity-based access, such as the Storage Blob Data Contributor role for the pipeline's identity. Day 19 uses OpenID Connect (OIDC) federation from continuous integration (CI) for exactly this.

> **In production:** the remote is shared, append-mostly storage, just like an image registry. Turn on soft delete or versioning on the bucket, give CI a role that can write but not delete, and run `dvc gc` (garbage collection) only deliberately, with `--all-commits` or `--all-tags`, so you don't drop data an old tag still points at.

### Pipelines: `make` for machine learning (ML), keyed on content

Versioning data files is half of DVC. The other half is **pipelines**: a `dvc.yaml` that declares each step's command, inputs and outputs, so DVC knows what to rerun when something changes. This is the lab's pipeline:

```yaml
stages:
  prepare:
    cmd: python src/prepare.py
    deps: [data/ci_runs.csv, src/prepare.py]
    params: [prepare]                 # the `prepare:` section of params.yaml
    outs: [data/prepared]
  train:
    cmd: python src/train.py
    deps: [data/prepared/train.parquet, src/train.py, src/pipeline.py]
    params: [train]
    outs: [models/model.joblib]
  evaluate:
    cmd: python src/evaluate.py
    deps: [data/prepared/test.parquet, models/model.joblib, src/evaluate.py, src/pipeline.py]
    params: [evaluate]
    metrics:
      - metrics.json: {cache: false}  # small; keep it in Git so diffs work everywhere
```

Each **stage** has:

- **deps** (dependencies): files whose content the stage reads.
- **params**: specific keys in `params.yaml` (hyperparameters, thresholds, split fractions).
- **outs** (outputs): files the stage produces, cached by DVC like `dvc add`ed files.
- **metrics**: small JavaScript Object Notation (JSON) or YAML (YAML Ain't Markup Language) files of numbers that DVC can show and diff.

DVC builds the graph from these declarations. `dvc dag` draws it: `data/ci_runs.csv.dvc → prepare → train → evaluate`, with prepare feeding evaluate directly too.

`dvc repro` runs the pipeline. After each stage it records the hashes of every dep, param and out in **`dvc.lock`**, which you commit. Next time, a stage reruns only if one of its recorded hashes or params changed. This is like `make`, but keyed on content hashes instead of timestamps, and the lock file is shared through Git. Like a container build cache, an unchanged step is skipped. Unlike a typical Dockerfile, a change only invalidates the stages downstream of it in the graph, not every later step.

A useful consequence: if a stage's outputs for exactly these inputs are already in the cache (because you ran this combination before), DVC restores them instead of recomputing. It prints `Stage 'train' is cached - skipping run, checking out outputs`. This is the **run cache**.

> **In production:** list *code* as a dependency too (`src/train.py`, `src/pipeline.py`). Otherwise a code change won't trigger a retrain, and your `dvc.lock` will claim a model was built from code that didn't build it.

### Parameters, metrics and experiments

Because `params.yaml` and `metrics.json` are in Git, DVC can compare them across any two commits, tags or the workspace:

- `dvc params diff [rev]`: which parameters changed.
- `dvc metrics show` / `dvc metrics diff [rev]`: metric values and their deltas.

For quick "what if" changes, **`dvc exp run -S train.hyperparams.alpha=10`** sets a parameter, runs the pipeline and saves the result as an **experiment**: a hidden Git reference you can list (`dvc exp show`), compare, turn into a branch (`dvc exp branch`) or throw away, without cluttering your branch with commits.

How does this overlap with MLflow? They have different centres of gravity, and many teams use both:

| Question | Better answered by |
| --- | --- |
| "Which exact data, code and params produced the model in tag `v1.0`? Rebuild it." | DVC (Git-native, rebuildable) |
| "Show me the 200 sweep runs, their curves and plots; who ran what, when?" | MLflow (searchable database, UI) |
| "Which model is in production; promote and roll back." | MLflow Model Registry |

The capstone uses DVC for data and pipeline reproducibility, and MLflow for tracking and the registry. The training stage logs to MLflow, and the MLflow run records the Git commit, which pins the DVC data version.

### DVC or Git LFS?

**Git LFS (Large File Storage)** is a Git extension that also replaces large files with pointers. These contain a SHA-256 (Secure Hash Algorithm, 256-bit) object identifier instead of an MD5. The real content goes to an LFS server, which on GitHub is GitHub's own LFS storage, metered against your plan.

| | Git LFS | DVC |
| --- | --- | --- |
| Setup for collaborators | `git lfs install`; then transparent on clone and checkout | Install DVC; explicit `dvc pull` / `dvc checkout` |
| Storage | LFS server, usually the Git host's | Any object storage you control (Blob, S3, GCS, SSH, local) |
| Pipelines, params, metrics | No | Yes (`dvc.yaml`, `repro`, `metrics diff`, `exp`) |
| Best for | Binary assets that change rarely: images, fixture files, small pretrained weights, design files | ML datasets and model artifacts that change often, are large, and are produced by pipelines |
| Cost model | Host's LFS storage and bandwidth quotas | Your cloud storage bill |

A rule of thumb: if the large file is an *input asset* that people edit by hand, use LFS. If it's *data or a model produced by a process* you want to rerun, use DVC. They can coexist in one repository.

### Data cards: documentation per data version

A pointer tells you *which* bytes you used, not *what they mean*. A **data card** is a short README for a dataset: source, collection process, time range, fields, known issues, licence and intended use. It's similar in spirit to "Datasheets for Datasets" (Gebru et al.) and Google's Data Cards. Version it right next to the `.dvc` pointer, so every data version has matching documentation. The lab includes one: [labs/week_04/dvc_project/DATA_CARD.md](../../../labs/week_04/dvc_project/DATA_CARD.md). On Day 20 you'll write its counterpart for the model, the model card.

## Build (55 min)

Reference solution: [labs/week_04/dvc_project/](../../../labs/week_04/dvc_project/). It contains [params.yaml](../../../labs/week_04/dvc_project/params.yaml), [dvc.yaml](../../../labs/week_04/dvc_project/dvc.yaml), the three stage scripts in `src/`, a data card, and [run_demo.sh](../../../labs/week_04/dvc_project/run_demo.sh), which builds a throwaway Git + DVC repository and walks through every command below.

### Step 1 — Run the whole demo (5 min)

```bash
bash labs/week_04/dvc_project/run_demo.sh 2>&1 | tee labs/week_04/output/dvc_demo.log
```

It takes about 40 seconds. It creates three folders under `labs/week_04/output/` (git-ignored):

- `dvc-demo/`: a separate Git repository with DVC.
- `dvc-demo-remote/`: a local folder acting as the DVC remote.
- `dvc-demo-clone/`: a teammate's clone.

It never touches the workshop repository's own Git state. To put it elsewhere, set `DEMO_DIR=/some/path`. Then go through the output section by section with the steps below. Afterwards, `cd labs/week_04/output/dvc-demo` and rerun any command yourself.

### Step 2 — Version the data (sections 0–2) (5 min)

```text
outs:
- md5: fbfbe529c813b0ebdf9c708747c948a4
  size: 1929572
  hash: md5
  path: ci_runs.csv
--- data/.gitignore (DVC keeps the real file out of Git):
/ci_runs.csv
--- cache entry (content-addressed by MD5):
.dvc/cache/files/md5/fb/fbe529c813b0ebdf9c708747c948a4
```

Check it yourself: `md5sum data/ci_runs.csv` prints the same hash. That's the "digest" of data v1. Section 2 adds the remote, and `cat .dvc/config` shows `remote = storage` with the folder's path.

**What just happened?** Git now tracks a 94-byte pointer, and the 1.9 MB CSV lives in the cache. Your dataset should produce the same MD5, because the generator is seeded. If it doesn't, check that `labs/data/ci_runs.csv` was created by the course's `load_ci_runs()`.

### Step 3 — First `dvc repro` (section 3) (5 min)

```text
Running stage 'prepare':
> python src/prepare.py
prepare: 16,000 train rows, 4,000 test rows
Running stage 'train':
> python src/train.py
train: fitted logreg {'alpha': 100.0} on 16,000 rows
Running stage 'evaluate':
> python src/evaluate.py
evaluate: roc_auc=0.714 pr_auc=0.4579 cost_per_run=0.6372
--- metrics at v1.0:
Path          base_rate    brier    cost_per_run    f1      pr_auc    precision    recall    roc_auc    threshold
metrics.json  0.2205       0.151    0.6372          0.4417  0.4579    0.3124       0.754     0.714      0.18
```

Open `dvc.lock` and find the `md5` recorded for each dependency, `params` with `test_frac: 0.2`, and the output `data/prepared` with `nfiles: 2`. The demo commits it and tags `v1.0`, then runs `dvc push`.

**What just happened?** `prepare` drops the leaky `build_duration_sec` column and splits by time (newest 20% for test). `train` fits the same pipeline you've used all week. `evaluate` applies the *fixed* threshold from `params.yaml` (0.18) and writes `metrics.json`. The `v1.0` Git tag now pins data + code + params + metrics together.

### Step 4 — Change one parameter; watch what reruns (sections 4–6) (10 min)

Section 4 changes `train.hyperparams.alpha` from 100 to 1000. Before rerunning, `dvc status` predicts the work:

```text
train:
	changed deps:
		params.yaml:
			modified:           train
```

Then `dvc repro` skips `prepare` and reruns `train` and `evaluate`:

```text
Stage 'prepare' didn't change, skipping
Running stage 'train':
...
Path         Param                    HEAD    workspace
params.yaml  train.hyperparams.alpha  100.0   1000.0
Path          Metric        HEAD    workspace    Change
metrics.json  brier         0.151   0.1526       0.0016
metrics.json  cost_per_run  0.6372  0.6352       -0.002
metrics.json  f1            0.4417  0.4353       -0.0064
metrics.json  pr_auc        0.4579  0.4551       -0.0028
metrics.json  precision     0.3124  0.2996       -0.0128
metrics.json  recall        0.754   0.7959       0.0419
metrics.json  roc_auc       0.714   0.7127       -0.0013
```

Section 5 changes `evaluate.cost_fn` from 5 to 10. Only `evaluate` reruns. The model is untouched, and `cost_per_run` jumps from 0.6352 to 0.8602 because each missed failure now counts double. Section 6 runs `dvc repro` with nothing changed: `Data and pipelines are up to date.`

**What just happened?** DVC compared hashes and parameter values in `dvc.lock` against the workspace and reran only stages downstream of the change. With a multi-hour feature-engineering stage, this is the difference between a two-minute and a three-hour iteration. Notice too that stronger regularisation traded precision for recall at a fixed threshold. The threshold was tuned for alpha=100, so changing the model without re-tuning it is a confound. You'll see the same issue in the next step.

### Step 5 — New data version (section 7) (10 min)

Section 7 appends 5,000 runs from the first quarter (Q1) of 2027, the drifted year, to the CSV. It runs `dvc add` again, which gives a new hash, and `dvc repro`, which reruns all three stages because `prepare`'s input changed. Then it compares with the `v1.0` tag:

```text
Path          Metric        v1.0    workspace    Change
metrics.json  base_rate     0.2205  0.333        0.1125
metrics.json  brier         0.151   0.2047       0.0537
metrics.json  cost_per_run  0.6372  0.9108       0.2736
metrics.json  f1            0.4417  0.536        0.0943
metrics.json  pr_auc        0.4579  0.5361       0.0782
metrics.json  precision     0.3124  0.389        0.0766
metrics.json  recall        0.754   0.8619       0.1079
metrics.json  roc_auc       0.714   0.6859       -0.0281
```

Before reading on, decide: did the model get better or worse?

**What just happened?** The time split now puts the newest 5,000 rows in the test set. That's exactly the drifted 2027 runs, so this is a model trained on 2026 being judged on 2027. Read the diff carefully:

- **ROC-AUC (receiver operating characteristic area under the curve) fell** (−0.028). It doesn't depend on the base rate, so it's the honest signal: ranking quality degraded under drift.
- **PR-AUC (precision–recall AUC), precision and F1 "improved"** only because the failure rate rose from 22% to 33%. A random model's PR-AUC equals the base rate, so these numbers aren't comparable across datasets with different base rates.
- **Cost per run rose**, but `cost_fn` also changed from 5 to 10 between `v1.0` and now. Two things changed at once.

`dvc metrics diff` gives you the numbers. Deciding whether the comparison is fair is still your job. Always check what *else* changed between two revisions: `dvc params diff v1.0` and `git diff v1.0 -- data/ci_runs.csv.dvc`.

### Step 6 — Time travel and a teammate's clone (sections 8–9) (10 min)

```text
=== 8. Time travel: reproduce v1.0 exactly ===
data file md5 now : fbfbe529c813b0ebdf9c708747c948a4
md5 in .dvc file  : fbfbe529c813b0ebdf9c708747c948a4
rows (incl. header): 20001
Data and pipelines are up to date.
{ "roc_auc": 0.714, "pr_auc": 0.4579, ... "cost_per_run": 0.6372, ... }
```

`git checkout v1.0` restored the pointers, `dvc.lock`, `params.yaml` and `metrics.json`. `dvc checkout` then restored the v1 CSV, the prepared parquet files and the v1 *model* from the cache, without retraining. `dvc status` confirms that the workspace matches `dvc.lock`. Section 9 clones the demo repo into `dvc-demo-clone/` and runs `dvc pull`, which fetches every tracked file from the remote. Again, nothing needs recomputing.

Try it by hand:

```bash
cd labs/week_04/output/dvc-demo
git log --oneline --decorate
git checkout v1.0 && dvc checkout && md5sum data/ci_runs.csv && cat metrics.json
git checkout main && dvc checkout
dvc dag
```

**What just happened?** You reproduced a past release byte for byte with two commands. Ask the same question of your container estate: given a release tag, can you rebuild the exact image? For data and models, this is how.

### Step 7 — Experiments (section 10) (5 min)

```text
| Experiment             | roc_auc   | pr_auc   | cost_per_run   | train.hyperparams.alpha   |
|------------------------|-----------|----------|----------------|---------------------------|
| workspace              | 0.6884    | 0.5418   | 0.9716         | 10                        |
| main                   | 0.6859    | 0.5361   | 0.9108         | 1000                      |
| └── cae63e4 [alpha-10] | 0.6884    | 0.5418   | 0.9716         | 10                        |
```

`dvc exp run -S train.hyperparams.alpha=10.0 -n alpha-10` ran the pipeline with a modified parameter and saved it as an experiment, with no commit on `main`. Weaker regularisation ranks slightly better on 2027, but costs more at the fixed 0.18 threshold. `dvc exp apply alpha-10` would bring it into your workspace, and `dvc exp branch alpha-10 try-alpha-10` would make it a branch for a pull request. Your experiment ID will differ from `cae63e4`.

### Step 8 — In your `ml-lab` repo (5 min)

1. Install DVC as a dev dependency (`uv add --dev dvc`, plus `"dvc[azure]"` if you'll use Blob), then run `dvc init`.
2. `dvc add` your dataset and commit the `.dvc` file and `.gitignore`.
3. Write a `dvc.yaml` with at least prepare → train → evaluate stages. Have `train` also log to MLflow when `MLFLOW_TRACKING_URI` is set (see [labs/week_04/ci/train.py](../../../labs/week_04/ci/train.py)).
4. Add a remote: a local folder now, a Blob container if you have one.
5. Copy and adapt `DATA_CARD.md`.
6. Run `dvc repro`, commit `dvc.lock` and `metrics.json`, and tag `v0.1`.

## Reflect (15 min)

### Check your understanding

1. You edit `src/evaluate.py` to add a new metric. Which stages will `dvc repro` rerun, and why?
2. A teammate clones your repo, runs `dvc repro` and gets `ERROR: failed to reproduce 'data/ci_runs.csv.dvc': missing data 'source': data/ci_runs.csv`. What did they forget? And once fixed, why should `dvc repro` then do nothing at all?
3. Why is `metrics.json` declared with `cache: false`, when `models/model.joblib` is a normal output?
4. Your pull request's (PR's) `dvc metrics diff main` shows PR-AUC +0.05, and the same PR also updated `data/ci_runs.csv.dvc`. What do you check before celebrating?
5. A designer team stores 300 MB of Photoshop document (PSD) files in a repo, and an ML team stores 40 GB of Parquet produced nightly by a pipeline. Recommend Git LFS or DVC for each, with one reason.
6. Map these to container concepts: `.dvc` file, DVC cache, DVC remote, `dvc.lock`.

<details>
<summary>Answers</summary>

1. Only `evaluate`. `src/evaluate.py` is a declared dependency of `evaluate` alone. `prepare` and `train` have unchanged deps and params.
2. They forgot `dvc pull`. Git gave them the pointers and `dvc.lock`, but the bytes are in the remote. After `dvc pull`, the data, prepared files and model all match the hashes in `dvc.lock`, so `dvc status` reports everything up to date and `dvc repro` has nothing to do. No hours of retraining.
3. Metrics are tiny and you want them in Git, so `git diff`, `dvc metrics diff` and pull request reviews can see them without the DVC cache. The model is large and binary, so it belongs in the cache and remote.
4. Whether the test data changed, especially the base rate. A higher failure rate raises PR-AUC without the model getting better. Compare on the *same* test set: check out the old model and score it on the new test data, or vice versa. Use a base-rate-independent metric like ROC-AUC, alongside a cost at a re-tuned threshold.
5. PSDs: Git LFS. They're hand-edited assets that change rarely, collaborators get them transparently, and there's no pipeline. Nightly Parquet: DVC. It's large, produced by a process, and changes often. You want your own object storage, pipeline caching and the ability to rebuild any version.
6. `.dvc` file ≈ a manifest pinning a layer digest. DVC cache ≈ the local image/layer store. DVC remote ≈ the image registry. `dvc.lock` ≈ a build lock that records the digest of every input and output of every build step (closest to provenance or SBOM, software bill of materials, records).

</details>

### Journal prompt

In `ml-lab/journal/day-018.md`: *"Draw (plain-text ASCII, American Standard Code for Information Interchange, or Mermaid) the lineage of my current model: which commit, which `.dvc` hash, which params, which MLflow run, which registry version. Where is the weakest link — the point where, a year from now, I couldn't prove what produced it?"*

### Study with NotebookLM

Add to your Week 4 notebook:

- this session file,
- the DVC [Get Started: Data Pipelines](https://dvc.org/doc/start/data-pipelines/data-pipelines) and [Azure Blob Storage remote](https://dvc.org/doc/user-guide/data-management/remote-storage/azure-blob-storage) pages (as web addresses, or URLs: Uniform Resource Locators),
- [run_demo.sh](../../../labs/week_04/dvc_project/run_demo.sh) and your `dvc_demo.log` (upload the files).

Prompts to run:

1. "Using the demo log, explain step by step why each stage did or didn't rerun after each change."
2. "Quiz me with five scenarios (code change, param change, data change, fresh clone, checkout of an old tag) and ask me which DVC commands to run and what will rerun."
3. "Compare DVC and Git LFS as if briefing a platform team deciding on a repository standard; include storage, cost, access control and developer experience."

## Stretch goals (optional)

- Add a `features` stage between `prepare` and `train` that writes engineered features to Parquet. Change only `train` params and confirm `features` is skipped.
- Use `dvc plots`: have `evaluate.py` write a precision–recall curve as CSV, declare it under `plots:` in `dvc.yaml`, and run `dvc plots diff v1.0`.
- Point the remote at a real Azure Blob container using `az login` (DefaultAzureCredential) and `uv add "dvc[azure]"`. Push, delete your local cache, and `dvc pull`.
- Fix the confound from Step 4: make `evaluate` choose the cost-optimal threshold on a validation split (as Days 16–17 did), and compare `dvc metrics diff` results again.

## Further reading

- DVC, [Get Started: Data and model versioning](https://dvc.org/doc/start/data-management/data-versioning) and [Data pipelines](https://dvc.org/doc/start/data-pipelines/data-pipelines).
- DVC, [Azure Blob Storage remote](https://dvc.org/doc/user-guide/data-management/remote-storage/azure-blob-storage), covering configuration and authentication options.
- GitHub Docs, [About Git Large File Storage](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage).
- T. Gebru et al., [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) (2018), the origin of dataset documentation practice.
- M. Pushkarna, A. Zaldivar, O. Kjartansson, [Data Cards: Purposeful and Transparent Dataset Documentation](https://arxiv.org/abs/2204.01075) (2022).

## New terms

data versioning, content-addressed storage, DVC (Data Version Control), `.dvc` file, DVC cache, DVC remote, `dvc checkout`, pipeline stage, dependency (deps), output (outs), params, metrics file, `dvc.lock`, `dvc repro`, run cache, DVC experiment, Git LFS (Large File Storage), data card, datasheet for datasets
