# Day 20 — Month 1 capstone: a reproducible build-failure predictor

> **Month 1 · Week 4 · Session 20 of 120** · ~2 hours
> **Prerequisites:** Days 16–19 (MLflow tracking and registry, Data Version Control (DVC), the continuous integration (CI) eval gate) and the Week 3 pipeline
> **You will leave with:** a public-quality `ml-lab` repository that anyone can clone and reproduce: data versioned with DVC, training tracked in MLflow, a registered `@champion`, a CI eval gate on every pull request, a model card backed by computed evidence, and a README that ties it together. You'll also have a scored self-assessment and a Month 1 retrospective.

## Learning objectives

- **Write** a model card (Mitchell et al., 2019) whose every number comes from code, including disaggregated (per-slice) and distribution-shift results.
- **Apply** a reproducibility checklist to a machine learning (ML) repository, and fix the gaps it finds.
- **Integrate** DVC, MLflow, the Model Registry and GitHub Actions into one coherent workflow, and explain the lineage from a commit to a served prediction.
- **Assess** your capstone against a rubric, and plan what to strengthen.
- **Reflect** on Month 1 and set goals for Month 2.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Retrieval quiz across Weeks 3–4 |
| 0:10–0:35 | Learn | Consolidation: the month in one diagram, model cards, the reproducibility checklist |
| 0:35–1:45 | Build | Capstone: assemble `ml-lab`, generate and finish the model card, prove reproducibility from a fresh clone |
| 1:45–2:00 | Reflect | Rubric self-assessment, Month 1 retrospective, Month 2 preview |

## Warm-up (10 min)

Answer from memory first; check yourself afterwards.

1. Why did Week 3 split by time rather than randomly, and what would a random split have hidden?
2. What does the alias `@champion` point to, and what has to happen for a running server to pick up a move?
3. You change `evaluate.cost_fn` in `params.yaml`. Which DVC stages rerun?
4. The eval gate tolerates a precision–recall area under the curve (PR-AUC) drop of up to 0.005. Where did that number come from, and what happens if it's too small?
5. A model's PR-AUC went from 0.46 to 0.54 on new data. Name two reasons that isn't necessarily good news.

<details>
<summary>Answers</summary>

1. Production predicts the *future* from the *past*. A random split lets the model train on runs from after some test runs, mixing future patterns into training, and gives an optimistic score that won't hold in deployment.
2. A specific, immutable registry version (v3 after Day 17). A server resolves the alias when it starts, so it must be restarted or redeployed to pick up a move.
3. Only `evaluate`. It's the only stage that declares the `evaluate` params.
4. From the size of the test-set noise: Day 17's paired bootstrap interval for a same-recipe retrain was about ±0.003. If the tolerance is smaller than the noise, the gate fails at random and people learn to ignore it.
5. (a) The base rate rose (22% → 33% in the drifted year): PR-AUC scales with prevalence, so you must compare against the base rate. (b) It may be a different test set altogether, so it isn't the same comparison. Check ROC-AUC (receiver operating characteristic AUC) and calibration (Brier) on the same data before celebrating. (Also: did anything else change, such as params, code or the threshold?)

</details>

## Learn (25 min)

### The month in one diagram

You've built every piece. Here's how they connect, and the question each answers:

```mermaid
flowchart LR
    subgraph Git["Git commit (code + params + pointers)"]
        code["src/*.py<br/>features, pipeline"]
        params["params.yaml"]
        ptr["data/ci_runs.csv.dvc<br/>dvc.lock"]
    end
    remote[("DVC remote<br/>(object storage)")] -->|dvc pull| data["ci_runs.csv"]
    ptr -.pins.-> data
    data --> repro["dvc repro<br/>prepare → train → evaluate"]
    code --> repro
    params --> repro
    repro -->|log params, metrics,<br/>model, git commit| run["MLflow run +<br/>logged model"]
    run -->|register| ver["Registry version N"]
    ver -->|gate passed:<br/>alias move| champ["@champion"]
    champ --> serve["mlflow models serve /<br/>batch scoring"]
    PR["Pull request"] -->|CI: validate → train → evaluate → gate| repro
```

Each link answers a question you'd otherwise answer with "I think…":

- *Which data?* The `.dvc` hash in the commit.
- *Which code and params?* The commit, which MLflow records as `mlflow.source.git.commit`.
- *How good, compared with what?* The MLflow metrics and the gate table on the pull request (PR).
- *What's in production?* `@champion`.
- *What was it before?* `@previous`.
- *What is it for, and where does it fail?* The model card, which is today's new piece.

### Model cards

A **model card** is a short document that ships with a model and describes what it does, how it was evaluated, where it works and where it doesn't. The idea comes from Mitchell et al., ["Model Cards for Model Reporting"](https://arxiv.org/abs/1810.03993) (2019). It's the model's equivalent of a service's README plus its runbook and service-level objective (SLO) document. Mitchell et al. proposed nine sections:

| Section | Answers | Build-failure example |
| --- | --- | --- |
| 1. Model details | Who owns it, what type, which version, licence | Logistic regression pipeline, registry v3, threshold 0.17 |
| 2. Intended use | Primary use and users, and **out-of-scope uses** | Prioritise CI checks. *Not* for judging engineers, *not* for blocking merges alone |
| 3. Factors | Groups or conditions where performance may differ | Runner operating system (OS), branch type, time, author experience |
| 4. Metrics | Which metrics and why, decision threshold, uncertainty | PR-AUC (imbalanced), Brier (calibration), cost at 5:1 |
| 5. Evaluation data | What it was tested on | Last 20% of 2026 by time; the 2027 drift year |
| 6. Training data | What it learned from (or why you can't say) | 16,000 runs of 2026, DVC hash, data card |
| 7. Quantitative analyses | Results overall **and per factor** | The slice table and drift table |
| 8. Ethical considerations | Who could be harmed; proxies for people | Author tenure and recent failures describe a person |
| 9. Caveats and recommendations | Known weaknesses, what to monitor, when to retrain | Recalibrate before 2027-like data; monitor Brier and mix |

The course template adds **10. Operations and reproducibility**: how to load, serve and roll back the model, plus the data, code and dependency versions. That's the part your infrastructure colleagues will read first.

The heart of a model card is **disaggregated evaluation**: reporting metrics per slice, not just overall. An average hides the groups where a model fails. Here's the evidence from the lab, for champion v3 at threshold 0.17 on the 2026 test split:

| Slice | n | Base rate | ROC-AUC | PR-AUC | Brier | Recall | Cost/run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 4,000 | 0.220 | 0.714 | 0.458 | 0.151 | 0.782 | 0.634 |
| runner_os=macos | 424 | 0.208 | **0.670** | 0.343 | 0.158 | 0.807 | **0.700** |
| runner_os=windows | 622 | 0.339 | 0.747 | 0.621 | 0.186 | 0.929 | 0.596 |
| branch_type=main | 797 | 0.168 | 0.716 | 0.402 | 0.124 | **0.657** | 0.583 |
| branch_type=dependabot | 613 | 0.323 | 0.668 | 0.504 | **0.201** | 0.944 | 0.690 |
| 2027 (drifted), all runs | 20,000 | 0.331 | 0.701 | 0.546 | **0.198** | 0.882 | 0.651 |

The overall row says "decent". The slices say more:

- **macOS** ranks worst and costs most. It's also the smallest OS group in training (10%).
- On **main** one failure in three is missed (recall 0.66). That's the branch where a miss hurts everyone.
- In **2027** the ranking roughly holds (ROC-AUC 0.701), but calibration collapses (Brier 0.151 → 0.198). The probabilities are too low for a world where a third of runs fail.

None of this is visible in a single headline metric. Small slices are also noisy: a release-branch slice of 214 runs has a wide confidence interval, so don't over-read its ROC-AUC.

> **In production:** generate section 7 with code on every release (the lab does this) and write sections 2, 8 and 9 as a team, including a product owner. Version the card with the model: store it as an artifact on the registered version, or in the repo next to `dvc.lock`. Day 45 adds signing and attestations, and Day 71 covers model cards on Hugging Face Hub.

### The reproducibility checklist

"Reproducible" has levels. Aim for the second, and record enough for the third:

1. **Re-run:** the same person on the same machine gets the same model (pinned seeds and environment).
2. **Re-train:** anyone, from a clean clone, can rebuild the model and get the same metrics within tolerance. That's your capstone target.
3. **Re-derive:** a year later, an auditor can say exactly which data, code, params and environment produced the version in production, and why it was promoted.

Use this checklist for the capstone and for any ML repository you review at work:

| # | Item | How this course does it |
| --- | --- | --- |
| 1 | Environment pinned and installable in one command | `uv sync --locked` from `uv.lock`; Python version in `pyproject.toml` |
| 2 | Data version pinned by the commit | `data/*.dvc` + `dvc.lock`; DVC remote configured |
| 3 | Data documented | `DATA_CARD.md` next to the pointer |
| 4 | Pipeline declared, not remembered | `dvc.yaml` stages with deps, params, outs, metrics |
| 5 | All configuration in versioned files | `params.yaml` / `train_config.json`; no hard-coded hyperparameters |
| 6 | Randomness controlled | Seeds in params; time-based splits (deterministic by construction) |
| 7 | No leakage | Leaky columns dropped in `prepare`; threshold chosen on validation; test touched once |
| 8 | Every training run tracked | MLflow params, metrics, artifacts, dataset, git commit, logged model |
| 9 | Model packaged with signature, input example and pinned requirements | `mlflow.sklearn.log_model(..., signature=, input_example=, pip_requirements=)` |
| 10 | Production model identified by alias; rollback is one command | `@champion`, `@previous` |
| 11 | Promotion is code with a statistical comparison | `promote.py` / `gate.py` with tolerances and bootstrap interval |
| 12 | CI tests code and data, and gates on quality | Unit, data-validation and eval-gate jobs; required status check |
| 13 | Results visible to reviewers | Job summary, sticky PR comment, artifacts |
| 14 | Model card with per-slice and shift results | `MODEL_CARD.md` generated + human-written sections |
| 15 | A stranger can reproduce from the README | Tested from a fresh clone (Build Step 5) |

**Reproducible doesn't mean bit-identical everywhere.** Different central processing units (CPUs), BLAS (Basic Linear Algebra Subprograms) libraries or graphics processing unit (GPU) kernels can change the last digits. The contract is "same metrics within the documented tolerance", which is exactly what your eval gate enforces.

## Build (70 min)

The reference material is everything in [labs/week_04/](../../../labs/week_04/). For today specifically:

- [model_card_template.md](../../../labs/week_04/model_card_template.md) is the template.
- [day_020_model_card.py](../../../labs/week_04/day_020_model_card.py) computes the evidence and fills the template.
- [model_card_build_failure.md](../../../labs/week_04/model_card_build_failure.md) is a finished example, written by a human from the generated numbers.

### Step 1 — Generate the evidence (10 min)

```bash
uv run python labs/week_04/day_020_model_card.py
```

It takes about 5 seconds, and needs Days 16–17 to have run. It loads `models:/build-failure-predictor@champion`, recomputes overall metrics on the test split, the same metrics per `runner_os` and `branch_type` slice at the **same** threshold, and metrics on the drifted 2027 data. It also hashes the dataset. The tables printed match the ones above, and the last line is:

```text
wrote labs/week_04/output/model_card_generated.md; remaining TODOs: 11
```

Open `output/model_card_generated.md`. Model details, metrics, data descriptions, all three tables and most of the operations table are filled in from the registry and the code. The 11 TODOs are the parts code *can't* write: owner, licence, intended and out-of-scope uses, factors, why these metrics, ethical considerations, caveats, and the code commit to record (the count of 11 includes the instruction comment at the top).

**What just happened?** You split the card into *evidence* (generated, so it can't drift from the model) and *judgement* (written by people). Rerunning the script after every promotion keeps the evidence current.

### Step 2 — Write the human sections (15 min)

Fill the 11 TODOs yourself **before** reading the worked example. Prompts:

- **Out-of-scope uses:** two features describe the author. What misuse does that invite?
- **Factors:** which slice in the table worries you most, and why?
- **Caveats:** what does the drift table tell you to monitor? What would trigger a retrain?

Then compare with [model_card_build_failure.md](../../../labs/week_04/model_card_build_failure.md). Did you spot that **Windows "looks best" mostly because failures are common there**? Recall is 0.93, but precision is only 0.40. Did you rule out using the score on people?

### Step 3 — Assemble the capstone in `ml-lab` (30 min)

Bring the week's pieces into your portfolio repository. Your layout can differ, but it should have the same parts:

```text
ml-lab/
├── .github/workflows/ml-ci.yml          # Day 19: lint, tests, validate, train, evaluate, gate, comment
├── .dvc/config                          # Day 18: remote (local folder or Blob)
├── data/ci_runs.csv.dvc                 # Day 18: pinned data version
├── data/DATA_CARD.md
├── dvc.yaml  dvc.lock  params.yaml      # Day 18: prepare → train → evaluate
├── metrics/baseline_metrics.json        # Day 19: committed gate baseline
├── src/build_failure/
│   ├── features.py  pipeline.py         # Week 3 + Day 16: build_pipeline, time_split, evaluate
│   ├── validate_data.py                 # Day 19
│   ├── train.py  evaluate.py            # Day 18–19 (train logs to MLflow when MLFLOW_TRACKING_URI is set)
│   ├── check_gate.py  promote.py        # Day 17 + 19
│   └── model_card.py                    # Day 20
├── tests/                               # unit + data-validation + gate tests
├── MODEL_CARD.md                        # Day 20
├── README.md
├── journal/day-001.md … day-020.md
└── pyproject.toml  uv.lock
```

Work through it in this order. Each step leaves the repo working:

1. **Package your code** so the model's custom feature function is importable (`from build_failure.features import add_features`). This removes Day 17's "custom code" caveat.
2. **Version the data and pipeline** with DVC (Day 18 Step 8). Run `dvc repro`, then commit `dvc.lock` and `metrics.json`.
3. **Track training in MLflow:** `train.py` logs params, metrics, the dataset and the model (with signature, input example, pinned `pip_requirements` and `skops_trusted_types`) when `MLFLOW_TRACKING_URI` is set. Point it at a local SQLite store under a git-ignored folder.
4. **Register and promote:** register the result, set `@champion`, and commit `promote.py`. Then make a second training run with a different seed or more data, and run `promote.py` against it.
5. **CI:** install `ml-ci.yml`, commit the baseline, open a PR, and confirm the gate passes and the comment appears. Make `train-evaluate-gate` a required check.
6. **Model card:** adapt `day_020_model_card.py`, generate the card, write the human sections and commit `MODEL_CARD.md`.
7. **README:** cover what the model does (one paragraph), a results table with a link to the model card, "Reproduce it" commands, "Serve it" commands, the repository layout and the known limitations.

A "Reproduce it" section that works looks like this:

```bash
git clone https://github.com/<you>/ml-lab && cd ml-lab
uv sync --locked
uv run dvc pull                 # or: python -m build_failure.make_data (if your data is generated)
uv run dvc repro                # should report: Data and pipelines are up to date.
uv run dvc metrics show         # matches the README table
MLFLOW_TRACKING_URI=sqlite:///output/mlflow.db uv run python -m build_failure.train   # logs a run
```

### Step 4 — Tag a release (5 min)

When CI is green on `main`, tag it with `git tag -a v1.0 -m "Month 1 capstone"` and push the tag. If your remote is a real bucket, also run `dvc push`. In the MLflow registry, add a version tag `git_tag=v1.0` to the champion, so the two systems point at each other.

### Step 5 — Prove it: reproduce from a fresh clone (10 min)

The only real test of reproducibility is doing it somewhere else. Clone your repository into a new folder (or a GitHub Codespace) and follow your README *literally*. Don't fix anything from memory: every step you have to improvise is a README bug. Note the following, and fix what you can now:

- Did `dvc repro` report "up to date" after `dvc pull`? If not, which stage reran, and why?
- Do the metrics match the README table (within tolerance)?
- Does the CI badge on the README show green?

## Reflect (15 min)

### Capstone rubric (self-assessment)

Score each row 0–2. **0** = missing. **1** = works, but on your machine only or with manual steps. **2** = works from a fresh clone and is enforced by CI or code. Fifteen points or more is a strong Month 1. Anything at 0 becomes a Week 5 warm-up task.

| # | Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- | --- |
| 1 | Environment | No lock file | `uv.lock` present | `uv sync --locked` in CI and README |
| 2 | Data versioning | Data committed to Git or absent | `.dvc` pointer | Pointer + remote + `dvc pull` works from a clone |
| 3 | Pipeline | Notebook steps | Scripts run manually in order | `dvc.yaml`; `dvc repro` is up to date after a pull |
| 4 | Experiment tracking | None | Runs logged to MLflow | Params, metrics, dataset, git commit, model with signature all logged |
| 5 | Registry and promotion | Model file on disk | Registered with a champion alias | Promotion by script with gate + bootstrap; `@previous` for rollback |
| 6 | Evaluation quality | Accuracy only | PR-AUC/ROC-AUC on a time-based test split | + calibration, cost-based threshold chosen on validation, slices |
| 7 | CI | None | Lint + tests | + data validation + eval gate as a required check + PR comment |
| 8 | Model card | None | Template partly filled | Generated evidence + human sections, incl. out-of-scope uses and drift |
| 9 | README | Missing or stale | Describes the project | "Reproduce it" works verbatim from a fresh clone |
| 10 | Journal | Sporadic | Most days | All 20 entries, plus this retrospective |

### Month 1 self-assessment

Tick what you can do **without notes**.

**Concepts**

- [ ] Explain why tracking, data versioning and a registry are needed for ML but are optional for most services.
- [ ] Map MLflow and DVC concepts onto container concepts, and say where each analogy breaks.
- [ ] Explain flavors, pyfunc, signatures and why skops replaced pickle as the default.
- [ ] Explain non-inferiority, tolerances and a paired bootstrap confidence interval.
- [ ] Explain why PR-AUC can't be compared across datasets with different base rates.
- [ ] List the nine model card sections and say why disaggregated evaluation matters.

**Skills**

- [ ] Run a tracking server with a database backend store and an artifact store, and query runs programmatically.
- [ ] Register, alias, load by alias, serve and `curl` a model.
- [ ] Write a `dvc.yaml`, predict what `dvc repro` reruns, and reproduce an old tag.
- [ ] Write a data validator and an eval gate, and wire them into GitHub Actions with a PR comment.

### Check your understanding

1. A colleague says, "our model card is the README's results section". What's missing?
2. Your fresh-clone test showed `dvc repro` rerunning `train`, even though nothing changed. Give two likely causes.
3. Why should section 7 of the model card be generated by code, but section 2 shouldn't?
4. Which checklist items would have caught the alpha=100000 typo from Day 19, and at which point in the workflow?

<details>
<summary>Answers</summary>

1. Intended and out-of-scope uses, factors and slice results, the evaluation and training data description, ethical considerations, and caveats with monitoring and retraining guidance. A results section usually shows only overall numbers, which is exactly what hides failing slices.
2. (a) An unpinned dependency or different library version changed a file that's a declared dep (for example a regenerated `src/pipeline.py`, or line endings changed by Git settings on another OS). Code deps are hashed by content. (b) A dep wasn't pushed or pulled (`dvc pull` missed an output, perhaps because the remote is incomplete), so DVC had nothing to check out and recomputed. Others: a param changed in a local, uncommitted `params.yaml`; a stage writes non-deterministic outputs that another stage depends on.
3. Section 7 is evidence: it must match the deployed model exactly and be regenerated on every promotion, which code does reliably and people don't. Section 2 is a judgement about purpose and misuse. It needs people who understand the product and its users, and it should change rarely and deliberately.
4. Item 12 (eval gate in CI) catches it on the pull request: the job fails and the comment shows all four metrics regressing. Item 11 (promotion as code) would catch it again before the alias moved, even if someone bypassed CI. Item 5 (configuration in versioned files) makes the cause easy to find: a one-line diff in `train_config.json`.

</details>

### Month 1 retrospective (journal)

In `ml-lab/journal/day-020.md`, write 15 minutes, no editing:

- **Start, stop, continue:** one study habit each.
- **Most surprising idea** of the month, and the one you'd explain to your team first.
- **Your weakest rubric row**, and the specific practice you'll do in Week 5 to fix it.
- **The infrastructure analogy that helped most**, and the one that misled you.
- **Confidence (1–5)** in: statistics for evaluation, scikit-learn pipelines, MLflow, DVC, CI for ML. Re-rate these at the end of Month 2.

### Study with NotebookLM

Create a **Month 1 review** notebook (or add to your Week 4 one):

- your journal entries for Days 16–20 and your `MODEL_CARD.md`,
- [labs/week_04/model_card_build_failure.md](../../../labs/week_04/model_card_build_failure.md) (upload the files),
- [Mitchell et al. 2019](https://arxiv.org/abs/1810.03993) (as a URL, Uniform Resource Locator).

Prompts to run:

1. "Compare my model card with the worked example and the paper's nine sections. What is missing or vague in mine? Quote the passages."
2. "Quiz me with ten mixed questions across Month 1 (statistics, metrics, scikit-learn pipelines, MLflow, DVC, CI). Start easy, get harder, and tell me which day to revisit for each miss."
3. "From my journal entries, summarise my recurring confusions and suggest three flashcards for each."

### What's next: Month 2 preview

Month 2 opens the black box: **deep learning with PyTorch and training at scale.**

- **Week 5 — Neural networks from first principles (Days 21–25).** You'll go from logistic regression to a neural network, build a tiny automatic differentiation engine to see backpropagation work, then learn PyTorch tensors, `nn.Module` and the training loop. On Day 24 a multilayer perceptron (MLP) takes on XGBoost on the same CI runs.
- **Week 6 — Training in practice (Days 26–30).** Optimisers and learning-rate schedules, regularisation and checkpointing, the hardware (CPU vs GPU, video memory (VRAM) maths, mixed precision), and Optuna hyperparameter search with MLflow nested runs.
- **Week 7 — Architectures and representation learning (Days 31–35).** Convolutional and recurrent networks, embeddings and vector search, transfer learning from Hugging Face.
- **Week 8 — Databricks (Days 36–40).** Delta Lake and Unity Catalog, *managed* MLflow with the Unity Catalog registry and Declarative Automation Bundles (formerly Databricks Asset Bundles) deployed from GitHub Actions, and distributed training. Your Month 2 capstone trains a deep model on Databricks, tracked, registered and deployed from Actions.

Everything you built this week carries forward. Every Month 2 experiment is tracked in MLflow, versioned with DVC and gated in CI. To prepare, keep your `ml-lab` CI green and skim the [PyTorch "Learn the Basics" tutorial](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) introduction.

## Stretch goals (optional)

- Attach the model card to the registry: `mlflow.log_artifact("MODEL_CARD.md")` on the champion's source run, and set the registered model's description to its first section with `MlflowClient().update_registered_model(name, description=...)`.
- Add a CI job that regenerates section 7 on every PR and fails if `MODEL_CARD.md` is stale (diff the generated tables against the committed ones).
- Add bootstrap confidence intervals to the slice table, and mark slices whose intervals are too wide to act on.
- Ask a colleague, ideally someone outside ML, to run your "Reproduce it" section. Fix every question they ask.

## Further reading

- M. Mitchell et al., [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) (Conference on Fairness, Accountability, and Transparency, FAT* 2019), the original paper. Read Section 4 and the example cards.
- Hugging Face, [Model Cards](https://huggingface.co/docs/hub/model-cards), the format you'll meet again on Day 71.
- J. Pineau et al., [Improving Reproducibility in Machine Learning Research](https://arxiv.org/abs/2003.12206) (2020), the NeurIPS reproducibility program and checklist.
- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml), especially the sections on the first pipeline and monitoring.

## New terms

model card, disaggregated evaluation, out-of-scope use, factors (model card), reproducibility (re-run / re-train / re-derive), reproducibility checklist, lineage, capstone rubric
