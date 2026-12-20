# Day 40 — Month 2 capstone: train a deep model on Databricks, tracked, registered and deployed from GitHub Actions

> **Month 2 · Week 8 · Session 40 of 120** · ~2 hours · *Friday: consolidation and capstone day*
> **Prerequisites:** Days 21–39, especially Day 30 (a config-driven trainer), Day 35 (evaluation), Day 37 (Unity Catalog names) and Day 38 (the gate, the bundle, the workflows)
> **You will leave with:** a deep model in your `ml-lab` repository that is trained by one command, tracked and registered in MLflow, gated against a baseline, packaged so it loads without your code, and wired to deploy to Databricks from GitHub Actions with no stored secret; an acceptance check that proves the local half; a model card that says honestly what the model is worth; and a scored Month 2 self-assessment and retrospective

## Learning objectives

- **Assemble** the Month 2 pieces (a PyTorch model, tracked training, an evaluation gate, a registry, a bundle and a workflow) into one repository that someone else can reproduce.
- **Verify** the part you can run locally with an executable acceptance check, and **label** the part that needs a Databricks workspace.
- **Write** a model card whose numbers come from code and whose conclusion is honest about when a deep model is not better than a linear one.
- **Assess** your capstone with a rubric, and Month 2 with a self-assessment.
- **Reflect** on the month and set goals for Month 3.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Retrieval quiz across Weeks 5–8 |
| 0:10–0:30 | Learn | The month in one diagram; what "done" means for a deployed deep model |
| 0:30–1:10 | Build | Run the local path end to end; read what the acceptance check proves |
| 1:10–1:50 | Week project | The capstone: your model, the pipeline and the model card |
| 1:50–2:00 | Reflect | Week 8 review, rubric, self-assessment, retrospective, Month 3 preview |

## Warm-up (10 min)

Answer from memory first; check yourself afterwards.

1. On Day 24 an MLP and XGBoost were compared on the CI-runs data. What happened, and what does it say about when deep learning helps?
2. You can overfit one batch but the full-data loss does not fall. List two suspects.
3. In Unity Catalog, what is the full name of the model you registered, and why do you load it by alias rather than by version number?
4. Why does the deploy workflow use `id-token: write` instead of a `DATABRICKS_TOKEN` secret?
5. Training a 7B-parameter model with mixed-precision Adam needs about 112 GB of model state. Name two ways to fit it on 80 GB GPUs.

<details>
<summary>Answers</summary>

1. The MLP roughly tied logistic regression and XGBoost (test ROC-AUC around 0.71–0.725). Each run's failure probability depends on its own columns plus a static per-repository property, with mostly additive effects, so there was little structure for depth to find. Deep learning pays off with raw perceptual or sequential data, very large data, or learned representations; on small tabular data a well-tuned linear or boosted model is the baseline to beat.
2. Any two of: a data or label problem that appears only at scale (leakage fixes, shuffling, bad batches), a learning rate that is too high for the full run, a bug in the evaluation path (for example `model.eval()` or normalisation applied differently), a regularisation setting that is too strong, or a scheduler that decays too early.
3. `<catalog>.<schema>.<model>`, for example `workspace.ci_ml.ci_failure_net`. An alias is a movable pointer, so serving and rollback change a pointer rather than every consumer's configuration (Day 17).
4. A stored token is a long-lived credential that can leak from logs, forks and backups. OIDC (OpenID Connect) workload identity federation lets the runner exchange a short-lived GitHub-signed token for a short-lived Databricks token, and the federation policy decides which repository and environment may do so.
5. Shard the model state across GPUs (ZeRO-3 / FSDP2 gives about 14 GB per GPU across 8 GPUs), and/or split the model itself (tensor or pipeline parallelism); offloading optimizer state to CPU memory is a third option, at a speed cost.

</details>

## Learn (20 min)

### The month in one diagram

```text
 Week 5                Week 6                  Week 7                   Week 8
 ───────────           ──────────────          ───────────────          ─────────────────────────────
 tensors,              optimisers, LR          CNNs, sequences,         lakehouse data (Delta, UC)
 autograd,       ──▶   schedules, regular-  ──▶ embeddings,         ──▶  managed MLflow + UC registry
 nn.Module,            isation, hardware,      transfer learning,       bundle (databricks.yml)
 training loop         Optuna, Lightning       slices + robustness      GitHub Actions + OIDC
                                                                        distributed training concepts
        │                      │                       │                          │
        └──────── one model, trained ──── tracked ──── evaluated ──── registered ──── deployed ────┘
```

Month 1 gave you the *pipe*: environment, data versions, tracking, registry and CI. Month 2 put a **deep model** in the pipe, taught you to debug and evaluate it, and moved the pipe onto a managed platform. The capstone checks that the whole thing hangs together.

### What "done" means

Treat the capstone as a release, not a notebook. Four questions decide whether it is finished:

| Question | Evidence you can show |
| --- | --- |
| Can someone else reproduce it? | One command trains it; `uv.lock` pins the environment; seeds and configuration are recorded in the MLflow run |
| Is it better than the simple alternative, and do you know by how much? | A baseline (logistic regression) scored on the same time-based split, with a bootstrap interval on the difference |
| Can a bad model be stopped? | A gate that blocks a model below a floor or noticeably worse than the champion, and a test that shows it blocking |
| Does the deployed artefact stand alone? | The champion loads in a process that cannot import your repository, and scores raw input rows |

Notice that none of these says "the deep model wins". On this dataset it does not, and that is a fine result: you have a *process* that can tell you so, and a registered model whose card says it is roughly equal to a linear baseline that is far cheaper to train, explain and serve. If you run the gate with a baseline that the network cannot beat, the right engineering outcome is sometimes "do not ship the network".

### The local path and the Databricks path

The reference implementation is deliberately written once and run in two places.

| Step | Local (verified) | Databricks (not executed here) |
| --- | --- | --- |
| Data | `labs/data/ci_runs.csv` read with pandas | Bronze/silver Delta tables in `workspace.ci_ml`, built by a job task |
| Train | `python -m labs.week_08.train_register` | The same module, started by `job_entry.py` as a serverless job task |
| Track and register | SQLite-backed MLflow; local registry | Managed MLflow; `databricks-uc` registry |
| Gate and aliases | Same code | Same code |
| Package | `pyfunc` with the repository code embedded | Same artefact |
| Deploy | Isolated-process serve check | `databricks bundle deploy` + `bundle run` from GitHub Actions |

> **In production:** make the local path the one people trust. If the only way to know the pipeline works is to push to a shared workspace, every mistake costs a deploy and a queue. The local path is your inner loop; the workspace is where the same code earns governance, scale and scheduling.

## Build (40 min)

Work from the repository root. These steps use the reference labs from the course repository; in your `ml-lab` copy the files from `labs/week_08/` (and the `labs.week_08` package they import).

### Step 1 — Run the acceptance check (10 min)

[`labs/week_08/capstone_check.py`](../../../labs/week_08/capstone_check.py) trains and registers two model versions into a throwaway SQLite registry, then checks the claims above:

```bash
uv run python labs/week_08/capstone_check.py
```

Real output from the reference run (about 40 s on CPU; the training and MLflow log lines are omitted):

```text
PASS  first version passes the gate and becomes champion
PASS  impossible floor blocks v2; champion unchanged
PASS  champion loads with the repo un-importable and scores raw rows
PASS  bundle resource keys are unique across types
PASS  job parameters parse with train_register
PASS  workflows pin actions (no @main)
PASS  workflows use OIDC, no stored token
val AUC 0.6978   test AUC 0.7205 (logistic regression 0.7241)
```

Read the last line twice. The network's test AUC is 0.7205 and the logistic regression's is 0.7241: a tie within noise (Day 24, and the bootstrap interval from Day 38 is about [0.700, 0.739]). The pipeline works; the model is not special. That is the honest headline for the model card.

What each check proves, and what it does *not*:

| Check | Proves | Does not prove |
| --- | --- | --- |
| Gate passes v1 and sets `champion` | Promotion is code, not a manual click | That the gate's thresholds are right (they came from a noise estimate, Day 17) |
| Impossible floor blocks v2, `champion` stays on v1 | A bad candidate cannot take over | That slow ratchet drift (many small regressions) is prevented; see Day 38 |
| Isolated load scores raw rows | The artefact carries its code and preprocessing | That the serving container has the right dependencies; Month 3 covers that |
| Unique bundle keys, parsing parameters, pinned actions, OIDC | The files are internally consistent | That Databricks accepts them: `bundle validate` needs a workspace |

> **Not executed in the reference run:** `databricks bundle validate`, `deploy` and `run`, and the Databricks steps of both workflows. They need a workspace, a service principal and an OIDC federation policy. Expected behaviour per the [bundle documentation](https://docs.databricks.com/aws/en/dev-tools/bundles/) and Day 38.

### Step 2 — Run the full test suite and lint (10 min)

```bash
uv run pytest labs/week_08 -q -W ignore
uv run ruff check labs/week_08
actionlint labs/week_08/workflows/*.yml
```

Expect all tests to pass, lint to be clean, and `actionlint` to print nothing. The 22 tests from Days 36–39 took about 30 seconds in the reference run, because several train a model or launch two processes.

### Step 3 — Read the pipeline as an operator (10 min)

Open these four files side by side and answer: *if this deploy fails at 2 a.m., where do I look first?*

1. [`workflows/databricks-deploy.yml`](../../../labs/week_08/workflows/databricks-deploy.yml): which identity, which environment, which command failed.
2. [`bundle/databricks.yml`](../../../labs/week_08/bundle/databricks.yml) and [`bundle/resources/ci_failure_net.yml`](../../../labs/week_08/bundle/resources/ci_failure_net.yml): what was deployed, with which variables.
3. [`job_entry.py`](../../../labs/week_08/job_entry.py): how the job finds the repository code and hands off to the trainer.
4. [`train_register.py`](../../../labs/week_08/train_register.py): the gate decision and the `gate.json` it logs with the run.

Write three sentences in your journal on how each failure would present (a trust or permission error, a schema or variable error, a gate block). A gate block is a *success* of the system: the job should end with a clear message and the previous `champion` still in place.

### Step 4 — Deploy to Databricks, if you have a workspace (10 min)

If you completed Day 36 (a Databricks Free Edition workspace) and Day 38's setup (a service principal and federation policy), run:

```bash
cd labs/week_08/bundle
databricks bundle validate -t dev
databricks bundle deploy   -t dev
databricks bundle run      -t dev train_ci_failure_net
```

> **Not executed in the reference run:** requires a Databricks workspace. **Expected:** the job has two tasks; the first writes the bronze and silver tables in your catalog; the second logs an MLflow run and registers a version of `<catalog>.<schema>.ci_failure_net`, moving the `candidate` alias and, if the gate passes, `champion`. Free Edition is serverless-only and has a daily fair-use quota; if the quota is exhausted, compute stops until the next day, which is a good reason to prove the local path first.

## Week project (40 min): your Month 2 capstone

**Scenario.** Your team wants a deep model for CI failure prediction, trained and released the way the platform team releases services. You deliver the repository, the evidence and the card.

**Specification.** In your `ml-lab` repository, deliver a `month2/` capstone that:

1. **Trains a deep model** (the reference CI-failure network, or your own: the Day 31 CNN, the Day 32 sequence model or the Day 34 fine-tune are all acceptable) with one command, configuration and seed recorded, on a time-based split.
2. **Tracks and registers** every run in MLflow, with parameters, per-epoch curves, final metrics with a bootstrap interval, a baseline score, and the model with a signature.
3. **Gates** promotion on a floor and on non-regression against the current champion, using aliases, and logs the decision with the run.
4. **Packages** the model so it loads in a process that cannot import your repository, and tests that.
5. **Deploys as code**: a bundle with a job, a registered model and an experiment, and two workflows (validate on pull request, deploy on `main` behind a protected environment) that use pinned actions and OIDC.
6. **Documents** everything in a README ("Reproduce it", local path first) and a `MODEL_CARD.md`.

**Model card outline** (every number generated by code):

| Section | Content |
| --- | --- |
| Model details | Architecture, parameters count, framework versions, seed, training date, run ID, registry name and version |
| Intended use | What it predicts, for whom, and what decision it informs |
| Out-of-scope use | Anything you would not trust it for (other repositories, other CI systems, after a long drift) |
| Data | Source, time split, base rate per split, known limits (synthetic, additive effects, static repository property) |
| Metrics | Test ROC-AUC and PR-AUC with intervals; the logistic-regression baseline; the *difference* with an interval |
| Slices | At least three pre-declared slices with `n` and intervals (Day 35) |
| Caveats | What you tried that did not help; where the model is not better than the baseline |
| Deployment | The gate thresholds, the aliases, the rollback path (`@previous`) |
| Not verified | Which Databricks steps you did or did not execute |

**Acceptance criteria**

- From a fresh clone, the README's local path runs with no manual steps and ends with the isolated-serve check printing predictions.
- The acceptance check (or your equivalent) exits non-zero if any claim above fails: test it by breaking something on purpose (for example raise `min_auc` above reach, or remove a pin from a workflow) and show it failing.
- The model card states plainly whether the deep model beats the baseline, and the claim agrees with the interval.
- Every GitHub Action is pinned, the workflows contain no stored Databricks secret, and `actionlint` is clean.
- Steps you did not execute are labelled, with a link to the documentation that defines the expected result.

**Rubric** (self-assessed, 2 points each, 10 total)

| Points | Criterion |
| --- | --- |
| 2 | A deep model trained by one command, config and seed recorded, time-based split, baseline compared with an interval |
| 2 | Tracked and registered with a signature; gate with floor and non-regression; decision logged; blocking is tested |
| 2 | Packaged so it loads in an isolated process, and an executable acceptance check covers the local path |
| 2 | Bundle plus validate and deploy workflows: pinned, OIDC, protected environment, `actionlint` clean; unexecuted steps labelled |
| 2 | Honest model card: generated numbers, slices, baseline comparison, caveats, and a "not verified" section |

Nine or more is a strong capstone. Anything at 0 becomes your first Month 3 warm-up task.

**Stretch.** Add a second workflow job that runs the acceptance check on every pull request and posts the PASS/FAIL table as a comment (Day 19). Then train the same model on Databricks serverless GPU (Beta) with `@distributed`, and write down the cost and the speedup next to the CPU run.

## Reflect (20 min)

### Week 8 review

| Day | One-line takeaway | Evidence from the labs |
| --- | --- | --- |
| 36 | Databricks is a managed workspace; code in Git folders is the source of truth, notebooks are source files | The source-format notebook ran locally and detected `on_databricks() == False` |
| 37 | Delta adds transactions, schema enforcement and time travel to files; Unity Catalog adds three-level names and governance | Bronze 20,030 → silver 19,965 rows; time travel v0 10,000 / v1 20,030; a schema violation was rejected; MERGE updated 3 and inserted 1 |
| 38 | A bundle plus a workflow makes deployment a reviewed, repeatable action; a gate makes promotion a decision with evidence | Gate PASS / BLOCKED / BLOCKED; model loaded where the repo is unimportable; workflows `actionlint`-clean |
| 39 | Data parallelism averages gradients; sharding trades communication for memory; you only need either when the single-device version does not fit or is too slow | Real two-process DDP run: gradient difference 1.5e-08 after averaging; no speedup for a tiny model; FSDP2 split parameters 50.3% / 49.7% |
| 40 | The capstone is a pipeline, and the honest outcome is a card that says what the model is worth | Acceptance check: seven PASS lines; test AUC 0.7205 vs logistic regression 0.7241 |

### Capstone rubric (self-assessment)

Use the rubric in the Week project above. Record your score and the weakest row in your journal.

### Month 2 self-assessment

Tick what you can do **without notes**.

**Concepts**

- [ ] Explain forward pass, loss, backward pass and optimiser step, and what `loss.backward()` computes.
- [ ] Explain why initialisation, normalisation and learning-rate schedules affect trainability.
- [ ] Explain overfitting, regularisation (dropout, weight decay, early stopping) and how to read a loss curve.
- [ ] Do VRAM arithmetic for a model: weights, gradients, optimiser state, activations; explain FP16 vs BF16.
- [ ] Say when deep learning does *not* beat a linear or boosted model on tabular data, and what you would try first.
- [ ] Explain what an embedding is, how transfer learning reuses one, and why recurrent models motivated attention.
- [ ] Describe the lakehouse, Delta Lake guarantees and the three-level Unity Catalog namespace.
- [ ] Explain DDP versus FSDP and when model, tensor or pipeline parallelism enters.

**Skills**

- [ ] Write a PyTorch training loop with validation, checkpointing and a fixed seed, and overfit one batch to test it.
- [ ] Run an Optuna study with nested MLflow runs, and structure a trainer with Lightning and configuration.
- [ ] Build a slice and robustness evaluation with confidence intervals.
- [ ] Write a bundle and a GitHub Actions workflow that deploy with OIDC and pinned actions.
- [ ] Launch a real multi-process job with `torchrun` and check that gradients are averaged.

### Check your understanding

1. Your capstone network's test AUC is 0.7205 with an interval [0.700, 0.739], and logistic regression scores 0.7241. A colleague says "ship the network, deep learning is the future". What do you reply, and what would change your mind?
2. The gate passed v1, then blocked v2 and v3. A week later a v4 passes, 0.004 worse than v1, and v5 passes at 0.004 worse than v4. What went wrong, and what is the fix?
3. A workflow fails with "failed to get OIDC token" on a pull request from a fork. Is that a bug?
4. Why does the acceptance check train its own models in a throwaway directory instead of using your real registry?

<details>
<summary>Answers</summary>

1. The difference is far inside the noise, so the data gives no evidence the network is better, and the linear model is cheaper to train, explain and serve. What would change your mind: a held-out result where the *difference* has an interval above zero, a new feature type the linear model cannot use (raw text, logs, sequences), or much more data.
2. Ratchet drift: each candidate is compared with the *current* champion with a tolerance, so small regressions accumulate to 0.008 below v1. Fix by also comparing with a fixed reference (the baseline, or the best-ever version), or by a floor that moves only deliberately.
3. No. Pull requests from forks do not get an OIDC token (and should not get secrets). Run the Databricks steps only for branches in the repository, behind an environment, and run the local tests for forks.
4. The check must be repeatable and must not move real aliases. A throwaway registry makes it independent of history, and it can run in CI where no registry exists.

</details>

### Month 2 retrospective (journal)

In `ml-lab/journal/day-040.md`, write 15 minutes, no editing:

- **Start, stop, continue:** one study habit each. Compare with your Month 1 answers.
- **The Month 2 idea you would explain first to a colleague**, and the analogy you would use.
- **Your weakest capstone rubric row**, and the specific practice you will do in Week 9 to fix it.
- **The point at which a deep model was the wrong tool**, and what you would try before reaching for one next time.
- **Confidence (1–5)** in: PyTorch training loops, debugging training, VRAM maths, evaluation of deep models, Databricks, distributed training. Re-rate at the end of Month 3.

### Study with NotebookLM

Create a **Month 2 review** notebook (or extend your Week 8 one) with:

- your journal entries for Days 36–40 and your `MODEL_CARD.md`,
- the Week 8 session files (upload them),
- the [PyTorch DDP notes](https://docs.pytorch.org/docs/stable/notes/ddp.html) and the [Databricks bundles documentation](https://docs.databricks.com/aws/en/dev-tools/bundles/) as URLs.

Prompts to run:

1. "Compare my model card with the capstone outline. Which claims have no number behind them, and which numbers have no interval?"
2. "Quiz me with ten mixed questions across Month 2 (autograd, training debugging, VRAM, evaluation, Delta and Unity Catalog, DDP and FSDP). Start easy, get harder, and tell me which day to revisit for each miss."
3. "From my journal entries, summarise my recurring confusions and suggest three flashcards for each."

### What's next: Month 3 preview

Month 3 is **shipping models: packaging, serving, evals and MLOps.** This is where an infrastructure background pays off most.

- **Week 9 — Model artifacts and portable formats (Days 41–45).** What a model file really is (`state_dict`, pickle risks, safetensors), exporting to ONNX (Open Neural Network Exchange), running it with ONNX Runtime, quantisation, and supply-chain controls such as signing and GitHub artifact attestations.
- **Week 10 — Serving and inference infrastructure (Days 46–50).** Batch, online and streaming inference, a FastAPI service, model servers, Kubernetes for inference with KServe and autoscaling, and observability.
- **Week 11 — Evals, testing and monitoring (Days 51–55).** Offline and online evaluation, testing ML systems, drift monitoring, continuous training, and responsible ML.
- **Week 12 — Phase 1 capstone (Days 56–60).** You design, build, ship and demo an end-to-end system.

Today's `pyfunc` packaging and isolated-load test were a first step toward Day 41's question: *what exactly is in a model file, and can you trust it?* To prepare, skim the [PyTorch serialization notes](https://docs.pytorch.org/docs/stable/notes/serialization.html) and decide which of your Month 2 models you want to export first.

## Stretch goals (optional)

- Run the capstone's gate against a *better* baseline (XGBoost with the Day 24 settings) and write down whether the network is still worth registering.
- Add a fourth workflow job that runs `databricks bundle validate` against a persistent Free Edition workspace for every pull request, using an environment with required reviewers for forks.
- Turn the acceptance check into a pytest test with a timeout, and mark it slow so CI runs it nightly.
- Teach the course to someone else: explain DDP gradient averaging with a whiteboard and a two-process `torchrun` run.

## Further reading

- Databricks, [Bundles (Declarative Automation Bundles) documentation](https://docs.databricks.com/aws/en/dev-tools/bundles/), the reference for `databricks.yml`, targets and resources.
- Databricks, [Unity Catalog](https://docs.databricks.com/aws/en/data-governance/unity-catalog/), the governance model behind the three-level names.
- PyTorch, [Distributed Data Parallel notes](https://docs.pytorch.org/docs/stable/notes/ddp.html), the design behind the gradient averaging you verified on Day 39.
- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml), especially "Rule 1: don't be afraid to launch a product without machine learning" and the baseline rules.
- M. Mitchell et al., [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993), the structure the capstone card follows.

## New terms

**capstone acceptance check**, **inner loop (local path)**, **baseline comparison**, **model card (revisited)**, **protected environment**
