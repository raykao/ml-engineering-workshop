# Day 19 — GitHub Actions for ML

> **Month 1 · Week 4 · Session 19 of 120** · ~2 hours
> **Prerequisites:** Days 16–18; you write GitHub Actions workflows for a living
> **You will leave with:** a pull-request workflow that lints, runs unit and data-validation tests, trains a small model, evaluates it, **fails the build on a metric regression** and posts a metrics table on the pull request (PR). You'll also have a local simulation showing the gate pass and fail, plus an OpenID Connect (OIDC) template for training against Azure.

## Learning objectives

- **Explain** what's different about continuous integration (CI) for machine learning (ML): data as an input, nondeterminism, long jobs and statistical pass/fail.
- **Design** an ML testing pyramid: unit tests for feature code, data validation tests, and model-quality tests with tolerances.
- **Implement** an eval gate that compares candidate metrics with a committed baseline and exits non-zero on regression.
- **Report** metrics where reviewers see them: the job summary, a sticky PR comment and uploaded artifacts.
- **Decide** where training should run (in the CI runner, on larger or graphics processing unit (GPU) runners, or as a job on Databricks or Azure Machine Learning) and how CI authenticates there without secrets.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:50 | Learn | CI for ML, the testing pyramid, data validation, eval gates, reporting, where to train, security |
| 0:50–1:45 | Build | Run the CI steps locally, break them on purpose, lint the workflow, install it in `ml-lab` |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. In Day 17's promotion script, the champion-refresh challenger "passed" with precision–recall area under the curve (PR-AUC) +0.0011, 95% confidence interval [−0.0016, +0.0036]. Why was a tolerance needed at all, rather than "candidate ≥ champion"?
2. Yesterday's `dvc.lock` records hashes of the data, code and params. What would a CI job need to do to train on *exactly* the data a commit points to?
3. In your current CI, which job outputs are pass/fail, and which are "it depends"? Give one example of each.

<details>
<summary>Answers</summary>

1. Metrics measured on a finite test set are noisy. With "candidate ≥ champion", an equally good model fails about half the time by chance, and people learn to rerun until it's green. A tolerance sized to the noise lets genuinely equivalent models through while still catching real regressions.
2. Check out the commit, then `dvc pull` (from a remote it can authenticate to). The `.dvc` and `dvc.lock` hashes in that commit determine which bytes arrive.
3. Pass/fail: compilation, unit tests, linting. "It depends": performance benchmarks and load tests, where you compare against a baseline with a tolerance. Model metrics belong in the second category, which is today's main idea.

</details>

## Learn (40 min)

### What's different about CI for ML

You know how to build CI. Here is only what changes when the artifact is a model:

| Concern | Typical service CI | ML CI |
| --- | --- | --- |
| Inputs | Code + config | Code + config + **data** (versioned separately, often large) |
| Determinism | Same commit → same binary | Same commit can give slightly different metrics (random seeds, thread scheduling, library or hardware differences) |
| Pass/fail | Tests are binary | Quality is a **number compared with a baseline, within a tolerance** |
| Duration | Minutes | Minutes for a smoke model; hours or days on GPUs for real training |
| Artifacts | Binary/image | Model, metrics, plots, eval reports. Reviewers need to *see* them |
| Silent failure | Rare: crashes are loud | Common: a bug that leaks the label or drops a feature still produces a model, with plausible metrics |

The last row is the dangerous one. An ML pipeline with a bug usually *runs fine*. The protection is tests that check numbers and data, not just exit codes.

### The ML testing pyramid

| Layer | What it checks | Speed | In the lab |
| --- | --- | --- | --- |
| **Unit tests** | Feature functions, splits, metric code, on tiny hand-made inputs | Milliseconds | [test_pipeline.py](../../../labs/week_04/test_pipeline.py): `add_features` doesn't mutate its input and flags big changes without tests; `time_split` puts the future in test; `evaluate` picks the cost-minimising threshold |
| **Data validation tests** | The *data* meets expectations before you train on it | Seconds | [ci/validate_data.py](../../../labs/week_04/ci/validate_data.py) + tests that feed it deliberately corrupted data |
| **Model quality tests (eval gate)** | A trained model is at least as good as the baseline, within tolerance | Minutes | [ci/check_gate.py](../../../labs/week_04/ci/check_gate.py) |
| Behavioural and slice tests | Invariances, directional expectations, per-segment quality | Minutes | Day 52 (and the Day 20 model card's slice table) |

Two habits make unit tests for ML much more useful:

- **Test the function you ship.** Training and serving should import the same `add_features`. Duplicated feature code in a notebook and a service is the classic **training–serving skew** bug.
- **Use tiny explicit fixtures with known answers.** `[1000 lines, 0 tests] → big_change_no_tests = 1` is a better test than "the AUC is above 0.7".

### Data validation: fail before you train

Most production model incidents start with data, not code. A **data validation** step checks a dataset against explicit expectations and fails the pipeline *before* it trains a broken model. The lab's validator checks:

- **Schema:** required columns exist, numeric columns are numeric, categoricals aren't.
- **Domains:** `runner_os` ∈ {ubuntu, windows, macos}. A new value like `Ubuntu-22.04` fails loudly instead of being silently one-hot encoded as "unknown".
- **Ranges:** `0 ≤ hour_of_day ≤ 23`, `files_changed ≥ 1`, `tests_changed ≤ files_changed`.
- **Missingness:** `cache_hit` may be up to 15% missing (it's 7% normally), and every other column must be complete.
- **Label sanity:** labels are 0/1, and the failure rate is between 5% and 50%.
- **Volume and uniqueness:** at least 1,000 rows, with no duplicate `run_id`.

Each check returns a human-readable message, and the step exits 1 if there are any. Libraries such as pandera and Great Expectations do the same declaratively and at scale. Day 52 compares them. The principle matters more than the tool: **write down your assumptions about the data, and make CI enforce them.**

> **In production:** run the same validator in three places: in CI on the training snapshot, in the training pipeline on each new data version, and in serving on incoming requests (cheaper checks). The thresholds (15% missing, 5–50% failure rate) are policy. Review changes to them like code.

### Eval gates: model quality as a CI check

An **eval gate** is a CI step that compares a candidate model's metrics with a **baseline** and fails on a regression beyond a tolerance. It's the same comparison as Day 17's promotion, run on every pull request. The rules in [gate.py](../../../labs/week_04/gate.py):

| Metric | Direction | Tolerance |
| --- | --- | --- |
| `roc_auc` | higher is better | may drop by ≤ 0.005 |
| `pr_auc` | higher is better | may drop by ≤ 0.005 |
| `brier` | lower is better | may rise by ≤ 0.003 |
| `cost_per_run` | lower is better | may rise by ≤ 0.01 |

A missing or NaN (not a number) metric counts as a failure, so a broken evaluation can't pass by accident.

**Where does the baseline come from?** There are two common choices:

1. **A committed file** (`ci/baseline_metrics.json`, the lab's choice). It's simple, works offline and for forks, and changes to it show up in review. When a PR intentionally changes quality, it updates the baseline in the same PR, and reviewers see the change explicitly. The risk is slow ratcheting down: each PR loses 0.004, within tolerance, and after ten PRs you've lost 0.04. Counter it by also comparing against the original release baseline occasionally, or tighten tolerances over time.
2. **The current champion** (`models:/name@champion`, scored on the same test data in CI). This always compares against what's actually in production, but CI then needs access to the registry and the test data.

**Sizing tolerances.** Use the bootstrap from Day 17: the gate's tolerance should be wider than the typical noise from resampling the test set, or you get flaky failures. For a retrain of the same recipe, Day 17's paired bootstrap interval was about ±0.003 PR-AUC, so 0.005 is reasonable. A different model family had a much wider interval (about ±0.013). Look at the interval, not just the delta, before overriding a red gate. **Pin seeds** (`seed: 42` in `train_config.json`) and dependencies (`uv sync --locked`), so most runs are bit-for-bit reproducible on the same runner image and the tolerance only has to absorb cross-platform differences.

**Choosing metrics.** Gate on threshold-independent metrics (ROC-AUC, receiver operating characteristic AUC; PR-AUC; Brier) plus the business metric (cost at the chosen threshold). Don't gate on F1 or accuracy alone. In the lab's "regression" PR, F1 *rises* (0.4387 → 0.4471) while every other metric gets worse, because the auto-selected threshold moved.

### Reporting: put the numbers where reviewers look

- **Job summary:** anything appended to the file at `$GITHUB_STEP_SUMMARY` is rendered as Markdown on the workflow run page. `check_gate.py` writes its table there, and it also prints a `::error title=Eval gate failed::…` workflow command, so the failure shows as an annotation.
- **PR comment:** reviewers live in the PR conversation. The lab's `comment` job uses `actions/github-script@v9` to keep **one sticky comment** per PR. It finds the previous comment by a hidden HyperText Markup Language (HTML) marker (`<!-- ml-ci-eval-gate -->`) and updates it, so 20 pushes don't create 20 comments. The shell alternative is `gh pr comment "$PR" --body-file gate.md --edit-last --create-if-none` (gh 2.103 has both flags), which edits *your* last comment, whatever it was.
- **Artifacts:** `actions/upload-artifact@v7` with `if: always()` uploads the model, `metrics.json` and `gate.md` even when the gate fails. That's exactly when you need them.

### Where should training run?

| Option | When | Notes |
| --- | --- | --- |
| Standard hosted runner | Smoke-sized training in minutes on central processing units (CPUs): subsets, few epochs, small models | What the lab does. Proves the pipeline works and catches big regressions |
| Larger hosted runners (more CPU or random-access memory (RAM), GPU) | Medium jobs, < ~1 h | Available on paid GitHub plans. Pick by `runs-on` label |
| Self-hosted runners (e.g. GPU nodes on your Kubernetes cluster via Actions Runner Controller) | Long GPU jobs, data that must stay in your network | You own patching and isolation. Never run untrusted fork PRs on them |
| **Trigger a job on an ML platform** (Databricks Jobs, Azure ML jobs, SageMaker) | Real training: hours, many GPUs, big data | CI submits and waits (or doesn't). The platform runs the job, logs to MLflow and registers a model. Day 38 does this with Declarative Automation Bundles (formerly Databricks Asset Bundles) |

A common split: PR CI trains a **small** model on a fixed sample and gates on it, which is fast and catches code and data bugs. Merges to `main` (or a schedule) launch **full** training on the ML platform, whose result goes through Day 17's champion/challenger promotion.

**Caching:**

- `astral-sh/setup-uv@v10.4.2` with `enable-cache: true` caches packages keyed on `uv.lock`. (Unlike `actions/checkout@v7`, `setup-uv` publishes only exact release tags, with no floating `@v10` tag, so pin a full version or, better, a commit SHA.)
- `actions/cache@v6` on `.dvc/cache`, keyed on `hashFiles('**/*.dvc', 'dvc.lock')`, avoids re-downloading unchanged data. Restore keys allow partial hits, and `dvc pull` then fetches only what's missing.

The usual per-repository cache quotas still apply, so very large datasets belong in the Data Version Control (DVC) remote, not the Actions cache.

### Security: least privilege and keyless cloud access

Brief, because you know this well. The ML-specific points:

- **`permissions: contents: read`** at the top. Only the `comment` job gets `pull-requests: write`.
- **Fork PRs** get a read-only `GITHUB_TOKEN` and no secrets. The workflow skips the comment job for forks rather than using `pull_request_target`, which would run untrusted PR code with write access. That's dangerous anywhere, and doubly so when "the code" is a training script that can read your data.
- **Remote tracking servers and data stores** should be accessed with **OIDC (OpenID Connect)** federation, not stored keys. [workflows/ml-train-azure.yml](../../../labs/week_04/workflows/ml-train-azure.yml) sets `permissions: id-token: write` and calls `azure/login@v3` with a client ID, tenant ID and subscription ID (repository *variables*, not secrets). After that, `dvc pull` from an Azure Blob remote picks up the credential through DefaultAzureCredential. The federated credential on the Microsoft Entra app or managed identity is scoped to `repo:<owner>/<repo>:environment:training`, so only jobs in that protected environment can assume it.
- **Data is sensitive output.** Artifacts and logs are visible to anyone with read access to the repository. Don't upload raw training data or print rows of personal data in CI logs.

### The lab workflow at a glance

```mermaid
flowchart LR
    PR[pull_request] --> LT["lint-and-test<br/>ruff · pytest<br/>(unit + data validation)"]
    LT --> TEG["train-evaluate-gate<br/>validate data → train → evaluate<br/>→ check_gate (exit 1 on regression)<br/>→ job summary · upload-artifact"]
    TEG -->|always, same-repo PRs| C["comment<br/>sticky PR comment<br/>(pull-requests: write)"]
```

## Build (55 min)

Reference solution: [labs/week_04/ci/](../../../labs/week_04/ci/) has `validate_data.py`, `train.py`, `evaluate.py`, `check_gate.py`, `train_config.json` and `baseline_metrics.json`. [labs/week_04/workflows/ml-ci.yml](../../../labs/week_04/workflows/ml-ci.yml) is the PR workflow and [ml-train-azure.yml](../../../labs/week_04/workflows/ml-train-azure.yml) the OIDC template. [labs/week_04/day_019_ci_locally.py](../../../labs/week_04/day_019_ci_locally.py) is the local simulation.

The workflows live under `labs/week_04/workflows/`, not `.github/workflows/`, so they don't run in the workshop repository. You'll install them in `ml-lab` in Step 6.

### Step 1 — Read the CI scripts (10 min)

Each CI step is a small command-line program that writes files and returns an exit code. There's no logic in YAML (YAML Ain't Markup Language):

| Step | Command | Writes | Exit 1 when |
| --- | --- | --- | --- |
| Validate | `python -m labs.week_04.ci.validate_data [--csv FILE]` | stdout | any data problem |
| Train | `python -m labs.week_04.ci.train [--config FILE] --out-dir DIR` | `DIR/model.joblib`, `DIR/train_meta.json` (incl. the threshold) | crash |
| Evaluate | `python -m labs.week_04.ci.evaluate --model-dir DIR` | `DIR/metrics.json` | crash |
| Gate | `python -m labs.week_04.ci.check_gate --candidate … --baseline … --report …` | `gate.md`, `$GITHUB_STEP_SUMMARY` | any metric beyond tolerance |

`train.py` picks the threshold on the validation split and evaluates on test, just like Days 16–17. With the committed config, its metrics equal `baseline_metrics.json` exactly. If `MLFLOW_TRACKING_URI` is set, it also logs the run and model to MLflow (experiment `build-failure-ci`). That's how full training on a platform would report back.

**What just happened?** Keeping logic in Python and out of YAML means every step runs identically on your laptop, in Actions and on a self-hosted runner. It's also why you can simulate the pipeline in Step 2.

### Step 2 — Simulate the pipeline locally (10 min)

```bash
uv run python labs/week_04/day_019_ci_locally.py
```

It takes about 10 seconds. It runs the same commands as the workflow, in order:

```text
$ python -m labs.week_04.ci.validate_data
data validation passed: 20,000 rows, failure rate 22.2%
-> exit code 0
$ python -m labs.week_04.ci.validate_data --csv labs/week_04/output/ci-local/corrupted_ci_runs.csv
data validation FAILED (3 problems):
  - runner_os: unexpected categories ['Ubuntu-22.04']
  - hour_of_day: 10 values above 23
  - lines_added: 2.5% missing (limit 0%)
-> exit code 1
$ python -m labs.week_04.ci.train --out-dir labs/week_04/output/ci-local/pr-good
trained logreg {'alpha': 100.0} on 12,000 rows; threshold 0.17
...
### Eval gate: ✅ PASS
...
-> exit code 0
$ python -m labs.week_04.ci.train --config labs/week_04/output/ci-local/train_config_regression.json --out-dir labs/week_04/output/ci-local/pr-regression
trained logreg {'alpha': 100000.0} on 12,000 rows; threshold 0.22
$ python -m labs.week_04.ci.evaluate --model-dir labs/week_04/output/ci-local/pr-regression
{"roc_auc": 0.7036, "pr_auc": 0.4356, "brier": 0.1709, "threshold": 0.22, "f1": 0.4471, "precision": 0.3312, "recall": 0.6882, "cost_per_run": 0.6502, "base_rate": 0.2205}
$ python -m labs.week_04.ci.check_gate --candidate ... --baseline labs/week_04/ci/baseline_metrics.json ...
### Eval gate: ❌ FAIL

| metric | baseline | candidate | delta | allowed | result |
| --- | ---: | ---: | ---: | ---: | :---: |
| roc_auc | 0.7139 | 0.7036 | -0.0103 | ≥ -0.005 | ❌ |
| pr_auc | 0.4568 | 0.4356 | -0.0212 | ≥ -0.005 | ❌ |
| brier | 0.1512 | 0.1709 | +0.0197 | ≤ +0.003 | ❌ |
| cost_per_run | 0.6338 | 0.6502 | +0.0164 | ≤ +0.01 | ❌ |

::error title=Eval gate failed::regression beyond tolerance in: roc_auc, pr_auc, brier, cost_per_run
-> exit code 1
gate exit codes: good PR = 0, regression PR = 1
```

The script finishes by printing `labs/week_04/output/ci-local/step_summary.md`, the file that stands in for `$GITHUB_STEP_SUMMARY`.

**What just happened?** The "regression PR" is a one-character typo: `alpha` 100 → 100000, one zero too many. Nothing crashed. The model trained, evaluated and produced plausible numbers, and its F1 even went *up*. Only the gate noticed. That's the silent-failure row from the Learn table, caught.

### Step 3 — Break it yourself (10 min)

Try each of these and predict the outcome before running:

```bash
# a) a milder change: does alpha=10 pass?
echo '{"model": "logreg", "params": {"alpha": 10.0}, "seed": 42}' > labs/week_04/output/ci-local/alpha10.json
uv run python -m labs.week_04.ci.train --config labs/week_04/output/ci-local/alpha10.json --out-dir labs/week_04/output/ci-local/alpha10
uv run python -m labs.week_04.ci.evaluate --model-dir labs/week_04/output/ci-local/alpha10
uv run python -m labs.week_04.ci.check_gate --candidate labs/week_04/output/ci-local/alpha10/metrics.json \
  --baseline labs/week_04/ci/baseline_metrics.json; echo "exit $?"

# b) the data and gate tests
uv run pytest -q labs/week_04/test_ci.py labs/week_04/test_pipeline.py
```

a) passes: ROC-AUC 0.7132, PR-AUC 0.455, cost 0.6382, all within tolerance. b) gives 29 passed. Now open [test_ci.py](../../../labs/week_04/test_ci.py). The validation tests corrupt good data in six ways (missing column, out-of-range value, new category, missingness, label rate, too few rows) and assert that each is caught. Add a seventh: duplicate `run_id`s.

**What just happened?** Testing the validator with deliberately broken data is how you know it would catch the real thing. It's a test of your tests, much like checking that an alert actually fires.

### Step 4 — Lint the workflow (5 min)

```bash
actionlint labs/week_04/workflows/*.yml   # install: https://github.com/rhysd/actionlint
```

No output means no problems (actionlint 1.7.12, with shellcheck installed so `run:` scripts are checked too). Then read [ml-ci.yml](../../../labs/week_04/workflows/ml-ci.yml) top to bottom and find:

- the `paths:` filter, `concurrency` (cancel superseded runs) and `timeout-minutes` on every job;
- `uv sync --locked`, which fails if `uv.lock` is out of date, so CI never resolves fresh versions;
- the commented-out DVC cache and `dvc pull` steps;
- the comment job's `if:`, which runs even when the gate failed (`always()`) but skips forks and skipped gates.

### Step 5 — The OIDC training template (5 min)

Read [ml-train-azure.yml](../../../labs/week_04/workflows/ml-train-azure.yml). It isn't wired to a subscription in this course. The one-time setup is infrastructure you've done before:

- a Microsoft Entra app registration or user-assigned managed identity with a federated credential for this repository's `training` environment;
- the *Storage Blob Data Reader* role on the DVC container;
- repository variables for the IDs and `MLFLOW_TRACKING_URI`.

The ML-specific part is the order: log in, restore the DVC cache, `dvc pull` the data pinned by the commit, then train with MLflow pointed at the remote server.

### Step 6 — Install it in `ml-lab` (10 min)

1. Copy `labs/week_04/workflows/ml-ci.yml` to `ml-lab/.github/workflows/ml-ci.yml`. Adjust paths and module names to your layout (`OUT_DIR`, `BASELINE`, the `python -m` targets and the ruff/pytest paths).
2. Copy or adapt the four CI scripts and the tests. Generate your `baseline_metrics.json` by running your train and evaluate on `main` and committing the output.
3. Open a PR that changes nothing important (a comment), and check the green checks, the job summary, the artifact and the sticky comment.
4. Open a second PR with a deliberate regression (your own "one zero too many") and confirm the gate fails and the comment updates in place.
5. In branch protection or a ruleset for `main`, make `train-evaluate-gate` a **required status check**.

## Reflect (15 min)

### Check your understanding

1. A PR changes only `README.md`. With the lab's `paths:` filter, does the workflow run? What should happen to the required status check in that case, and how do teams usually handle it?
2. Your gate fails intermittently on PRs that don't touch model code: PR-AUC −0.006 one time, +0.001 the next. List two likely causes and a fix for each.
3. Why does the lab gate on ROC-AUC, PR-AUC, Brier and cost, but not on F1 or accuracy?
4. A contributor's PR from a fork gets no metrics comment. Is that a bug? What do they see instead?
5. A teammate suggests `pull_request_target` "so forks get comments too". What's the risk specific to an ML training workflow?
6. Your full training run takes 6 hours on 4 GPUs. Sketch a CI/CD (continuous integration and continuous delivery) design that still gives PR authors fast feedback.

<details>
<summary>Answers</summary>

1. No: no listed path changed. If `train-evaluate-gate` is a required check, the PR will wait forever for a check that never reports. Common fixes are to drop the `paths:` filter and do path detection inside the job (succeeding early), or to use a ruleset that only requires the check when it runs.
2. (a) Nondeterminism: an unpinned seed, multithreaded nondeterminism, or a runner image and library change. Fix by pinning seeds and dependencies (`uv sync --locked`) and recording the runner image. (b) The tolerance is smaller than the test-set noise. Fix by sizing it with a bootstrap and widening it, or by evaluating on a larger fixed test set. Also check whether the data changed: if CI pulls "latest" data instead of the commit's pinned version, the test set itself moves.
3. F1 and accuracy depend on the threshold, which the pipeline re-selects. The alpha=100000 regression *raised* F1 while every threshold-free metric and the business cost got worse. Accuracy is also misleading with a 22% positive class.
4. It's by design. Fork PRs get a read-only token, so the comment job is skipped. They still see the check's pass/fail, the job summary table and the artifact on the run page.
5. `pull_request_target` runs in the base repository's context with a write token and access to secrets. If it checks out and runs the PR's code (training scripts, `pip install` of the PR's dependencies, data loaders), an attacker's PR can exfiltrate secrets, data-store credentials or the training data, or poison the cache or the model registry.
6. On PRs: lint, unit tests, data validation, and a smoke train on a fixed sample with an eval gate in under 10 minutes. On merge to `main`, or nightly: submit full training to Databricks or Azure ML (OIDC login, `dvc pull` there or a platform data reference), log to MLflow, register a challenger, and run the champion/challenger gate from Day 17. A human approves promotion via a protected environment. Report the full-run metrics back as a commit status or issue comment.

</details>

### Journal prompt

In `ml-lab/journal/day-019.md`: *"Take my team's existing CI template for a service. Annotate each job: keep as-is, change for ML, or add new. What's the one ML-specific check I'd add first to an existing ML repo at work, and what incident would it have prevented?"*

### Study with NotebookLM

Add to your Week 4 notebook:

- this session file,
- [ml-ci.yml](../../../labs/week_04/workflows/ml-ci.yml) and [gate.py](../../../labs/week_04/gate.py) (upload the files),
- Google's [The ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) paper (as a URL, Uniform Resource Locator).

Prompts to run:

1. "Score this workflow against The ML Test Score rubric. Which tests does it implement, and which three gaps should I close next?"
2. "Generate five realistic PR scenarios (data change, refactor, new feature, dependency bump, threshold change) and quiz me on whether the gate should pass, and why."
3. "Explain to an infrastructure engineer why a model-quality gate needs tolerances and how to size them, using the bootstrap idea from the session."

## Stretch goals (optional)

- Switch the baseline to the champion: add a step that loads `models:/build-failure-predictor@champion` from a tracking server, scores it on the same test split and writes `baseline_metrics.json` on the fly. What access does CI now need?
- Add a `dvc repro` job: restore `.dvc/cache` with `actions/cache@v6`, `dvc pull`, `dvc repro`, then `dvc metrics diff main --md >> "$GITHUB_STEP_SUMMARY"`.
- Add a bootstrap interval to the PR comment (use `bootstrap_delta` from `gate.py`), so reviewers see the noise as well as the delta.
- Add a slice gate: fail if recall for `runner_os == windows` drops more than 0.03 (the model card on Day 20 shows why slices matter).

## Further reading

- GitHub Docs, [Adding a job summary](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-commands#adding-a-job-summary) and [workflow commands for annotations](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-commands#setting-an-error-message).
- GitHub Docs, [Configuring OpenID Connect in Azure](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-azure).
- E. Breck et al., [The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) (2017).
- D. Sculley et al., [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) (NeurIPS 2015), on why ML systems fail silently.
- GitHub Security Lab, [Keeping your GitHub Actions and workflows secure: Preventing pwn requests](https://securitylab.github.com/resources/github-actions-preventing-pwn-requests/), on the `pull_request_target` risk.

## New terms

CI (continuous integration) for ML, ML testing pyramid, training–serving skew, data validation, eval gate, baseline metrics, tolerance, smoke training, job summary, sticky PR comment, larger runner, self-hosted runner, OIDC (OpenID Connect) federation, required status check, `pull_request_target`
