# Day 56 — Capstone design: choose a problem, define evals first, write the architecture doc

> **Month 3 · Week 12 · Session 56 of 120** · ~2 hours
> **Prerequisites:** Day 20 (Month 1 capstone), Day 43 (parity tolerances), Day 51 (evaluation strategy), Day 52 (behavioural tests), Day 53 (drift thresholds)
> **You will leave with:** a capstone design document with the evals written *before* any model, a machine-readable `evals.yaml` with a reason for every threshold, and a release gate you have shown to say "no" to models you know are bad.

## Learning objectives

- **Choose** a capstone problem and **state** the decision it supports, the cost of each kind of error, and the non-ML baseline it must beat.
- **Write** an evals spec (metrics, thresholds, slices, behavioural tests, parity, budgets, SLOs, drift limits) *before* training, with a justification for every number.
- **Explain** why the gate evaluates the artifact that ships (the ONNX file) rather than the training object.
- **Test the gate** by feeding it models you know are bad, and **read** which checks catch which failure.
- **Draw** the architecture of the whole path (data to monitoring) with the check that guards each hand-off.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:45 | Learn | Evals-first design, the design doc, the spec, how the gate works, how to choose thresholds |
| 0:45–1:40 | Build | Run the lab; fill in the design doc and your own `evals.yaml` |
| 1:40–2:00 | Reflect | Check your understanding + journal + NotebookLM |

This is the first of five capstone days. Days 57–59 build the system; Day 60 is the demo and a self-assessment. Today is the only day where you write almost no code, and it is the one that decides whether the next three go well.

## Warm-up (10 min)

1. In your cluster work, an *admission policy* is written before the workload it governs. What is the ML equivalent of that policy for a model release?
2. A teammate says "the new model got 0.74 AUC, so we should ship it". Name three questions you would ask before agreeing.
3. Why is a threshold chosen *after* seeing a model's score a weaker control than one chosen before?

<details>
<summary>Answers</summary>

1. The eval gate: thresholds on quality, slices, behaviour, export parity and budgets that a candidate must meet before it gets an image tag. Like admission control, it is code, versioned, and applies to everyone, including you.
2. Better than what (a baseline)? On which data (was it a time-ordered held-out set, and could the label leak)? With what uncertainty (a confidence interval)? For which users (slices)? At which decision threshold (what happens to precision and recall there)? Does the exported artifact give the same numbers?
3. If the number comes from the model, the control just certifies the model. If it comes from the decision (what error costs, what a heuristic achieves), it can *reject* the model. A gate that cannot say no is documentation, not control.

</details>

## Learn (35 min)

### Evals first

In Kubernetes you would not build a cluster and then decide what "healthy" means. For models the temptation is exactly that: train, look at the numbers, and declare them good. **Evals-first design** reverses it. Before training you decide:

1. **What decision does the prediction change?** If no one behaves differently, there is nothing to evaluate.
2. **What does each error cost?** This sets the metric and the decision threshold.
3. **What is the baseline?** The simplest thing that could work: a rule, a heuristic, last week's model. A model that cannot beat it by a margin has not earned its operational cost (a service, a pipeline, an on-call rotation).
4. **What must hold beyond the headline number?** Slices, behaviours, calibration, latency, size.
5. **What will you watch in production**, and what values mean "act"?

Google's [*Rules of Machine Learning*](https://developers.google.com/machine-learning/guides/rules-of-ml) makes the same argument from experience: start with a metric and a simple baseline, and put infrastructure and measurement first, because the model is the part most likely to change.

> **In production:** the evals file is the contract between the people who own the decision (product, on-call, risk) and the people who own the model. Thresholds change through a reviewed pull request, with the reason in the diff. A threshold quietly lowered in a notebook so that a candidate passes is the ML version of disabling a failing test.

### Choose a problem

Your capstone is a model that you ship end to end. You have three options, in increasing difficulty:

| Option | Use when | Notes |
| --- | --- | --- |
| **A. The build-failure predictor** (the reference) | You want to focus on the shipping path | Everything in `labs/week_12` already targets it; you rebuild it yourself from the design doc up |
| **B. Your Month 2 model** | You built a PyTorch model you are proud of | You will replace the training stage and the ONNX export helpers; the gate, service and manifests carry over if the input contract is small and typed |
| **C. Your own problem** | You have data and a decision of your own | Highest value, highest risk: the data work will take most of Day 57 |

Whatever you pick, apply this filter before committing:

- The data exists *today*, is small enough to train on a laptop in minutes, and you may use it.
- There is a **decision** a person or system takes from the prediction.
- You can describe the label, **how late it arrives** and how noisy it is.
- A baseline can be written in a few lines.

If a candidate problem fails the filter, change the problem, not the filter. Do not choose a problem that needs a large language model: that is Phase 2.

### The design document

[`design_doc_template.md`](../../../labs/week_12/design_doc_template.md) has seven sections. Sections 1–4 are the evals-first part; 5–7 are the plan.

| Section | The question it forces |
| --- | --- |
| 1. Problem and decision | Who acts differently, and what does a wrong answer cost? |
| 2. Data | Where does it come from, what is the label, where can it leak, how do you split? |
| 3. Evals | The table of thresholds, each with a *why* |
| 4. Production success and failure | SLOs, label-free monitors, delayed-label monitors, retrain trigger, rollback |
| 5. Architecture | One diagram; each box has a tool, an artifact and a check |
| 6. Risks, non-goals, questions | What could go wrong, and what you are deliberately not doing |
| 7. Plan | Days 57–60, each with a "done when" |

Write it as if a colleague will review it, because on Day 60 you will review your own with fresh eyes.

### The reference spec

The reference capstone's [`evals.yaml`](../../../labs/week_12/evals.yaml) is read by the gate (Day 56), the CI workflow (Day 59) and the monitor (Day 59). A strictly typed loader ([`spec.py`](../../../labs/week_12/spec.py), pydantic with `extra="forbid"`) rejects an unknown or misspelled key, so a typo cannot silently disable a check. The numbers, and why:

| Eval | Value | Why this number |
| --- | --- | --- |
| Decision threshold | 0.2 | About twice the 0.22 base failure rate; flags the riskier half so that recall is high; a person still reads the result |
| AUC floor | 0.68 | The reference scores 0.714; the floor leaves room for sampling noise |
| AUC 95 % interval, lower bound | 0.65 | A good point estimate with a wide interval is a lucky draw |
| Recall at threshold | ≥ 0.62 | Missing a failing run costs a late red build; a false alarm costs a few minutes of CI |
| Baseline margin | ≥ 0.08 AUC | A one-line heuristic (log of lines changed) scores 0.590 on the same rows |
| Champion non-inferiority | CI low > −0.005 | A challenger may be *no worse* than the champion within a margin |
| Slices | `runner_os`, `language`; ≥ 200 rows; ≤ 0.12 below overall | Smaller slices are reported, not judged; they are too noisy to act on |
| Behaviour | all 10 tests pass | Week 11: minimum functionality, invariance, directional |
| Export parity | max abs diff 1e-4, labels agree | Day 43: "same" is a tolerance, not equality |
| Budgets | ≤ 5 MB, single-row p95 ≤ 25 ms | A cheap guard against accidentally shipping the wrong thing |

Every threshold has a reason that is *not* "that is what the model got". The AUC floor is the closest call, and the honest justification is the bootstrap interval rather than the point estimate; you will see in the lab that the ones doing real work are the baseline margin and the behaviours, not the floor.

### How the gate works

[`eval_gate.py`](../../../labs/week_12/eval_gate.py) takes a **bundle** (the Day 45 shape: `model.onnx`, `manifest.json`, `MODEL_CARD.md`, `SHA256SUMS`) and returns a report of checks, each with a value, a requirement and a reason. Three design choices carry over to any problem:

1. **It tests the artifact that ships.** Metrics are computed by running the ONNX file through ONNX Runtime, not by calling the scikit-learn pipeline that produced it. An export bug (a wrong category mapping, a dropped imputer) shows up as a *quality* failure even if the training notebook looked fine. The scikit-learn scores are used only for the **parity** check, which compares the two.
2. **Integrity comes first.** The runtime verifies `SHA256SUMS` before loading anything; a bundle whose bytes changed after packaging fails immediately with a clear reason, and no metric is computed on a file you cannot vouch for.
3. **It never stops at the first failure.** Each failed check is reported, so a rejected candidate tells you everything that is wrong in one run. (The exception is integrity: nothing else is meaningful if the bytes are not the ones you packaged.)

In CI the gate is a command whose **exit code** is the control: `0` lets the pipeline proceed, `1` stops it before an image exists.

> **Where it breaks:** a gate is only as honest as its data. If the evaluation rows leaked into training, or if the test period is not later than the training period for a problem where time matters, every check will pass and the model will still disappoint. Day 57 uses a fixed random split because that is what the Month 1 dataset supports; for your own problem, prefer a **time-based split** when the world changes over time.

### Testing the gate

A control you have never seen fail is a control you do not know works. Today you build three candidates and run each through the same gate:

- **good**: the logistic regression trained on all the training rows;
- **shuffled**: the same model trained with the labels randomly permuted, so it has learned nothing;
- **tiny**: the same model trained on only 100 rows, which is under-fit and unstable.

Plus a fourth case: a good bundle with one byte appended to `model.onnx`.

## Build (60 min)

### Step 1: run the lab

```bash
uv run python labs/week_12/day_056_design_evals_first.py
```

About a minute. It prints the spec as the code sees it, then the verdicts below (captured from a reference run; your numbers should match to the digit because the data and seeds are fixed, except for latency):

```text
shuffled  -> FAIL   failed checks: ['AUC', 'AUC lower bound (95% CI)', 'beats heuristic baseline', 'behavioural tests']
tiny      -> FAIL   failed checks: ['AUC', 'AUC lower bound (95% CI)', 'recall at threshold', 'beats heuristic baseline']
good      -> PASS   failed checks: -
```

### Step 2: read what each failure means

| Candidate | Check that failed | Value | What it tells you |
| --- | --- | --- | --- |
| shuffled | AUC | 0.502 | Chance level: no signal, as designed |
| shuffled | Beats heuristic baseline | 0.502 vs 0.590 | Worse than a one-line rule: the baseline catches a model that is *worse than nothing*, which a floor of 0.5 would not |
| shuffled | Behavioural tests | 5 of 10 pass | The five failing tests include directional ones (10x more lines added should not lower risk; touching tests should not raise it) and a minimum-functionality one (a huge untested change should score above twice the base rate). Behavioural tests state what the model must *do*, which a single aggregate metric cannot |
| tiny | AUC | 0.661 | Under the 0.68 floor |
| tiny | AUC lower bound | [0.642, 0.680] | The interval is wide because the model is unstable |
| tiny | Recall at threshold | 0.441 | The metric the *decision* depends on collapsed even though AUC is "moderate" |

Two things to notice. First, the **shuffled** model *passes* the artifact-size, parity, latency and slice checks: a useless model is still a perfectly good file. Quality checks and engineering checks are independent, and you need both. Second, a model trained on 300 rows still passes this gate (AUC 0.688, interval [0.668, 0.707], recall 0.806). The gate is not magic; it encodes what you decided matters. If a 300-row model is unacceptable for your problem, that is a *requirement* (a minimum training-set size or a stability check) that belongs in the spec.

### Step 3: the tampered bundle

The lab ends with the tampered bundle:

```text
### Release gate: FAIL

| Check | Result | Value | Requirement |
| --- | --- | --- | --- |
| integrity | **FAIL** | BundleError | bundle verifies and loads |

- **integrity**: checksum mismatch for model.onnx
```

Only one row, deliberately: after an integrity failure there is nothing trustworthy to measure.

### Step 4: write your own design document and spec

Copy the template into your `ml-lab` repo as `docs/capstone-design.md` and fill in sections 1–4. If you chose option A, write them *in your own words* from what you learned in Weeks 3, 4 and 11, then compare with the reference spec above; do not copy it. Rules:

1. **Write section 3 before you run any model code**, and commit it on its own. The history (`design doc` before `model`) is part of your Day 60 evidence.
2. **Measure your baseline** (a rule, a prior-week model, the majority class) on your validation split and write its score into the table.
3. **Give every threshold a reason** that is not the model's own score.
4. Create `evals.yaml` for your project, using `labs/week_12/spec.py` as the schema (extend it if your problem needs other checks).
5. Draw the architecture diagram for section 5, with the check that guards each arrow:

```text
data ──validate──> train ──track──> export ──parity──> gate ──attest──> deploy ──smoke──> monitor
(schema)           (seeded,          (ONNX,            (evals.yaml)     (digest,         (SLOs, PSI,
                    fingerprinted)    checksums)                         approval)        flag rate)
```

### Extension tasks

1. Add a **calibration** requirement (an expected-calibration-error ceiling) to the spec, implement it in the gate using `labs/week_11/evalkit.py`, and decide whether `tiny` or `shuffled` trips it.
2. Add a **minimum training-set size** check to the spec and the gate so that the 300-row model fails for the right reason, if that is what you decide you want.
3. Make the AUC threshold *relative*: the gate fails if the candidate is more than 0.02 below the best model recorded in your MLflow experiment. What does that protect against that an absolute floor does not, and what new failure mode does it introduce?

## Reflect (15 min)

### Check your understanding

1. Why does the gate compute metrics from the ONNX file rather than the scikit-learn pipeline?
2. The `shuffled` model passes the size, parity and latency checks. Is that a bug in the gate?
3. Why is a baseline margin a better control than an AUC floor of 0.5 or 0.6?
4. Slices smaller than `min_n` are reported but not judged. What is the risk of *judging* them?
5. Who should be allowed to change a threshold in `evals.yaml`, and how?

<details>
<summary>Answers</summary>

1. Because the ONNX file is what gets deployed. Evaluating it directly means an export error is caught as a quality failure. The training object is kept only to prove, through the parity check, that the export reproduces it.
2. No. Those checks answer different questions (is the file valid, fast and faithful?). A random model is a faithful, fast file. Independent checks keep failures diagnosable.
3. A floor is an absolute number with no connection to the problem; a margin over a baseline ties the requirement to what is achievable without ML. In the lab the shuffled model's AUC of 0.502 is *below the heuristic's 0.590*, so the baseline check would catch it even if the floor were set too low.
4. Noise: a small slice's metric has a very wide interval, so it will fail randomly (blocking good releases and training people to ignore the gate) or pass randomly. Report them so a human can look; judge only when the sample supports a decision.
5. Anyone may propose a change through a pull request, with the reason in the description, and the people who own the decision (not just the model author) approve it. The spec is a contract; changing it is a decision about risk.

</details>

### Journal prompt

In `ml-lab/journal/day-056.md`: *"Which of my capstone's thresholds am I least sure about, what evidence would change my mind, and what would I be tempted to do on Day 59 if my model failed one of them?"* The second half is the point: name the temptation now.

### Study with NotebookLM

Add to your Week 12 notebook:

- this session file and your design document,
- [`evals.yaml`](../../../labs/week_12/evals.yaml), [`eval_gate.py`](../../../labs/week_12/eval_gate.py) and [`design_doc_template.md`](../../../labs/week_12/design_doc_template.md) (upload the files),
- Google's [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) (as a URL).

Prompts to run:

1. "Which rules in this document are about measurement and process rather than modelling, and which of them did my design doc follow?"
2. "Critique my thresholds in `evals.yaml`: which ones have a reason that is really just 'it is what the model got'?"
3. "What are the failure modes of a release gate that I have not covered?"

## Stretch goals (optional)

- Add a **canary** section to your design: what fraction of traffic, for how long, with which abort metric, and how you would measure it (Day 54).
- Write a one-page **pre-mortem**: assume the project failed in production in three months; list the five most likely reasons, then check whether your spec guards against each.
- Review a classmate's (or an AI assistant's) design doc using only the rule "comment on thresholds, not on model choice".

## Further reading

- [Google: Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) (Zinkevich).
- Breck, E. et al. (2017). *The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction.* IEEE Big Data.
- Sculley, D. et al. (2015). *Hidden Technical Debt in Machine Learning Systems.* NeurIPS.
- [MLflow Models documentation](https://mlflow.org/docs/latest/ml/model/).

## New terms

**Evals-first design**, **baseline**, **release gate**, **non-inferiority margin**, **acceptance criterion**, **time-based split**, **pre-mortem**
