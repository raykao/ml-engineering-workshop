# Day 54 — Continuous training pipelines: retraining triggers, champion/challenger, shadow and A/B deployments

> **Month 3 · Week 11 · Session 54 of 120** · ~2 hours
> **Prerequisites:** Day 19 (eval gate), Day 48 (MLflow), Day 51 (paired comparisons), Day 53 (drift signals)
> **You will leave with:** a retraining policy as code, a promotion gate that compares a challenger with the champion using intervals and slices, MLflow aliases that make promotion and rollback one call, shadow and A/B machinery, and a GitHub Actions workflow that ties them together.

## Learning objectives

- **Define** continuous training (CT) and **choose** retraining triggers (schedule, data drift, prediction drift, performance decay) with guards that stop retrain storms.
- **Implement** a champion/challenger promotion gate and **move** MLflow model aliases to promote and roll back.
- **Compare** shadow deployment, canary and A/B testing and **say** what each can and cannot measure.
- **Implement** deterministic traffic assignment and a sample-ratio-mismatch check.
- **Read** a GitHub Actions retraining workflow with a manual approval on promotion.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:45 | Learn | CT, triggers, champion/challenger, aliases, shadow, A/B, the workflow |
| 0:45–1:40 | Build | Run the lab; read the policy, gate, alias moves, shadow and A/B output |
| 1:40–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. In Kubernetes you can roll back a Deployment with one command. What state must be preserved so that rolling back a *model* is just as cheap?
2. Why is "retrain whenever drift is detected" a risky policy?
3. In the Day 51 lab the challenger was significantly worse by AUC but not by decisions. What would you want a promotion gate to check besides the headline metric?

<details>
<summary>Answers</summary>

1. The previous artefact (immutable and still loadable) plus a pointer to which version is live, so reverting is a pointer move rather than a retrain. A model registry with aliases provides exactly this.
2. Drift can be harmless; retraining on a few hundred fresh rows can make the model *worse*; drift that persists would trigger retrains every day; and automated retrains multiply the number of things that can go wrong. Guard with minimum data, cooldowns and a gate.
3. Calibration (Brier score), slice regressions, behavioural tests (Day 52), latency and size, and whether the improvement is statistically distinguishable from noise.

</details>

## Learn (35 min)

### Continuous training

**Continuous training (CT)** is the automated retraining, validation and (conditional) promotion of a model as new data arrives. Where CI/CD tests and ships *code* on every change, CT is the extra loop ML needs because the *data* changes. Google's MLOps whitepaper describes maturity levels from manual notebooks, through automated training pipelines (level 1: CT with a validated pipeline), to CI/CD of the pipeline itself (level 2). Most teams need level 1 well before they need level 2.

A CT pipeline is a normal pipeline with four ML-specific stages: **validate data** (Day 52), **train a challenger**, **evaluate it against the champion** on the same fresh data, and **promote or reject** with a recorded reason. Day 55's governance record logs every promotion.

### Retraining triggers

| Trigger | Fires when | Strength | Weakness |
| --- | --- | --- | --- |
| **Schedule** | Model older than N days | Simple, predictable | Wasteful or too slow |
| **Data drift** | Feature PSI/KS crosses a threshold | Early, no labels needed | Often harmless (Day 53) |
| **Prediction drift** | Score distribution moved | Model-aware, no labels | Ambiguous cause |
| **Performance decay** | Measured AUC/recall dropped | Authoritative | Needs labels, which are delayed |
| **New data volume** | N new labelled rows | Easy to reason about | Ignores whether data is useful |

Triggers *propose*; **guards** *block*. [`continuous_training.py`](../../../labs/week_11/continuous_training.py) implements `decide(signals, policy)`, which returns a decision with the reasons and the guards that blocked it. Two guards matter most: a **minimum number of labelled rows** (retraining on too little data is worse than not retraining) and a **cooldown** (so one flapping signal cannot cause a retrain every hour). Guards never create a retrain; only triggers do.

### Champion/challenger and the registry

The **champion** is the model currently serving; a **challenger** is a candidate trained on newer data or with a different approach. The challenger must *earn* promotion. The **MLflow Model Registry** stores versioned models and supports **aliases**: named, mutable pointers to a version. (The older "stages" such as Staging and Production are deprecated in favour of aliases and tags.) A serving system loads `models:/ci-failure-predictor@champion`; promotion is "move the alias", rollback is "move it back". The lab uses three aliases: `champion`, `challenger` and `previous-champion`. Keeping the previous version under its own alias makes rollback a single operation, and it also makes rollback its own inverse (roll back twice and you are where you started). Compare this with a Kubernetes `Deployment` image tag: the alias is the *mutable* pointer; version numbers are the *immutable* reference you pin in an audit trail.

> **Where it breaks:** if your serving system caches the model forever, moving an alias changes nothing. Decide how a running service learns about the move (a rollout restart is simplest, and a GitOps change to the deployed model version is the most auditable). Pointing a Deployment at an alias is convenient but makes "what is running?" a question for the registry rather than the manifest.

### The promotion gate

The gate is where Day 51 pays off. [`evaluate_gate`](../../../labs/week_11/continuous_training.py) promotes only if:

1. **Non-inferior:** the 95% paired-bootstrap interval for the AUC difference does not extend below −0.005 (a margin you choose in advance).
2. **Significantly better** on at least one metric: the interval's lower end is above 0 for AUC or for the Brier score (a lower Brier score means better-calibrated probabilities; the lab uses the negated score so that "higher is better").
3. **No slice regressions:** no slice with at least 200 rows loses more than 0.03 AUC.

Every failing condition adds a reason string, and the whole decision is saved as JSON, so a human reviewing a rejected retrain sees *why*.

### Shadow, canary and A/B

| Strategy | Who sees the new model's output? | What can you measure? | Risk |
| --- | --- | --- | --- |
| **Shadow** (dark launch) | Nobody: it scores live inputs, the output is only logged | Agreement with the champion, latency, errors, score distributions. **Not** outcomes (nobody acted on its output) | None to users; extra compute |
| **Canary** | A small share of traffic | Operational health, early quality signals | Small share affected |
| **A/B test** | Randomly assigned groups | Causal effect on a downstream metric | Half the users get the challenger |
| **Interleaving** (ranking only) | Mixed results in one list | Preference | Specific to ranking |

Shadow is the safest first step and the natural analogue of traffic mirroring in a service mesh. Its limit is fundamental: since the shadow model's predictions are never acted on, you cannot learn what *would have happened*. A canary on a model differs from a canary on code: error rate and latency look fine even when decisions are worse, so the canary needs a *quality* guardrail (Day 50's prediction-distribution and delayed-label metrics).

**A/B assignment** must be deterministic and independent. Hash `experiment_salt:unit_id` and take it modulo the number of buckets: the same unit always lands in the same arm (no flip-flopping), and a different salt gives an independent split so one experiment's arms do not leak into another's. **Randomisation unit** matters (user, session, repository); if arms share a unit you get interference.

A **sample ratio mismatch (SRM)** check is the first thing to run on any experiment: a chi-square test that the observed arm sizes match the configured split. A tiny p-value (the convention is 0.001) means assignment or logging is broken (a crashing arm, bots, a redirect), and every other number is suspect.

### The workflow

[`workflows/retrain.yml`](../../../labs/week_11/workflows/retrain.yml) is a GitHub Actions workflow with three triggers: a weekly `schedule`, a manual `workflow_dispatch` with a model-family input, and a `repository_dispatch` of type `drift-detected` that your monitoring job fires. The `train-and-gate` job validates data, trains a challenger, registers it, runs the gate and uploads `decision.json`. The `promote` job runs **only if the gate passed**, in an `environment: production` that you configure with required reviewers, so a human approves moving the alias. A `concurrency` group keeps two retrains from racing to move the same alias, and `permissions: contents: read` keeps the token minimal. The MLflow tracking URI is a repository *variable*; credentials, if your server needs them, would be *secrets*.

## Build (60 min)

### Step 1: run the lab

```bash
uv run python labs/week_11/day_054_continuous_training.py
```

(About a minute and a half; it uses a temporary SQLite MLflow registry under `labs/week_11/output/`, so no server is needed.) You may use your Month 2 model by replacing `build_sklearn` in `retrain.py` with your trainer; the gate needs only probabilities.

### Step 2: triggers

The policy defaults are: retrain if the model is at least 30 days old, max feature PSI or score PSI at least 0.25, or AUC down by at least 0.03; require at least 2,000 labelled rows and a 3-day cooldown. Six scenarios:

| Scenario | Retrain? | Why |
| --- | --- | --- |
| Healthy | no | no reasons |
| 45 days old | **yes** | schedule |
| Input drift (max PSI 0.29), plenty of labels | **yes** | data drift |
| Input drift, 300 labelled rows | no | blocked: only 300 labelled rows (need 2000) |
| AUC fell 0.05, retrained yesterday | no | blocked: cooldown (1.0 days) |
| Drift + AUC fall + stale | **yes** | four reasons at once |

The last scenario shows the value of recording *every* reason, not the first one.

### Step 3: the retrain job and the aliases

The lab plays the job: champion = logistic regression trained on year 1; challenger = logistic regression trained on year 1 **plus** the fresh (drifted) training rows; both evaluated on the drifted year's test rows.

| Comparison | Result |
| --- | --- |
| AUC difference (challenger − champion) | −0.0011, 95% CI [−0.0032, +0.0008] — non-inferior |
| Negated Brier difference | +0.0024, 95% CI [+0.0013, +0.0036] — significantly better |
| Gate | **promote**: non-inferior on AUC, significantly better, no slice regression |

This is the Day 51/53 story as code. The AUC is unchanged (the *ranking* did not decay) but the retrained model is better *calibrated* for the new distribution, and only the Brier-score comparison sees it. A gate on AUC alone would have rejected a useful retrain.

The alias moves, from the lab:

| After | `champion` | `challenger` | `previous-champion` |
| --- | --- | --- | --- |
| Retrain job (gate passed, not yet promoted) | v1 | v2 | — |
| `promote` | v2 | (removed) | v1 |
| `rollback` | v1 | — | v2 |
| `rollback` again | v2 | — | v1 |

Rollback is its own inverse because it swaps the two aliases. The lab also tags each version with `trained_on=original` or `original+fresh`, so the registry answers "what data produced this model?".

> **In production:** registering a model records its dependencies. MLflow detects a `uv` project and logs the exported lockfile (the lab prints "exported 237 dependencies via uv"). Skops, the safe serialisation format that MLflow 3.18 uses for scikit-learn models in this lab, needs an explicit list of trusted types (`skops_trusted_types`); the lab keeps that list per model family. This is Day 41's lesson again: loading an artefact is code execution unless the format prevents it.

### Step 4: a challenger the gate must reject

To prove the gate can say no, the lab trains a gradient-boosting model on just 300 fresh rows. The verdict is **promote: False**, with three reasons:

- AUC may be worse: the interval's lower end is −0.1023, far below −0.005;
- no significant improvement on AUC or Brier score;
- slice regressions in every runner OS and language (for example python −0.119, windows −0.118, rust −0.109).

A gate that never rejects anything is not a gate; test yours with a model you know is bad.

### Step 5: shadow mode

`ShadowRunner` wraps champion and challenger: it always returns the **champion's** response, scores the challenger on the same input, and records the paired outputs, latency and any error. On 4,000 rows in batches of 100:

| Measure | Value |
| --- | --- |
| Decision agreement at threshold 0.2 | 0.9305 |
| Spearman rank correlation of scores | 0.9939 |
| Mean absolute score difference | 0.0327 |
| Challenger latency per 100-row call | about 15 ms (noisy: the host was loaded) |
| A crashing challenger | the champion's response is still served, error recorded |

Agreement of 93% means that about 7% of decisions would differ if you swapped the models. Whether those 7% are improvements is exactly what shadow mode *cannot* tell you; that needs labels or an A/B test. In production, the shadow call must run **off the request path** (asynchronously, with a timeout) so a slow challenger cannot slow the champion; the lab's wrapper shows the error-isolation contract, and a real service would add a queue.

### Step 6: A/B assignment, SRM and test size

Assignment by `sha256(salt:run_id)`:

| Check | Result |
| --- | --- |
| Arm sizes | A 2,035, B 1,965 |
| Same id, same arm on re-assignment | true |
| Overlap with another experiment's B arm | 0.253 (independence predicts 0.25) |
| SRM, healthy | p = 0.268, no mismatch |
| SRM after losing 10% of B's rows | p = 1.5e-5, **mismatch** |

Then the lab serves arm A with the champion and arm B with the challenger on the drifted test rows, and compares **recall among failing runs** (the share of real failures that were flagged):

| Arm | Failing runs | Share flagged (recall) | Overall flag rate |
| --- | --- | --- | --- |
| A (champion) | 692 | 0.815 | 0.645 |
| B (challenger) | 639 | 0.875 | 0.738 |

The recall difference is +0.0598 (z = 3.0, p = 0.0027): significant. But read the last column. The challenger flagged 74% of runs instead of 65%: **recall rose because it flags more, not because it ranks better** (the two models have nearly the same AUC), the classic trade-off at a fixed threshold. "Recall improved" is not an unconditional win; an A/B test needs a *guardrail* metric (alert volume, reviewer time) alongside the target. The lab also shows how many *failing runs per arm* you need to detect a given recall improvement from 0.82: to 0.84, 5,664; to 0.87, 843; to 0.92, 183. A small expected lift needs orders of magnitude more data.

### Step 7: read the workflow

Check the workflow with `actionlint`, then answer in your journal: who approves a promotion, what stops two retrains racing, what happens if the data validation step fails, and what the `promote` job can do that `train-and-gate` cannot.

```bash
actionlint labs/week_11/workflows/retrain.yml
```

(install: `go install github.com/rhysd/actionlint/cmd/actionlint@latest`, or your package manager.)

> **Not executed in the reference run:** the workflow on GitHub (it needs a reachable MLflow tracking server and a configured `production` environment). The jobs' commands, `python -m labs.week_11.validation` and `python -m labs.week_11.retrain`, were run locally against a SQLite registry, and `actionlint` passes.

### Extension tasks

1. Add a **minimum-effect** rule to `decide`: skip a retrain if the last retrain's gate said "no significant improvement" twice in a row. What does that protect against?
2. Add a latency guardrail to `evaluate_gate` (the challenger's p95 must be within 20% of the champion's).
3. Add a `canary` step between `train-and-gate` and `promote` that moves 10% of traffic using the Day 49 KServe `canaryTrafficPercent` field, and describe the metric that would abort it.

## Reflect (15 min)

### Check your understanding

1. Why do triggers propose and guards block, instead of one list of conditions?
2. The gate promoted a challenger whose AUC difference was −0.0011. Is that a bug?
3. What can shadow deployment tell you about a challenger, and what can it not?
4. Why do you hash `salt:unit_id` instead of choosing an arm at random per request?
5. SRM fails with p = 1.5e-5. Do you still read the A/B result?

<details>
<summary>Answers</summary>

1. A guard such as "enough labelled rows" is not a *reason* to retrain; if guards were just more triggers, a satisfied guard would cause retrains. Keeping them separate keeps the logic and the explanations clear.
2. No. The gate demands *non-inferiority* (within a margin) on AUC and a significant improvement on *some* metric. Here the Brier score improved significantly while AUC is statistically unchanged.
3. It can tell you latency, errors, agreement with the champion and score distributions on real inputs. It cannot tell you whether the challenger's decisions are *better*, since no one acted on them.
4. The same unit must stay in the same arm across requests (consistent experience, valid statistics), and the assignment must be reproducible for analysis. A per-experiment salt makes different experiments independent.
5. No. A mismatch means the groups are not what you designed (lost rows, bots, a crash in one arm), so the comparison is biased. Find the cause first.

</details>

### Journal prompt

In `ml-lab/journal/day-054.md`: *"What would my retraining policy be for my own model — which triggers, which guards, who approves promotion, and how would I roll back at 3 a.m.?"* Include your answers to the workflow questions from Step 7.

### Study with NotebookLM

Add to your Week 11 notebook:

- this session file,
- [`continuous_training.py`](../../../labs/week_11/continuous_training.py), [`retrain.py`](../../../labs/week_11/retrain.py) and [`workflows/retrain.yml`](../../../labs/week_11/workflows/retrain.yml) (upload the files),
- the [MLflow Model Registry documentation](https://mlflow.org/docs/latest/ml/model-registry/) and Google's [MLOps: Continuous delivery and automation pipelines in machine learning](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) (as URLs).

Prompts to run:

1. "Compare level 0, 1 and 2 MLOps maturity and what a small team should do first."
2. "Explain sequential testing and why peeking invalidates a fixed-horizon A/B test."
3. "How do feedback loops (a model's decisions changing future training data) bias continuous training?"

## Stretch goals (optional)

- Replace the fixed 0.2 threshold in the A/B comparison with a threshold chosen to equalise the flag rate between arms, and re-run. Does the recall difference survive?
- Implement a **multi-armed bandit** (Thompson sampling) assignment and discuss when it is better and worse than a fixed split.
- Wire the `drift-detected` dispatch from a Day 53 drift check using `gh api repos/OWNER/REPO/dispatches`.

## Further reading

- [Google Cloud: MLOps — continuous delivery and automation pipelines in machine learning](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning).
- [MLflow Model Registry documentation](https://mlflow.org/docs/latest/ml/model-registry/).
- Kohavi, R., Tang, D., Xu, Y. (2020). *Trustworthy Online Controlled Experiments.* Cambridge University Press.
- Sculley, D. et al. (2015). *Hidden Technical Debt in Machine Learning Systems.* NeurIPS.
- [GitHub Docs: Deployments and environments](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments).

## New terms

**Continuous training (CT)**, **retraining trigger**, **guard**, **champion**, **challenger**, **model alias**, **shadow deployment**, **A/B test**, **sample ratio mismatch (SRM)**, randomisation unit, guardrail metric, **model registry**
