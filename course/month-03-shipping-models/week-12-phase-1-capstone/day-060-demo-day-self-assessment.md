# Day 60 — Demo day and Phase 1 self-assessment

> **Month 3 · Week 12 · Session 60 of 120** · ~2 hours
> **Prerequisites:** Days 56–59 (your capstone design, pipeline, serving container, manifests and CI/CD)
> **You will leave with:** a rehearsed 10-minute demo that shows failures as well as successes, an honest rubric score with the evidence behind each number, an ML Test Score for your system, a Phase 1 retrospective and a plan for what to fix first.

## Learning objectives

- **Demonstrate** an end-to-end model service, including the gate rejecting a bad model and the monitor alerting on drift.
- **Score** your own capstone against a weighted rubric, citing evidence for every level you claim.
- **Assess** your system with the *ML Test Score* rubric and **identify** the cheapest improvements.
- **Reflect** on Phase 1 (Months 1–3) and **choose** the habits and gaps to carry into Phase 2.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:35 | Learn | The demo script, the rubric, scoring honestly |
| 0:35–1:35 | Build | Run the reference demo; rehearse and record yours; score yourself |
| 1:35–2:00 | Reflect | Week review, Phase 1 retrospective, Month 4 preview, NotebookLM |

## Warm-up (10 min)

1. List five things you would want to see in a demo before believing that a model service is production-ready.
2. Why does a good demo include a failing case?
3. Name the four sections of the ML Test Score and what each tests.

<details>
<summary>Answers</summary>

1. Any five of: the spec and its thresholds written before the model; the gate failing a bad candidate; a reproducible training run with tracked inputs; an integrity-checked artifact; the service answering and rejecting invalid input; a probe-driven rollout and a rollback; an alert firing on drifted data; a known list of limits.
2. A demo that only shows success proves the happy path. Showing the gate rejecting a bad model and the monitor alerting proves the *controls* work, which is the part a reviewer cannot take on trust.
3. **Data** (features and data validation), **Model development** (offline tests, baselines, slices), **Infrastructure** (training reproducibility, serving tests, rollback) and **Monitoring** (staleness, drift, skew, quality). See Day 52.

</details>

## Learn (30 min)

### The 10-minute demo script

A reviewer's attention is the scarce resource. Use this order; the times are a budget.

| Min | Show | Evidence |
| --- | --- | --- |
| 0:00–1:00 | The problem, the decision it supports and the cost of each error | One slide or the top of your design doc |
| 1:00–2:30 | `evals.yaml`: thresholds with reasons, baseline, slices; point at the git history that shows it predates the model | The file and `git log` |
| 2:30–4:00 | Train, track and register; open the MLflow run | Params, metrics, data fingerprint, git SHA |
| 4:00–5:30 | **A bad candidate failing the gate**, then the good one passing | Gate report, exit codes |
| 5:30–7:00 | The service: `/readyz`, a prediction, an invalid request rejected; the same image on Kubernetes, then a bad release rolled back | `curl`, `kubectl rollout` |
| 7:00–8:30 | The supply chain: the attested digest and `gh attestation verify` | Command output |
| 8:30–9:30 | **Drifted traffic** and the monitor alerting | Monitor output |
| 9:30–10:00 | Honest limits: the three things you would fix first | Your rubric's weakest rows |

Record it (any screen recorder). Watching yourself is the fastest way to find the slow parts.

### The rubric

[`rubric.py`](../../../labs/week_12/rubric.py) holds the rubric as data. Nine dimensions, weights summing to 100, each scored 0–3:

| Level | Meaning |
| --- | --- |
| 0 | Absent |
| 1 | Present but manual or undocumented |
| 2 | Works, documented, and reproducible by someone else |
| 3 | Automated, tested, and you can show the evidence |

| Dimension | Weight | Level 3 looks like |
| --- | --- | --- |
| Evals first | 15 | `evals.yaml` written before the model, with a reason for every threshold, a baseline, slices and behavioural tests |
| Data pipeline | 10 | Schema validation in CI, a fixed split, a data fingerprint stored with every run |
| Training and tracking | 10 | One command reproduces the model; params, metrics, fingerprint and git SHA logged; model registered |
| Packaging | 10 | ONNX export with parity test, checksums, model card, no pickle on the serving path |
| Serving | 10 | Typed API, health vs readiness, metrics, bounded request size, load-tested against an SLO |
| Kubernetes deployment | 10 | Probes, requests, non-root read-only container, HPA, PDB, rollout by digest and a tested rollback |
| CI/CD and supply chain | 15 | The gate blocks the build; digest attested; deploy verifies it; smoke test with auto-rollback |
| Monitoring | 10 | Service SLO alerts and label-free model monitors with thresholds from the spec, plus a retraining trigger |
| Design doc and demo | 10 | A design doc someone else could review, a model card, honest limits, and a demo that shows failures |

**To pass:** at least **65** weighted points **and** no zero in *Evals first*, *CI/CD* or *Monitoring*. A model with no gate and no monitor is not shipped, however good the notebook was. The score is `sum(weight × level / 3)`.

### Scoring honestly

The rule: you may claim a level only for what you can **show running**. "I wrote it" is level 1 or 2; "it runs in CI and here is the output" is level 3. The two usual errors are crediting yourself for intent and crediting yourself for a file that exists but never ran. A rubric you inflate gives you nothing.

> **In production:** the equivalent of this rubric is a *production readiness review*. Teams that run them well treat a low score as a to-do list with owners, not as a verdict on the person.

## Build (60 min)

### Step 1: run the reference demo

```bash
uv run python labs/week_12/day_060_demo_day.py
```

About two minutes. It runs the part of the capstone that always works on a laptop: it trains, packages and registers the model; runs the gate; starts the real service on port 18303 in-process; smoke-tests it; replays drifted traffic through the live server; and scores the reference implementation.

```text
Successfully registered model 'build-failure-predictor'.
### Release gate: PASS
| AUC | pass | 0.7140 | >= 0.68 |
| AUC lower bound (95% CI) | pass | [0.6939, 0.7342] | low >= 0.65 |
| beats heuristic baseline | pass | 0.7140 vs 0.5903 | margin >= 0.08 |
| behavioural tests | pass | 10/10 pass | all pass |
| parity vs training pipeline | pass | max |diff| 1.14e-07, agreement 1.0000 | ...
PASS  serving the gated artifact: served da938d221742, expected da938d221742
PASS  rejects invalid input: HTTP 422 (want 422)
monitor status: ALERT  (rows=1500)
  score PSI 0.196, KS p=6e-33
  flag rate 0.468 -> 0.645
```

Note the line "serving the gated artifact": the smoke test asks the running service for the SHA-256 of the model it loaded and compares it with the one the gate approved. That is the single check that ties the demo's pieces together. In this run `log_inputs` was off, so the monitor could judge scores and flag rate but not individual features; the feature-level alerts you saw on Day 59 need it on.

### Step 2: the reference implementation scores itself

```text
reference self-score: {'score': 78.3, 'passed': True, 'blockers': [], 'weakest': ['cicd', 'data', 'serving']}
```

Levels: Evals first 3, Data 2, Training 3, Packaging 3, Serving 2, Kubernetes 2, CI/CD 2, Monitoring 2, Design doc and demo 2. Here is why each is *not* a 3, so you can calibrate your own:

| Dimension | Level | What is missing |
| --- | --- | --- |
| Evals first | 3 | Nothing material, but the repository commits spec and model together; yours should show the spec earlier in history |
| Data | 2 | Validation and fingerprinting work, but there is no data remote or versioning tool in the capstone (Day 18 covered DVC), and incoming production data is not validated beyond the API's input schema |
| Training | 3 | One command, tracked and registered |
| Packaging | 3 | Parity, checksums and card; no pickle on the serving path |
| Serving | 2 | The service was load-tested on Day 47, but the capstone build was only smoke-tested, not re-load-tested against its SLO |
| Kubernetes | 2 | Rollout and rollback were tested on a real cluster; HPA scaling and NetworkPolicy enforcement were not (the bare test cluster had no metrics-server, and the NetworkPolicy was applied but never tested with traffic) |
| CI/CD | 2 | `actionlint` is clean and every command was run locally, but the workflow has never run on GitHub, so the attestation and deploy jobs are unproven |
| Monitoring | 2 | The monitor and alert rules work, but nothing runs the monitor on a schedule or triggers retraining |
| Design doc and demo | 2 | A template and design doc exist; there is no recorded demo |

That is the reference implementation's honest 78.3. A learner who has also run the workflow on GitHub, wired the monitor to a schedule and recorded a demo would reach the low 90s. The scoring code lives in `rubric.score`; you can feed it your levels:

```bash
uv run python -m labs.week_12.rubric my_scores.json
```

### Step 3: the ML Test Score

Re-run Day 52's scorecard on your capstone, with evidence per item. The reference system scores:

```text
{'Data': 2.0, 'Model': 2.5, 'Infrastructure': 4.0, 'Monitoring': 3.0}
final: 2.0 - a first pass at basic productionisation
```

The *final* score is the **minimum** of the four section scores, following Breck et al., because a system is only as production-ready as its weakest area. The reference's Data section (2.0) is the limiting one, which agrees with the rubric's "Data: 2". Use `ml_test_score.cheapest_gains()` to see which items would raise it fastest.

### Step 4: your demo day

1. **Rehearse** the script above, with a timer, using your own capstone.
2. **Record** the demo. Watch it once, cut anything that did not earn its time.
3. **Score** yourself in `ml-lab/capstone/self_assessment.json` (a level per dimension) and run `rubric`. For every level 3 you claim, write the command that shows it.
4. **Pick three gaps** from your weakest rows and write them as issues in your repository with owners (you) and a next step.
5. **Share** it with someone: a colleague, a study group or a post. Ask them one question: "what would you need to see to trust this model?"

If you have not finished the Kubernetes or GitHub parts, score them as 0 or 1 and say so. A demo with an honest "not done" beats one with a hidden gap.

### Extension tasks

1. Have a colleague score your capstone with the rubric, independently, and compare.
2. Write the **model card's "limits" section** as the three things from Step 4's gaps, with the user-visible consequence of each.
3. Run the demo on a clean checkout (fresh clone, fresh venv) to catch hidden state.

## Reflect (15 min)

### Week 12 review

| Day | What you built | Key idea |
| --- | --- | --- |
| 56 | The design doc and `evals.yaml` | Write the evals before the model, so that "good" is not defined by the result |
| 57 | Validated data, a reproducible training run, tracking | A data fingerprint and a fixed seed make a result repeatable |
| 58 | An ONNX bundle, a hardened container and Kubernetes manifests | Rollouts need probes, `maxUnavailable: 0` and a tested rollback |
| 59 | CI/CD with a gate, attestation and monitoring | The pipeline's dependency graph *is* the control |
| 60 | A demo and an honest score | Controls you can show running are the only ones that count |

### Check your understanding

1. Why does the rubric force a non-zero score on Evals first, CI/CD and Monitoring?
2. Your service scores 3 on Serving and 0 on Monitoring. Is it ready? What do you do first?
3. Why is the ML Test Score's final value the minimum of its sections rather than the average?
4. In the reference run the smoke test compares the served model's checksum with the gated one. What failure does that catch?

<details>
<summary>Answers</summary>

1. They are the three controls that stop a bad model getting out and tell you when a good one has gone bad. Without them, other quality is accidental: you would not know if the model failed.
2. No: a well-served model nobody watches degrades silently. Add the label-free monitors from Day 59 (score PSI, flag rate) and an alert route before anything else.
3. Weakness is not averaged away: a system with excellent serving and no drift detection is exposed to the drift. The minimum names the area to fix.
4. A deploy that is healthy but running the wrong artifact: a stale image tag, a cached layer or a bundle swapped after the gate. Health checks would pass; the checksum comparison would not.

</details>

### Phase 1 retrospective (journal)

In `ml-lab/journal/day-060.md`, write 15 minutes without editing:

- **Phase 1 in your words:** what changed in how you think about "a model in production" since Day 1?
- **Which Kubernetes instinct transferred directly, and which one misled you?** (For example, rolling updates and probes transferred; "the artifact is the code" did not.)
- **The one failure you did not see coming** across Months 1–3, and the control that would have caught it.
- **Weakest rubric rows** and the first concrete action for each.
- **Confidence (1–5)** in: evaluation statistics, packaging, serving, CI/CD for ML, monitoring. Compare with your Month 1 ratings.

### Study with NotebookLM

Create a **Phase 1 review** notebook:

- your journal entries for Days 41–60 and your design doc,
- [`rubric.py`](../../../labs/week_12/rubric.py) and your self-assessment file (upload the files),
- [Breck et al., "The ML Test Score" (2017)](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) (as a URL).

Prompts to run:

1. "From my journal entries, summarise what I understand well and what I keep getting wrong across Phase 1, and give me one remediation per item."
2. "Quiz me with fifteen questions that span training, packaging, serving, evaluation and monitoring. Weight toward my weakest topics."
3. "Review my design doc as a sceptical staff engineer would. What would you ask me in a production readiness review?"

### What's next: Month 4 preview

Phase 1 taught you to ship a model. **Phase 2 (Months 4–6)** is about language models, which raise the same questions at larger scale. Month 4, *Transformers and language models from the inside*, builds the pieces rather than calling them:

- **Week 13 — Text as data (Days 61–65).** Tokenisation, including building a byte-pair encoding tokenizer; language modelling as next-token prediction; attention from scratch and the transformer block.
- **Week 14 — Build and train a small GPT (Days 66–70).** Implement, train and sample from your own GPT, then track it in MLflow and publish it to the Hugging Face Hub.
- **Weeks 15–16 (Days 71–80).** The modern LLM ecosystem and inference mechanics, then embeddings and retrieval-augmented generation (RAG), ending in a Month 4 capstone: a tiny GPT plus a RAG demo with evals.

The Month 3 machinery carries over: an eval spec before the model, a gate in CI, a tracked, reproducible run and a monitored service. To prepare, keep your capstone repository green.

## Stretch goals (optional)

- Publish your demo and design doc (without secrets or proprietary data) and ask for a review from someone outside this course.
- Run a **pre-mortem** (Day 56) on your system one more time, now that it exists: what are the three most likely ways it fails in the first month?
- Close the highest-weight gap in your rubric (CI/CD and Evals first weigh 15 each) and re-score.

## Further reading

- [Breck et al., "The ML Test Score" (2017)](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/).
- [Sculley et al., "Hidden Technical Debt in Machine Learning Systems" (NeurIPS 2015)](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html).
- [Google SRE Book: Reliable Product Launches at Scale](https://sre.google/sre-book/reliable-product-launches/).

## New terms

**Production readiness review**, **demo day**, **weighted rubric**, **ML Test Score**
