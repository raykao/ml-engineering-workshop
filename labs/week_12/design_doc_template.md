# Capstone design doc: <project name>

> Fill this in **before** you train anything. Sections 1–4 are the evals-first part. If you cannot
> write section 3 you do not yet understand the problem well enough to build a model for it.
> Reviewers: comment on the thresholds, not on the model choice.

- **Author / date / status:** …
- **Model(s) used:** (the CI-failure predictor from Month 1, your Month 2 model, or your own problem)

## 1. Problem and decision

- **Who uses the prediction, and what do they do differently because of it?** (One sentence. If
  nothing changes, stop.)
- **What does a wrong answer cost?** False positive: … False negative: …
- **Why ML at all?** What is the non-ML baseline (a rule, a heuristic, a lookup)?

## 2. Data

| Item | Answer |
| --- | --- |
| Source and owner | |
| Unit of prediction (one row is…) | |
| Label: definition, how late it arrives, how noisy it is | |
| Leakage risks (features unavailable at prediction time) | |
| Split strategy (random / time / group) and why | |
| Known biases or missing populations | |

## 3. Evals (written first)

| Eval | Threshold | Why this number |
| --- | --- | --- |
| Baseline to beat (and its score) | | |
| Headline metric | | |
| Lower bound of the 95 % confidence interval | | |
| Metric at the decision threshold (precision / recall) | | |
| Slices to report, minimum rows per slice, allowed gap | | |
| Behavioural tests (invariance, directional, minimum functionality) | | |
| Export parity (max absolute difference, label agreement) | | |
| Non-inferiority margin vs the champion | | |
| Latency and artifact size budgets | | |

**Rule:** every threshold has a reason that is not "that's what the model got".

## 4. Success and failure in production

- **Service SLOs** (availability, p95 latency, window): …
- **Label-free monitors** (score distribution, flag rate, feature drift) and alert thresholds: …
- **Delayed-label monitors** (how you compute quality once labels arrive): …
- **Retraining trigger** (schedule, drift, quality) and who approves promotion: …
- **Rollback**: what you roll back to, how long it takes, who decides.

## 5. Architecture

Draw one diagram: data → train → track → package → gate → build/attest → deploy → monitor.
For each box name the tool, the artifact it produces, and the check that stops it.

## 6. Risks, non-goals and open questions

- Top three risks and their mitigations:
- Explicit non-goals:
- Open questions for the reviewer:

## 7. Plan

| Day | Deliverable | Done when |
| --- | --- | --- |
| 57 | Data validation, training, tracking | one command reproduces the run |
| 58 | ONNX, container, Kubernetes manifests | parity passes; pods Ready |
| 59 | CI/CD with gate, attestation, monitoring | a bad model is blocked |
| 60 | Demo and self-assessment | rubric scored with evidence |
