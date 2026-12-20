# Model governance record — template

Copy this file next to your model (for example `docs/governance/<model-name>.md`), fill it in, review it with the people named in section 9 and keep it under version control. Update it whenever the champion model changes: the change log in section 10 is part of the record.

This is an engineering checklist, not legal advice. Where it mentions regulations or frameworks, confirm current requirements with your organisation's legal and compliance teams.

## 1. Identity

| Field | Value |
| --- | --- |
| Model name and registry URI | e.g. `models:/ci-failure-predictor@champion` |
| Current version and training run | |
| Owner (team and an on-call contact) | |
| Risk tier (your organisation's scheme) | |
| Date of last review | |

## 2. Intended use

- **Decision supported:** what decision does the output feed, and who or what acts on it?
- **Intended users:**
- **Out of scope** (uses that are *not* supported, written explicitly):
- **Human oversight:** can a person see, question and override the output? How quickly?
- **Fallback** when the model is unavailable or disabled:

## 3. Data

- **Sources and provenance:** where each input comes from, who owns it, how it is collected.
- **Consent, licensing and privacy basis:** what permits this use? Personal data present (including proxies such as tenure, location, device)?
- **Sensitive and protected attributes:** which exist in the data, which are *used* as features, which are used only for evaluation?
- **Known gaps and biases in the data:** who or what is under-represented?
- **Schema and validation:** link to the schema (`labs/week_11/validation.py` style) and the CI job that enforces it.
- **Retention and deletion:**

## 4. Model and training

- **Approach and why:** the model family, the baseline it must beat, the rejected alternatives.
- **Training data window and split strategy** (time-ordered? leakage checked?):
- **Reproducibility:** code revision, data version, seeds, lockfile, container digest.
- **Artefact format and integrity:** safe serialisation (safetensors, skops or ONNX, not pickle), signature or attestation.

## 5. Evaluation

| Check | Result | Link to evidence |
| --- | --- | --- |
| Headline metric with a 95% interval on a held-out time-ordered set | | |
| Calibration (Brier score, ECE) | | |
| Slice metrics with sizes and intervals (list the slices and why) | | |
| Golden set / regression set version and result | | |
| Behavioural tests (MFT, invariance, directional) | | |
| ML Test Score (four section scores and the final minimum) | | |
| Comparison with the previous champion (paired test) | | |

## 6. Fairness and explainability

- **Groups examined** (and why these groups; and which relevant groups could not be examined because the attribute is not collected):
- **Metrics used and the reason for choosing them** (demographic parity, equal opportunity, equalised odds, calibration by group). State which criterion you chose, since they cannot all hold together when base rates differ.
- **Measured gaps with intervals:**
- **Mitigation chosen** (none, feature removal, per-group thresholds, reweighting) and its cost in overall accuracy or precision. Record whether group-specific treatment is lawful and appropriate in your context.
- **Explanations available:** global (feature importance), local (per-prediction), and who can request them. Note that attribution values describe the *model*, not causal effects in the world.

## 7. Operation and monitoring

- **Service level objectives:** latency, availability, quality.
- **Monitored signals:** input drift, prediction drift, delayed-label quality, data validation failures. For each: the metric name, threshold, the alert route.
- **Retraining policy:** triggers, guards, who approves promotion.
- **Rollback:** the exact command or alias move, and the date it was last rehearsed.
- **Incident response:** who can disable the model, what happens to decisions in the meantime, how affected decisions are identified and reviewed afterwards.
- **Prediction logging:** what is stored, for how long, who can access it, how it is redacted.

## 8. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation | Owner |
| --- | --- | --- | --- | --- |
| Wrong predictions for a slice go unnoticed | | | | |
| Feedback loop: the model's decisions change future training data | | | | |
| Data drift or concept drift degrades quality | | | | |
| Training data poisoning or tampered artefact | | | | |
| Misuse outside the intended use | | | | |
| Over-reliance by humans on the output | | | | |

## 9. Approvals

| Role | Name | Decision | Date |
| --- | --- | --- | --- |
| Model owner | | | |
| Reviewer independent of the builders | | | |
| Security / privacy | | | |
| Business or product owner | | | |

## 10. Change log

| Date | Version | What changed and why | Evidence link | Approved by |
| --- | --- | --- | --- | --- |

## 11. Retirement

- **Criteria** for retiring the model (replaced, no longer needed, unfixable quality, regulatory change):
- **Procedure:** disable serving, archive artefacts and records, notify consumers, delete data as required.

## Appendix: where this maps to external frameworks

Use this only as a cross-reference; the frameworks are broader than this document.

| Framework | Relevant part | Sections of this template |
| --- | --- | --- |
| NIST AI Risk Management Framework 1.0 (January 2023) | Four functions: Govern, Map, Measure, Manage | Govern: 1, 9, 10, 11. Map: 2, 3, 8. Measure: 5, 6. Manage: 7, 8 |
| EU AI Act (Regulation (EU) 2024/1689) | A risk-based regime (unacceptable, high, limited and minimal risk) with obligations phased in over several years; high-risk systems have requirements on data governance, documentation, logging, human oversight, accuracy and robustness | 2, 3, 5, 7. Check the current application dates and your system's classification |
| ISO/IEC 42001:2023 | A management-system standard for organisations developing or using AI | The whole document is evidence for a management system, not a substitute for one |
| Model cards (Mitchell et al., 2019) and datasheets for datasets (Gebru et al.) | Documentation practice for models and data | 2–6 |
