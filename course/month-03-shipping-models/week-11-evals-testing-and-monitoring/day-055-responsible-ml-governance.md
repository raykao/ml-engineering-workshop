# Day 55 — Responsible ML: fairness, explainability (SHAP), governance + week review

> **Month 3 · Week 11 · Session 55 of 120** · ~2 hours
> **Prerequisites:** Day 51 (slices, intervals, calibration), Day 52 (behavioural tests), Day 54 (the promotion gate)
> **You will leave with:** group fairness metrics with confidence intervals, an honest look at what "removing the sensitive feature" does and does not do, a per-group-threshold mitigation with its costs, verified SHAP explanations, a governance record template and a completed Week 11 review.

## Learning objectives

- **Compute** group fairness metrics (demographic parity, equal opportunity, equalised odds, disparate impact) and **explain** why they conflict.
- **Show** that removing a sensitive column ("fairness through unawareness") does not remove the disparity when proxies exist.
- **Apply** a post-processing mitigation (per-group thresholds), and **state** its costs and limits.
- **Compute and read** SHAP values for a linear and a tree model, including what they cannot tell you.
- **Fill in** a governance record for a model, and **review** Week 11.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:45 | Learn | Fairness criteria, proxies, mitigation, SHAP, governance |
| 0:45–1:25 | Build | Run the lab; interpret the gaps, thresholds and explanations |
| 1:25–1:45 | Build | Week 11 review: governance record + review checklist |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. On Day 51 a slice (python builds) had AUC 0.64 against 0.71 overall. Name one *reason* and one *action*.
2. What is calibration, and why can a model be calibrated and still have different error rates for two groups?
3. In Kubernetes RBAC: who approves a change to a production role binding, and where is the record kept? Which parts of that process would you want for a model that decides who gets human review?

<details>
<summary>Answers</summary>

1. Reasons: the slice may behave genuinely differently from the rest (a feature that matters there is missing), or it is small and noisy; action: collect more data, add a feature, or set a slice-specific gate.
2. A calibrated model's score of 0.3 means a 30% chance, for every group. If the groups have different base rates, equal calibration forces unequal error rates (today's lab shows it).
3. A named approver, a pull-request history and an audit log. For a model: a named owner, a reviewer independent of the builders, a change log tied to evidence, a rollback path. That is the governance record.

</details>

## Learn (35 min)

### Why a CI-failure model has a fairness section at all

The model in this course predicts whether a CI run will fail. It affects *people* only mildly (their builds get extra checks). But the fairness toolkit is general, and a CI model with a person-related feature is a safe place to practise it before you meet a model that decides credit, hiring or medical review. The "protected attribute" in this lab is a **stand-in**: **newcomers** are authors with under 90 days of tenure (16.8% of the test rows). This is not a legally protected attribute; it plays the role of one so that you can run the same analysis.

### Group fairness metrics

Let Ŷ be the model's decision (flag the run), Y the true outcome and G the group. The common criteria are:

| Criterion | Requires | In words |
| --- | --- | --- |
| **Demographic parity** | P(Ŷ=1 \| G=a) = P(Ŷ=1 \| G=b) | Equal selection rates |
| **Equal opportunity** | P(Ŷ=1 \| Y=1, G) equal: equal true-positive rates | Equal chance of catching a real failure |
| **Equalised odds** | Equal TPR *and* equal false-positive rate | Equal error rates of both kinds |
| **Predictive parity / calibration** | P(Y=1 \| Ŷ, G) equal | A given score means the same thing in every group |
| **Disparate impact ratio** | Ratio of selection rates (lower over higher) | The US "four-fifths rule" screens ratios below 0.8 |

The **four-fifths rule** is a US employment-law screening heuristic: a selection rate for a group below 80% of the highest group's rate is treated as evidence of adverse impact. It is a *red flag*, not a legal conclusion and not a fairness definition.

These criteria **conflict**. When base rates differ between groups, a well-calibrated imperfect classifier *cannot* also equalise error rates (Kleinberg, Mullainathan and Raghavan, 2016; Chouldechova, 2017). Choosing a criterion is a value judgement about which error matters most to whom. It is not a technical optimisation, and you should record the choice and the reason.

### Unawareness is not fairness

The obvious fix, "just don't use the sensitive attribute", rarely works, because other features **proxy** for it. The lab tests this directly with the next section's numbers; the concept is that a model can reconstruct the group from correlated inputs and reproduce the disparity. A different, important point: sometimes the attribute is genuinely *predictive* (here, newcomers fail more, with base rates of 0.278 vs 0.209), and then the disparity in selection rates is partly *the model faithfully reporting a real difference in outcomes*. Whether that is acceptable depends on what the decision does to people, which is exactly why this is governance and not only statistics.

### Mitigation options

Three families, by where they intervene: **pre-processing** (reweigh or resample the training data), **in-processing** (add a fairness constraint to the objective) and **post-processing** (adjust decisions after training, for example per-group thresholds). Post-processing is the easiest to bolt on and audit, which is why the lab demonstrates it, but it requires the group at decision time and treats groups differently by design: that may be unlawful or inappropriate in some contexts (employment, credit) and fine in others. Libraries such as **Fairlearn** implement all three families if you need more than this lab.

### Explainability and SHAP

An **explanation** says *why* a model produced an output. **SHAP** (SHapley Additive exPlanations; Lundberg and Lee, 2017) assigns each feature a contribution to one prediction, derived from **Shapley values** in cooperative game theory: average the feature's marginal contribution over all orders in which features could be added. Its key property is **additivity**: base value + sum of the contributions = the model's output (here, in log-odds). Efficient algorithms exist for linear models (the "linear explainer") and trees ("TreeSHAP"); the generic kernel explainer is slow and approximate.

What SHAP is and is not:

- It explains the **model**, not the world. A large contribution means "the model leans on this feature", not "changing this feature will change the outcome".
- Contributions depend on a **background dataset** (the baseline the "absent" feature is compared with), so choose it deliberately; the lab uses a 100-row sample.
- With **correlated features** the credit is divided between them in a way that depends on the model, not on any real hierarchy.
- Global importance is the mean |SHAP| over many rows; local explanations explain one prediction. For a regulated decision, check whether your explanations are legally *adequate*, and do not assume that SHAP is.

### Governance

**Governance** is the set of roles, records and checkpoints that make a model's life auditable: who owns it, what it is for, what evidence supported shipping it, what changed, and how to turn it off. For an engineer it translates into a few concrete artefacts: a **model card** (a short, standard description of a model's intended use, data, evaluation and limits; Mitchell et al., 2019; Day 45 produced one), a **risk register**, an approval trail, and a change log. [`governance_template.md`](../../../labs/week_11/governance_template.md) bundles these into one record you can adapt.

Frameworks you will meet, and what they are (check the current text before relying on any of this):

- The **NIST AI Risk Management Framework 1.0** (January 2023) is voluntary guidance organised around four functions: Govern, Map, Measure and Manage.
- The **EU AI Act** (Regulation (EU) 2024/1689) is a risk-based regulation with tiers for unacceptable, high, limited and minimal risk; its obligations phase in over several years, and application dates and details have been subject to ongoing proposals, so confirm the current timeline for your use case.
- **ISO/IEC 42001** is a management-system standard for organisations that develop or use AI.

None of them is a checklist you finish in an afternoon, and none replaces legal advice, but the engineering content (documented intended use, data governance, evaluation, logging, human oversight, monitoring) is the same set of artefacts you have been producing all month.

## Build (60 min)

### Step 1: run the lab

```bash
uv run python labs/week_11/day_055_responsible_ml.py
```

(A minute or two; SHAP on the gradient-boosting model dominates.) The fairness code is in [`fairness.py`](../../../labs/week_11/fairness.py).

### Step 2: measure the gaps

At the shipping threshold of 0.2, on 4,000 test rows (3,330 established authors, 670 newcomers; base rate 0.209 vs 0.278):

| Group | Selection rate | TPR (recall) | FPR | Precision |
| --- | --- | --- | --- | --- |
| established | 0.425 | 0.654 | 0.365 | 0.321 |
| newcomer | 0.678 | 0.866 | 0.605 | 0.355 |

Gaps (newcomer minus established), with bootstrap 95% intervals:

| Metric | Logistic regression | Gradient boosting |
| --- | --- | --- |
| Demographic parity difference | +0.252 [+0.210, +0.293] | +0.311 |
| TPR gap (equal opportunity) | +0.212 [+0.147, +0.273] | +0.241 |
| FPR gap | +0.241 [+0.191, +0.287] | +0.310 |
| Equalised odds difference (larger of TPR and FPR gaps) | +0.241 [+0.203, +0.292] | +0.310 |
| Disparate impact ratio | 0.628 [0.588, 0.674] | 0.570 |

The intervals are far from zero and the disparate impact ratio is far below 0.8. Newcomers are flagged much more often: they have a higher base rate, so a good model flags them more, **and** they get more false alarms (FPR 0.605 against 0.365). Both groups' runs are treated to a lot of unneeded extra scrutiny but one group much more. The gradient-boosting model, the "better" model on some benchmarks, is *less* fair here, a reminder that fairness is a separate axis from accuracy.

**Calibration by group** shows why you cannot have it all:

| Group | Mean score | Actual failure rate | ECE |
| --- | --- | --- | --- |
| established | 0.211 | 0.209 | 0.012 |
| newcomer | 0.285 | 0.278 | 0.016 |

The model is well calibrated in both groups. A score of 0.3 means about 30% for everyone, *and still* the error rates differ. That is the impossibility result in your own data.

### Step 3: unawareness and proxies

Tenure correlates −0.218 (Spearman) with `author_recent_failures`: newcomers have fewer recent failures *recorded* simply because they have been around for less time. Dropping features:

| Model | AUC | Selection (established / newcomer) | TPR (established / newcomer) |
| --- | --- | --- | --- |
| All features | 0.7140 | 0.425 / 0.678 | 0.654 / 0.866 |
| Without `author_tenure_days` | 0.7120 | 0.440 / 0.619 | 0.671 / 0.823 |
| Without tenure **and** recent failures | 0.6957 | 0.488 / 0.470 | 0.705 / 0.704 |

Removing tenure alone barely changes anything (the gap narrows from 0.678 vs 0.425 to 0.619 vs 0.440, because the proxies carry the rest). Removing the proxy too nearly equalises the groups, at a price of 0.018 AUC. And that price is not only a statistical loss: recent failures is a legitimate signal about risk, so you also threw away real information. This is the typical shape of the trade-off: *removing the information that creates the disparity also removes information the model needs*.

### Step 4: a post-processing mitigation

Choose per-group thresholds that equalise the true-positive rate at the overall level of 0.698 (equal opportunity). The lab finds thresholds of 0.183 for established authors and 0.259 for newcomers:

| | Selection rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- |
| established, single threshold | 0.425 | 0.654 | 0.365 | 0.321 |
| newcomer, single threshold | 0.678 | 0.866 | 0.605 | 0.355 |
| established, per-group | 0.477 | 0.700 | 0.419 | 0.306 |
| newcomer, per-group | 0.470 | 0.699 | 0.382 | 0.413 |

Both groups now have TPR ≈ 0.70, and the selection rates almost coincide (0.477 and 0.470) as a by-product. The cost: established authors are flagged more (and their precision drops from 0.321 to 0.306), newcomers fewer (precision rises from 0.355 to 0.413). Overall precision moves from 0.329 to 0.324 and overall selection from 0.468 to 0.476: almost no aggregate cost for a large reduction in disparity. That is a good outcome, and it is **not free** to defend: you are applying different thresholds to different people. For a CI model that is a policy choice; for a lending model it may be unlawful. Whether it is acceptable is a governance question, and the lab's numbers give you the evidence for that conversation, not the answer.

### Step 5: SHAP, verified

Two additivity checks. For the logistic regression (linear explainer) and the gradient-boosting model (tree explainer), the maximum of |sum of SHAP values + base value − model log-odds| over the test rows is about 9e-16 and 4e-15. That is floating-point error, so the explanations are *exactly* additive. Always run such a check when you adopt an explainer: it catches a wrong output space (probability vs log-odds) immediately.

**Global importance** (mean |SHAP|, log-odds):

| Feature | Logistic regression | Gradient boosting |
| --- | --- | --- |
| `log_churn` | 0.271 | 0.258 |
| `dependency_update` | 0.216 | 0.153 |
| `author_recent_failures` | 0.211 | 0.164 |
| `tests_changed` | 0.204 | 0.126 |
| `off_hours` | 0.120 | 0.063 |
| `author_tenure_days` | 0.095 | 0.120 |

The two models agree on the shape of the ranking (Spearman 0.823) but not the details. `author_tenure_days` has more weight in the tree model, which is consistent with its larger fairness gap in Step 2 (though this lab does not prove the cause).

**Local explanation.** For the highest-risk test run (score 0.968, base log-odds −1.33), the largest contributions are `log_churn` (+0.99), `big_change_no_tests` (+0.92), `windows_jvm_or_rust` (+0.58) and `dependency_update` (+0.51) — the model's reasoning is legible and agrees with the generator's true effects.

**Correlated features share credit.** `lines_added` receives 0.018 and `log_churn` (a transformation that contains it) receives 0.271 in the logistic regression. If someone reads the first number as "lines added barely matter" they are wrong: the model has spread the credit across inputs that carry the same information.

> **Where it breaks:** explanations can create false confidence. SHAP says what the model used, not whether it should have, and an explanation of a biased model is still an explanation of a biased model. Treat them as a debugging and communication tool, and verify against behaviour tests (Day 52).

### Step 6: the week review

1. Copy `governance_template.md` to `ml-lab/governance/ci-failure-predictor.md` and fill in sections 1–7 for the champion model. Where you have no evidence, write "none yet" so the gaps are visible. Link to the outputs from Days 51–54.
2. Review Week 11 against the five questions below, and note which one you could not answer without looking.

| Day | Question | Where to check |
| --- | --- | --- |
| 51 | Why can the "better" model on a 200-row test set be the worse model? | Intervals and the winner-flip table |
| 52 | What does the ML Test Score's minimum rule penalise? | The 2.0 vs 11.5 comparison |
| 53 | Which kind of drift is invisible to input monitoring? | The concept-drift counter-example |
| 54 | What must be true before an automated retrain is promoted? | The gate conditions |
| 55 | Why can a calibrated model still have unequal error rates? | The calibration-by-group table |

3. List every command from this week that you ran, and what you would change before you could trust it in a real incident.

> **Not executed in the reference run:** a real fairness audit. The group is a stand-in, the data is synthetic and the generator's base-rate difference is deliberate. No conclusion here transfers to a real system.

### Extension tasks

1. Compute equal-opportunity thresholds for a *calibration-preserving* alternative (separate isotonic calibration per group) and compare which criteria hold.
2. Plot a SHAP summary plot (`shap.summary_plot`) for the logistic regression and the tree model side by side; where do they disagree on a *single* run?
3. Add a fairness test to the Day 54 gate: the equalised-odds difference must not grow by more than 0.02 compared with the champion. Run it on the Day 54 challenger.

## Reflect (15 min)

### Check your understanding

1. A model has a disparate impact ratio of 0.63. Does that prove it is unfair?
2. Why does removing `author_tenure_days` not remove the gap?
3. Per-group thresholds equalised the TPR. Why can this be both good engineering and a legal problem?
4. SHAP values for a row sum (with the base value) to the model's log-odds. What does that guarantee, and what does it not?
5. Which Day 51–54 artefacts would you attach to a governance record as evidence?

<details>
<summary>Answers</summary>

1. No. It is a screening red flag: the ratio mixes a real base-rate difference with the model's behaviour, and different criteria give different verdicts. It tells you to look, measure error rates and decide on purpose.
2. Other features proxy for tenure (recent failures here), so the model reconstructs the information. Removing the proxy as well closes the gap but costs accuracy and real signal.
3. It is easy to implement and audit and it reaches the chosen criterion cheaply, but it treats groups differently by design, and some jurisdictions or domains prohibit explicit group-based treatment. Check with legal counsel.
4. It guarantees the explanation accounts for the whole output in the model's own terms. It does not guarantee causality, that correlated features are credited sensibly, that the background data is appropriate or that the explanation is adequate for a regulator.
5. Slice report and intervals (51), pandera schema and behavioural suite results and ML Test Score (52), drift table and monitoring thresholds (53), the gate decision JSON and alias history (54).

</details>

### Journal prompt

In `ml-lab/journal/day-055.md`: *"For the model I would most want to ship, who could it harm if it were wrong in a systematic way, and which of today's metrics would show it first?"* Add your Week 11 review notes: one thing you now do differently, one thing you still cannot do.

### Study with NotebookLM

Add to your Week 11 notebook:

- this session file and `governance_template.md`,
- [`fairness.py`](../../../labs/week_11/fairness.py) and [`day_055_responsible_ml.py`](../../../labs/week_11/day_055_responsible_ml.py) (upload the files),
- the [SHAP documentation](https://shap.readthedocs.io/), the [NIST AI RMF page](https://www.nist.gov/itl/ai-risk-management-framework) and Kleinberg et al., [*Inherent Trade-Offs in the Fair Determination of Risk Scores*](https://arxiv.org/abs/1609.05807) (as URLs).

Prompts to run:

1. "Explain the impossibility theorem for calibration and equal error rates using a simple numeric example."
2. "What are the limitations of SHAP and when should I prefer an inherently interpretable model?"
3. "Map the sections of my governance record to the four NIST AI RMF functions."

## Stretch goals (optional)

- Install Fairlearn in a scratch environment and reproduce the per-group threshold result with its `ThresholdOptimizer`. Compare the code.
- Read Mitchell et al., *Model Cards for Model Reporting*, and add the missing items to the Day 45 card.
- Explore **counterfactual explanations**: for a flagged run, find the smallest change that would unflag it. Which changes are actionable for a developer?

## Further reading

- Hardt, M., Price, E., Srebro, N. (2016). [*Equality of Opportunity in Supervised Learning.*](https://arxiv.org/abs/1610.02413) NeurIPS.
- Kleinberg, J., Mullainathan, S., Raghavan, M. (2016). [*Inherent Trade-Offs in the Fair Determination of Risk Scores.*](https://arxiv.org/abs/1609.05807)
- Chouldechova, A. (2017). [*Fair prediction with disparate impact.*](https://arxiv.org/abs/1703.00056) Big Data.
- Lundberg, S., Lee, S.-I. (2017). [*A Unified Approach to Interpreting Model Predictions.*](https://arxiv.org/abs/1705.07874) NeurIPS.
- Mitchell, M. et al. (2019). [*Model Cards for Model Reporting.*](https://arxiv.org/abs/1810.03993) FAccT.
- [Fairlearn documentation](https://fairlearn.org/).
- [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework).
- [EU AI Act, Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj).

## New terms

**Demographic parity**, **equal opportunity**, **equalised odds**, **disparate impact**, four-fifths rule, **proxy variable**, fairness through unawareness, **post-processing mitigation**, **Shapley value**, **SHAP**, **additivity**, background dataset, **model governance**, **risk register**
