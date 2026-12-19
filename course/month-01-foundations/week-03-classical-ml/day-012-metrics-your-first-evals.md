# Day 12 — Metrics: your first evals

> **Month 1 · Week 3 · Session 12 of 120** · ~2 hours
> **Prerequisites:** Day 11 (the honest logistic regression, the three-way split, baselines), Day 9 (bootstrap confidence intervals)
> **You will leave with:** a reusable `evaluate()` function that produces a metrics dictionary, diagnostic plots and a Markdown eval report, plus an operating threshold chosen from a cost model

## Learning objectives

- **Explain** what each cell of a confusion matrix means for the Build Failure Predictor, and why accuracy misleads on imbalanced data.
- **Compute and interpret** precision, recall, F1, ROC-AUC (area under the receiver operating characteristic curve), average precision, log loss and the Brier score, and say which question each one answers.
- **Diagnose** miscalibrated probabilities with a reliability diagram.
- **Choose** a decision threshold by minimising expected cost under an explicit cost model.
- **Report** metrics with bootstrap confidence intervals in a Markdown eval report.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 11 |
| 0:10–0:50 | Learn | Evals as tests; confusion matrix; threshold metrics; ranking metrics; probability metrics and calibration; cost-based thresholds; uncertainty |
| 0:50–1:45 | Build | `evaluate()`, a cost curve, a chosen threshold and an eval report for the Day 11 model |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Why do we keep three splits (train, validation, test) instead of two?
2. Your colleague's model scores 0.99 ROC-AUC on CI (continuous integration) failure prediction. What are the first two things you check?
3. The majority-class baseline scored 77.8% accuracy on Day 11. What did its ROC-AUC tell you that accuracy didn't?
4. How does putting a scaler inside a `Pipeline` prevent preprocessing leakage?

<details>
<summary>Answers</summary>

1. Validation absorbs all the decisions you make (features, model, settings, threshold), so it becomes optimistic. The test set is used once, at the end, for an unbiased estimate.
2. Run a single-feature screen (does one column predict the label almost perfectly?) and ask, for each feature, whether it exists with that value at prediction time. Also check for row overlap between splits.
3. Its ROC-AUC was 0.5: it ranks failing and passing runs no better than a coin, because it gives every run the same score. Its 77.8% accuracy just reflects the 77.8% of runs that pass.
4. `Pipeline.fit` fits the scaler on the training rows only. At validation or test time the pipeline only calls `transform`, applying the training mean and standard deviation. No statistic is ever computed from evaluation data.

</details>

## Learn (40 min)

### 1. Evals are the tests of machine learning

In software, a test asserts an exact behaviour: `add(2, 2) == 4`. A model has no exact behaviour to assert. It will be wrong on some inputs *by design*. So instead of asserting, you **measure**: run the model on held-out data with known labels and summarise how often, and how badly, it's wrong. That measurement is an **evaluation**, or **eval**. Evals play the role tests play in software: they define "working", they catch regressions, and from Day 19 they gate merges in CI.

> **Infra analogy.** An eval is closer to a load test or a service-level objective (SLO) than to a unit test. You don't assert that every request is fast; you assert that the p99 latency over a representative workload is under a target. **Where it breaks:** a load test's workload is synthetic and you control it. An eval's dataset is a *sample* of reality, so every metric has sampling error. Two models whose ROC-AUC differs by 0.005 may be indistinguishable. Hence §8: report uncertainty.

There is no single best metric. Each answers a different question. The skill is matching the metric to the decision the model supports.

### 2. The confusion matrix

Once you pick a **decision threshold** $t$ (flag a run if $\hat{p} \ge t$), every run lands in one of four cells:

| | **Predicted: fail (flagged)** | **Predicted: pass (not flagged)** |
| --- | --- | --- |
| **Actually failed** | **True positive (TP):** risky run routed to the full matrix, and it did fail. Caught early. | **False negative (FN):** we let it through and it failed. A developer finds out the slow way. |
| **Actually passed** | **False positive (FP):** we spent a bigger runner and a reviewer's attention on a run that was fine. | **True negative (TN):** normal path, passed. No cost. |

This 2×2 table is the **confusion matrix**. Every threshold-dependent metric is a ratio of its cells. Change the threshold and the counts move: lower $t$ flags more runs, turning FNs into TPs but also TNs into FPs.

### 3. Accuracy, and why it lies

**Accuracy** is the fraction of correct predictions:

$$\text{accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

On Day 11 the "always pass" model scored 77.8%, and your logistic regression at the default 0.5 threshold scored 77.9%. Both numbers mostly measure the **base rate** (the fraction of positives, also called **prevalence**): 22% of runs fail, so saying "pass" to everything is right 78% of the time. When classes are imbalanced, accuracy rewards ignoring the minority class, which is exactly the class you care about. Treat it as a sanity check, never as the headline.

### 4. Precision, recall and F1

Two ratios answer the questions that matter operationally:

$$\text{precision} = \frac{TP}{TP + FP} \qquad \text{recall} = \frac{TP}{TP + FN}$$

- **Precision**: of the runs we flagged, what fraction actually failed? Low precision means wasted runner minutes and reviewers who start ignoring the pings.
- **Recall** (also **true positive rate (TPR)** or sensitivity): of the runs that failed, what fraction did we flag? Low recall means the system rarely helps.

> **Infra analogy.** You already tune this trade-off for alerting. Precision is "what fraction of pages were real incidents?" and recall is "what fraction of incidents paged someone?" Lower the alert threshold and you catch more incidents but page more often for nothing. Pager fatigue is a precision problem.

The **F1 score** is the harmonic mean of the two, $F_1 = 2 \cdot \frac{\text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}$. The harmonic mean is dragged down by whichever is smaller, so you can't get a good F1 by maxing one and ignoring the other. F1 is a handy single number, but it implicitly weighs FPs and FNs as roughly equally bad, which is rarely true. Section 7 replaces it with something better.

### 5. Ranking metrics: ROC and PR curves

Threshold-dependent metrics describe one operating point. Ranking metrics describe the model across *all* thresholds, which is useful before you've chosen one.

**The ROC curve.** Sweep the threshold from 1 down to 0, and at each value plot the **false positive rate (FPR)**, $\frac{FP}{FP + TN}$ (the fraction of passing runs we wrongly flag), against the true positive rate (recall). A useless model traces the diagonal. A perfect one goes straight up to (0, 1). **ROC-AUC** (Area Under the Receiver Operating Characteristic curve) is the area under that curve, and it equals the probability that a random failing run scores higher than a random passing run. It's insensitive to the base rate, which is both a strength (comparable across datasets) and a weakness (it can look good while precision is poor).

**The precision–recall (PR) curve.** Plot precision against recall across thresholds. Its summary is **average precision (AP)**, the area under the PR curve (also called **PR-AUC**). Crucially, the *no-skill* level for AP is the base rate (0.22 here), not 0.5. When positives are rare, PR curves show differences that ROC curves hide, because FPR's denominator is the huge pool of negatives. Saito and Rehmsmeier (see Further reading) make this case with examples.

Rule of thumb: report ROC-AUC because everyone understands it, and look at AP and the PR curve because they reflect what flagging actually feels like when failures are the minority.

### 6. Probability metrics and calibration

Your model outputs probabilities, and downstream systems may use them *as probabilities*: "flag if risk > 25%", or "expected failures this hour = sum of probabilities". So you need to know whether a predicted 0.3 really means a 30% chance.

**Log loss** (from Day 10) is the average negative log-likelihood, $-\frac{1}{n}\sum [y \log \hat{p} + (1-y)\log(1-\hat{p})]$. It punishes confident wrong answers heavily. The **Brier score** is the mean squared error of the probabilities, $\frac{1}{n}\sum (\hat{p} - y)^2$. It's gentler and easy to read. For both, lower is better. Always compare against the constant model that predicts the base rate for every run. For a base rate $\pi$ its Brier score is $\pi(1-\pi) \approx 0.172$ here.

A model is **calibrated** if, among runs where it predicts about 0.3, about 30% actually fail. You check this with a **reliability diagram**: bin the predictions (for example into ten equal-count bins), then plot each bin's mean predicted probability against its observed failure rate. Points on the diagonal mean good calibration. Points below it mean the model is over-confident about failure.

Ranking and calibration are different properties. A model can rank perfectly and still be badly calibrated (multiply every probability by 2 and the ranking is unchanged). Logistic regression trained with log loss tends to be well calibrated out of the box. Many popular tweaks break this. The classic one is `class_weight="balanced"`, which re-weights the rare class during training and inflates every probability. You'll measure that in the lab. If you need calibrated probabilities from a model that isn't, scikit-learn's `CalibratedClassifierCV` fits a correction (Platt's sigmoid or isotonic regression) on held-out folds.

> **In production.** Calibration drifts. A model calibrated on 2026 data will over- or under-predict once the base rate shifts (the course's drifted dataset jumps from 22% to about 31% failures). Monitoring "mean predicted probability vs observed rate" over time is one of the cheapest, most useful model-health signals you can put on a dashboard (Month 3).

### 7. From metrics to decisions: cost-based thresholds

The default 0.5 threshold is arbitrary. The right threshold depends on what each kind of mistake *costs*, which is a business question. So write the costs down. For the Build Failure Predictor:

| Outcome | What happens | Cost per run |
| --- | --- | --- |
| FP (flagged, would pass) | Full matrix first on a bigger runner + a reviewer glance | $5 |
| FN (not flagged, fails) | Developer waits for the red run, context-switches, re-runs; merge queue blocked | $40 |
| TP (flagged, fails) | You still pay the $5 flag, but catching it early halves the failure cost: $5 + $20 | $25 |
| TN (not flagged, passes) | Nothing | $0 |

The numbers are illustrative; in your organisation, get them from runner pricing and a rough engineer-minute cost. This table is a **cost matrix**, and it turns any threshold into one number, the **expected cost** per run:

$$\text{cost}(t) = \frac{TP(t)\,c_{TP} + FP(t)\,c_{FP} + FN(t)\,c_{FN} + TN(t)\,c_{TN}}{n}$$

Pick the threshold that minimises it. Your **operating point** is that threshold, together with the precision, recall and flag rate it produces.

There's a neat closed form when probabilities are calibrated. For a run with failure probability $p$, flagging costs $p\,c_{TP} + (1-p)\,c_{FP}$ on average and not flagging costs $p\,c_{FN} + (1-p)\,c_{TN}$. Flag when the first is smaller:

$$p > t^* = \frac{c_{FP} - c_{TN}}{(c_{FP} - c_{TN}) + (c_{FN} - c_{TP})} = \frac{5}{5 + 15} = 0.25$$

In words: flag a run when its failure probability exceeds the ratio of "what a flag costs" to "what a flag costs plus what it saves". Flags are cheap relative to the savings, so the threshold is well below 0.5. This is the **Bayes-optimal threshold** for this cost matrix. It only works if the probabilities are calibrated. Otherwise, sweep thresholds on validation data and pick the cheapest. Do both. If they disagree, your model is probably miscalibrated.

Always price the two trivial policies too. "Flag nothing" costs the failure rate times $40, about $8.86 per run on validation. "Flag everything" costs about $9.43. Your model's job is to beat *both*. The savings it achieves are its business value.

> **In production.** Costs aren't the only constraint. If the bigger-runner pool can only absorb 20% extra load, you need "flag at most 20% of runs" whatever the cost curve says. That's a capacity-constrained operating point. Either way, treat the threshold as *configuration*, versioned alongside the model and revisited when costs or capacity change. You don't retrain to change it.

### 8. Reporting with uncertainty

Your validation set is a sample of 4,000 runs. Draw a different 4,000 and every metric moves. On Day 9 you bootstrapped a confidence interval for a failure rate. The same trick works for any metric:

1. Resample the evaluation rows *with replacement* (same size).
2. Recompute the metric on the resample.
3. Repeat 500–1,000 times. The 2.5th and 97.5th percentiles give a 95% **bootstrap confidence interval**.

This is a percentile bootstrap. It's simple and good enough for eval reports. When comparing two models on the *same* rows, resample row indices once per iteration and compute the *difference* in the metric. This **paired bootstrap** is much tighter than comparing two separate intervals, because both models see the same hard and easy rows. You'll use it on Day 14.

A good eval report, the thing you'd attach to a pull request, contains:

- the data: which split, how many rows, base rate, date range;
- baselines next to the model;
- threshold-free metrics (ROC-AUC, AP, log loss, Brier) with confidence intervals;
- the chosen threshold, *where it was chosen* (validation), and the resulting precision, recall, flag rate and cost;
- plots: ROC, PR, reliability diagram, confusion matrix, cost curve;
- caveats: anything you're unsure of.

## Build (55 min)

You'll evaluate the Day 11 model properly and build a reusable evaluation module. The reference solution is [`labs/week_03/day_012_metrics.py`](../../../labs/week_03/day_012_metrics.py), the reusable module is [`labs/week_03/evaluation.py`](../../../labs/week_03/evaluation.py) and its tests are [`labs/week_03/test_evaluation.py`](../../../labs/week_03/test_evaluation.py). To see the end state:

```bash
uv run python labs/week_03/day_012_metrics.py
```

It runs in about 10–15 seconds.

### Step 1 — Recreate the Day 11 model and baselines (5 min)

Reuse `three_way_split(df, seed=42)` and `make_logreg(...)` from Day 11 and get validation and test probabilities. For the heuristic baseline, turn the rule's score into probabilities with a lookup table: the training failure rate for each score value. That way every metric, including log loss, can be computed for it.

```python
rule_table = y_train.groupby(rule_score(train)).mean()
def rule_proba(frame):
    return rule_score(frame).map(rule_table).fillna(y_train.mean()).to_numpy()
```

```text
training base rate (failure rate): 0.222
```

### Step 2 — The confusion matrix, and why accuracy lies (8 min)

In `evaluation.py`, write `confusion_counts(y_true, y_prob, threshold)` (wrap `sklearn.metrics.confusion_matrix(..., labels=[0, 1]).ravel()`), and `compute_metrics(y_true, y_prob, threshold)`, which returns a flat dict: `n`, `base_rate`, `roc_auc`, `average_precision`, `log_loss`, `brier`, `accuracy`, `precision`, `recall`, `f1`, `flag_rate` and the four counts. Evaluate at 0.5 and 0.2:

```text
threshold=0.5: {'tn': 3028, 'fp': 86, 'fn': 797, 'tp': 89}  accuracy=0.779  precision=0.509  recall=0.100  F1=0.168  flag rate=4.4%
threshold=0.2: {'tn': 1824, 'fp': 1290, 'fn': 295, 'tp': 591}  accuracy=0.604  precision=0.314  recall=0.667  F1=0.427  flag rate=47.0%
'never fails' baseline accuracy: 0.778
```

**What just happened?** At 0.5 the model flags 4.4% of runs and catches only 10% of failures. Its accuracy is the baseline's, plus 0.001. At 0.2 it catches two-thirds of failures, but accuracy *drops* to 0.604 because it now makes many FPs. If you picked thresholds by accuracy you'd choose the useless one.

### Step 3 — Threshold-free metrics against baselines (5 min)

```text
always base rate     ROC-AUC=0.500  AP=0.222  log loss=0.529  Brier=0.172
heuristic rule       ROC-AUC=0.600  AP=0.287  log loss=0.517  Brier=0.168
logistic regression  ROC-AUC=0.673  AP=0.384  log loss=0.496  Brier=0.160
```

**What just happened?** The constant model sets the floor for each metric: AP equals the base rate (0.222) and Brier equals $0.222 \times 0.778 \approx 0.172$. The model beats the heuristic on all four. Notice how small the gains in log loss and Brier look (0.529 → 0.496). With noisy labels, even a useful model only moves probability metrics a little. That's why you compare against baselines rather than judge numbers in isolation.

### Step 4 — Calibration and the `class_weight` trap (8 min)

Train a second pipeline with `model__class_weight="balanced"` and compare:

```text
default                ROC-AUC=0.673  Brier=0.160  log loss=0.496  mean predicted=0.223  (actual 0.222)
class_weight=balanced  ROC-AUC=0.675  Brier=0.224  log loss=0.642  mean predicted=0.468  (actual 0.222)
```

Plot both on a reliability diagram with `sklearn.calibration.calibration_curve(y, p, n_bins=10, strategy="quantile")` (pass `n_bins` and `strategy` explicitly; scikit-learn 1.10 warns if you don't). The script saves `labs/week_03/output/day012_reliability.png`.

**What just happened?** Re-weighting barely changed the *ranking* (0.673 vs 0.675). But the average predicted failure probability doubled, to 0.468, while the true rate is still 0.222. Brier and log loss got much worse, and the reliability curve sits far below the diagonal. If you'd used `class_weight="balanced"` and then the Bayes threshold of 0.25, you'd flag far too many runs. The default model's mean prediction (0.223) matches reality almost exactly: logistic regression is well calibrated out of the box.

### Step 5 — Regression metrics, briefly (5 min)

A different question with a numeric answer: *how long will this run take?* That's useful for runner capacity planning. Duration is the **target** here, not a feature, so this isn't leakage. Fit a `Ridge` regression on the numeric features and compare it with "always predict the training mean":

- **Mean absolute error (MAE):** the average absolute miss, in seconds. Easy to explain.
- **Root mean squared error (RMSE):** the square root of the average squared miss. Penalises big misses more.
- **Coefficient of determination (R²):** $1 - \frac{\text{model's squared error}}{\text{mean predictor's squared error}}$. 0 means no better than the mean, 1 is perfect, and it can be negative.

```text
predict the mean  MAE=  49.9s  RMSE=  61.5s  R2=-0.000
ridge regression  MAE=  47.1s  RMSE=  58.4s  R2=0.098
```

**What just happened?** Pre-run features explain only about 10% of the variance in duration, mostly because whether a run *fails* (unknown at queue time) dominates how long it takes. Regression gets more attention in Month 2. Today the point is that MAE, RMSE and R² play the roles accuracy, log loss and AUC play for classifiers, and they too need a baseline.

### Step 6 — Cost model and threshold (12 min)

Add to `evaluation.py`:

```python
@dataclass(frozen=True)
class CostModel:
    fp: float
    fn: float
    tp: float = 0.0
    tn: float = 0.0

    def bayes_threshold(self) -> float:
        return (self.fp - self.tn) / ((self.fp - self.tn) + (self.fn - self.tp))

def expected_cost(y_true, y_prob, threshold, costs): ...      # cost per run
def cost_curve(y_true, y_prob, costs, thresholds=None): ...   # DataFrame over 0.01..0.99
def choose_threshold(y_true, y_prob, costs): ...              # (best threshold, its cost)
```

Then, on **validation**:

```python
costs = CostModel(fp=5.0, fn=40.0, tp=25.0, tn=0.0)
t_star, cost_star = choose_threshold(y_val, p_val, costs)
```

Expected:

```text
theoretical threshold for calibrated probabilities: 0.250
flag nothing:    $8.86 per run
flag everything: $9.43 per run
cost at threshold 0.50: $8.63
chosen on validation: threshold=0.25  cost=$8.14 per run
 threshold  cost_per_run  precision  recall  flag_rate
      0.15         8.542      0.274   0.813      0.656
      0.20         8.256      0.314   0.667      0.470
      0.25         8.144      0.362   0.521      0.319
      0.30         8.240      0.398   0.376      0.209
      0.40         8.408      0.484   0.211      0.096
      0.50         8.634      0.509   0.100      0.044
```

**What just happened?** The empirical sweep landed exactly on the theoretical threshold of 0.25. That agreement is itself evidence that the model is calibrated. At 0.25 you flag about a third of runs, catch about half of all failures, and 36% of flags are real. Compared with flagging nothing, you save about $0.72 per run on validation. That sounds small, but at 10,000 runs a day it's roughly $7,000 a day. Note the flat-ish bottom of the cost curve: anything from 0.20 to 0.30 is nearly as good, so the decision isn't fragile.

### Step 7 — `evaluate()`, bootstrap intervals and the eval report (10 min)

Write `bootstrap_ci(y, p, metric, n_boot=1000, level=0.95, seed=0)` (skip resamples that contain only one class), then `evaluate(y_true, y_prob, *, threshold, costs, name, out_dir, n_boot)`. It returns `{"name", "metrics", "ci", "costs", "plots"}` and, if `out_dir` is given, saves a five-panel figure: ROC, PR, reliability, confusion matrix and cost curve. Finally, write `to_markdown(reports, title)`, which renders a comparison table.

Now open the test set, using the threshold chosen on validation:

```python
reports = [
    evaluate(y_test, np.full(len(y_test), base_rate), threshold=t_star, costs=costs, name="always_base_rate", n_boot=500),
    evaluate(y_test, rule_proba(test), threshold=t_star, costs=costs, name="heuristic_rule", n_boot=500),
    evaluate(y_test, p_test, threshold=t_star, costs=costs, name="logistic_regression", out_dir=OUT, n_boot=500),
]
print(to_markdown(reports, title="Build Failure Predictor — Day 12 eval (test split)"))
```

Expected (the report is also written to `labs/week_03/output/day012_eval_report.md`):

```text
test ROC-AUC = 0.682 (95% CI 0.664-0.700)
test cost per run at t=0.25: $8.20 (95% CI $7.82-$8.59)
```

| Model | ROC-AUC | Avg precision | Log loss | Brier | Threshold | Precision | Recall | F1 | Flag rate | Cost / run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always_base_rate | 0.500 [0.500, 0.500] | 0.222 [0.209, 0.234] | 0.529 | 0.172 | 0.25 | 0.000 | 0.000 | 0.000 | 0.0% | 8.860 [8.359, 9.376] |
| heuristic_rule | 0.580 [0.559, 0.601] | 0.275 [0.253, 0.297] | 0.530 | 0.170 | 0.25 | 0.314 | 0.278 | 0.295 | 19.6% | 8.609 [8.176, 9.060] |
| logistic_regression | 0.682 [0.664, 0.700] | 0.399 [0.367, 0.432] | 0.490 | 0.158 | 0.25 | 0.347 | 0.532 | 0.420 | 34.0% | 8.203 [7.822, 8.594] |

Open `labs/week_03/output/logistic_regression_eval.png` and read each panel: the ROC curve bowing above the diagonal; precision starting high for the very riskiest runs and falling towards 0.22; reliability points hugging the diagonal; the confusion matrix at 0.25; and the cost curve with its minimum at the red line.

**What just happened?** The test numbers are consistent with validation (cost $8.20 vs $8.14), so the threshold choice generalised. Look at the intervals. The model's cost interval [7.82, 8.59] *overlaps* the "flag nothing" interval [8.36, 9.38]. Does that mean the model might be no better? Not necessarily: these intervals treat the two as independent, but they were scored on the *same* runs. A paired bootstrap of the cost *difference* (stretch goal 1) answers the question properly.

### Step 8 — Test the evaluation module (2 min)

The reference tests check a hand-computed confusion matrix and metrics, an `expected_cost` example worked by hand, the Bayes threshold formula, that `choose_threshold` recovers the Bayes threshold on synthetic calibrated data, the cost curve's columns and monotone flag rate, that bootstrap intervals bracket the point estimate, and that `evaluate()` + `to_markdown()` produce a plot and a table.

```bash
uv run pytest labs/week_03/test_evaluation.py -q
```

```text
.......                                                                  [100%]
7 passed
```

Commit `evaluation.py`, its tests and your report to `ml-lab`. You'll reuse `evaluate()` on Days 14 and 15, and log its outputs to MLflow on Day 16.

## Reflect (15 min)

### Check your understanding

1. Define precision and recall for the Build Failure Predictor in one sentence each, without using the words "positive" or "negative".
2. Why is the no-skill level of average precision 0.222 on this dataset but 0.5 for ROC-AUC?
3. Two models have the same ROC-AUC. One has a Brier score of 0.160, the other 0.224. Which would you deploy with a threshold of 0.25, and why?
4. If a missed failure cost $80 instead of $40 (TP still $25, FP $5), what would the Bayes-optimal threshold become? Would you flag more or fewer runs?
5. Your validation-chosen threshold gives $8.14 per run on validation and $8.20 on test. Why must you not now re-pick the threshold on test?
6. When is accuracy an acceptable headline metric?

<details>
<summary>Answers</summary>

1. Precision: of the runs we flagged as risky, the fraction that actually failed. Recall: of the runs that actually failed, the fraction we flagged.
2. A random ranking gives a precision equal to the failure rate at every recall level, so AP ≈ 0.222. ROC-AUC compares the TPR and FPR, which are equal for a random ranking, so its area is 0.5 whatever the base rate.
3. The one with Brier 0.160. The Bayes threshold assumes calibrated probabilities. The 0.224 model (like `class_weight="balanced"`) inflates probabilities, so 0.25 would flag far too many runs.
4. $t^* = 5 / (5 + (80 - 25)) = 5/60 \approx 0.083$. More runs get flagged, because missing a failure is now more expensive relative to a flag.
5. Test would then be used for a decision and stop being an unbiased estimate. The small gap is expected sampling noise (look at the CIs).
6. When classes are roughly balanced *and* both kinds of error cost about the same. That's rare in operational problems.

</details>

### Journal prompt

Write the cost matrix for a machine learning (ML) system you might build at work (for example: predicting which pull requests need a security review, or which nodes will fail in the next hour). Who would you ask for each number, and which cost do you think people would underestimate?

### Study with NotebookLM

Add to your **Week 3** notebook: this session file; scikit-learn's [Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html) and [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html) pages; Saito and Rehmsmeier's [PR vs ROC paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432).

Prompts:

- "Generate five confusion matrices for a CI-failure model at different thresholds, and quiz me on precision, recall, F1 and expected cost under FP=$5, FN=$40, TP=$25."
- "Explain calibration and reliability diagrams with an infrastructure monitoring analogy, then tell me where the analogy fails."
- "When does a PR curve reveal a problem that a ROC curve hides? Use my Day 12 numbers."

## Stretch goals (optional)

1. **Paired bootstrap.** Write `paired_bootstrap_diff(y, p_a, p_b, metric)` that resamples row indices once per iteration and returns the CI of `metric(y, p_a) − metric(y, p_b)`. Is the model's cost advantage over "flag nothing" on test significant?
2. **Capacity-constrained threshold.** Suppose the bigger-runner pool can only absorb 20% extra load. Find the threshold that flags at most 20% of validation runs. What does it cost compared with the unconstrained optimum?
3. **Recalibrate the balanced model.** Wrap the `class_weight="balanced"` pipeline in `CalibratedClassifierCV(method="sigmoid", cv=5)` and check whether its Brier score and reliability diagram recover.

## Further reading

- scikit-learn, [Metrics and scoring: quantifying the quality of predictions](https://scikit-learn.org/stable/modules/model_evaluation.html).
- scikit-learn, [Tuning the decision threshold for class prediction](https://scikit-learn.org/stable/modules/classification_threshold.html), including `TunedThresholdClassifierCV`.
- scikit-learn, [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html).
- Saito and Rehmsmeier, [The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432), *PLOS ONE* (2015).
- Elkan, [The Foundations of Cost-Sensitive Learning](https://cseweb.ucsd.edu/~elkan/rescale.pdf) (IJCAI 2001): where the threshold formula comes from.
- MLU-Explain, [ROC & AUC](https://mlu-explain.github.io/roc-auc/) and [Precision & Recall](https://mlu-explain.github.io/precision-recall/): interactive explainers.

## New terms

evaluation (eval), decision threshold, confusion matrix, true positive (TP), false positive (FP), false negative (FN), true negative (TN), accuracy, base rate (prevalence), precision, recall (true positive rate, TPR), F1 score, ROC curve, false positive rate (FPR), precision–recall (PR) curve, average precision (AP, PR-AUC), log loss, Brier score, calibration, reliability diagram, class weighting, mean absolute error (MAE), root mean squared error (RMSE), coefficient of determination (R²), cost matrix, expected cost, operating point, Bayes-optimal threshold, bootstrap confidence interval, paired bootstrap
