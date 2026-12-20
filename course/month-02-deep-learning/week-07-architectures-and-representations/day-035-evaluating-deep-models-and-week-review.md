# Day 35 — Evaluating deep models: slices, robustness, error analysis + week review

> **Month 2 · Week 7 · Session 35 of 120** · ~2 hours · *Friday: consolidation and project day*
> **Prerequisites:** Day 12 (metrics and bootstrap confidence intervals), Day 13 (generalization), Days 31–34 (CNNs, sequences, embeddings, transfer learning)
> **You will leave with:** a reusable evaluation toolkit (bootstrap CIs, slice metrics, calibration, robustness probes, per-class and confusion analysis), an evaluation report for two models, a habit of asking "where does it fail, and how sure am I?", and a consolidated picture of Week 7

## Learning objectives

- **Report** a metric with a confidence interval, and **explain** why a single number is not an evaluation.
- **Slice** results by meaningful subgroups, and **handle** the multiple-comparisons problem and overlapping slices.
- **Check calibration** with a reliability table and expected calibration error (ECE).
- **Probe robustness** with perturbations that match realistic failures, and **read** the degradation curve.
- **Do error analysis**: per-class recall, confusion pairs and confident mistakes, then **decide** what to do about them.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 34 |
| 0:10–0:40 | Learn | What an evaluation has to answer; slices; calibration; robustness; error analysis |
| 0:40–1:05 | Build | Run the evaluation lab and read the report |
| 1:05–1:45 | Week project | Evaluate your own model and write the report |
| 1:45–2:00 | Reflect | Week 7 review + check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. List three things you check on a Hub model page before using it.
2. Why do you fine-tune with a small learning rate?
3. In Day 34, `top2` scored 0.760 and `full` 0.776. Why can't you conclude `full` is better?
4. What does the "LOAD REPORT" in `from_pretrained` tell you?

<details>
<summary>Answers</summary>

1. For example: license, revision SHA, weight format (safetensors rather than pickle), model card with intended use, whether it needs `trust_remote_code`.
2. To adjust the pretrained weights gently without overwriting what they already encode.
3. The 1.6-point gap is within the roughly ±1.3-point standard error of each accuracy, and it is from one seed and one split.
4. Which weights were newly initialised (the classification head) or missing/unexpected. Newly initialised weights are untrained noise until fine-tuned, and unexpected keys in the body suggest the wrong checkpoint.

</details>

## Learn (30 min)

### 1. What an evaluation has to answer

A test-set accuracy answers one question: *on average, on this test set, how often is the model right?* Before shipping, you need answers to four more:

1. **How sure are we?** (confidence intervals)
2. **For whom does it fail?** (slices and error analysis)
3. **Can we trust its probabilities?** (calibration)
4. **What happens when inputs change?** (robustness)

> **Infra analogy.** A pass rate of 99.5% over all requests is the average latency of ML: it hides the tail. You'd never sign off a service on mean latency; you'd want p99, per-endpoint breakdowns, error budgets by customer tier and a load test with injected faults. Slices are the per-endpoint breakdown, robustness testing is the chaos test, and calibration is checking that your "95% confident" alert fires right 95% of the time. Where the analogy breaks: services have defined SLOs. A model's "slices" must be *chosen*, and the interesting failure is often a group nobody thought to define.

### 2. Confidence intervals, again

The Day 12 bootstrap applies unchanged: resample the *test examples* with replacement, recompute the metric, and take the 2.5th and 97.5th percentiles. Report `0.721 (95% CI 0.698–0.740)`, not `0.721`. Two models whose intervals overlap heavily are not demonstrably different. For classification accuracy you can also use the binomial standard error `sqrt(p(1−p)/n)`, which is what we used for Day 34.

### 3. Slices

A **slice** is a subset of the test set defined by a feature value or a combination (`language=python`, `runner_os=macos`), a time window, or an attribute of the example (image class, text length). An overall metric is an average over slices; a model can be good on average and bad for a group that matters. For each slice compute the same metric *with its CI* and the **sample size**, and then ask whether the slice is worse than the overall result *by more than chance*.

Two statistical traps:

- **Multiple comparisons.** Evaluate 27 slices and a few will look bad by chance. If each slice has a 5% chance of looking significantly different by luck, you expect about one "problem" among 27 even when the model is uniformly good. Treat flagged slices as *hypotheses*: check for a plausible mechanism, check on other data (the validation split, or a later period), and look at whether the effect is large enough to matter before acting.
- **Overlapping slices.** Slices are often not independent. In our data the repo `svc-shipping` is *the* Python repo, so `repo=svc-shipping` and `language=python` are the same 283 rows. They show identical results, and count as one finding, not two.

Slices should come from three sources: **business-critical** groups (the biggest customers, the production branch), **known risk factors** (new, rare or edge-case categories) and **data-driven** discovery (error clusters). Fairness-related slices — groups of people — need extra care; the same technique applies, but the choice of metric and the consequences are a policy decision, not just a technical one.

### 4. Calibration

A model is **calibrated** if, among the cases it scores around 0.3, about 30% are positive. Ranking metrics (AUC) don't see calibration at all: you can rescale probabilities without changing the AUC. But anything that uses the probability as a *probability* does: thresholds, expected-cost decisions, "retry if the chance of failure is above 40%". A **reliability table** groups predictions into bins and compares the mean predicted probability to the actual positive rate; **expected calibration error (ECE)** is the weighted average gap (Guo et al., 2017). Modern deep networks trained with cross-entropy are often *over*confident; ours is a small, regularised MLP trained with early stopping, which tends to be well calibrated. **Temperature scaling** (divide the logits by a constant fitted on validation data) is the usual cheap fix when it isn't.

### 5. Robustness

A test set tells you how the model does on data like the training data. In production the data drifts, sensors break, upstream teams rename fields. A **robustness probe** perturbs the test inputs in a controlled way and measures the damage: noise, missing features, brightness changes, occlusion, typos in text, a column zeroed out because an upstream job broke. The skill is choosing perturbations that match failures you can actually expect; "add random noise" is easy, "the telemetry pipeline drops `cache_hit` on Tuesdays" is more useful. The result is a **degradation curve**: not a pass/fail but *how fast* it gets worse.

### 6. Error analysis

Aggregate metrics tell you the model errs; **error analysis** says *how*. For classification: per-class recall with intervals, the **confusion matrix** (which pairs are mixed up), and the **confident mistakes** — high-confidence wrong predictions are where to look first, because they are either label errors, ambiguous cases, or real blind spots. Then look at the actual examples. Ten minutes reading fifty errors typically beats an hour of hyperparameter tuning, and it tells you whether the next step is more data, better labels, a new feature, a different model or a product change.

> **In production.** Put the evaluation report in the pipeline: every candidate model gets the same report, stored with the run (Day 16) and compared with the current production model's report. Add a *gate* (Day 19 and the Month 2 capstone): the candidate must not be significantly worse on any critical slice, and overall must beat production by more than the CI. Monitor slices after deployment, too.

## Build (25 min)

Code: [`labs/week_07/eval_tools.py`](../../../labs/week_07/eval_tools.py) (the reusable functions) and [`day_035_eval.py`](../../../labs/week_07/day_035_eval.py) (the report). It trains the CI-failure MLP (Day 24) and the FashionMNIST CNN (Day 31) and evaluates both; it writes `labs/week_07/output/day_035_eval_report.md`.

```bash
uv run python labs/week_07/day_035_eval.py
```

About 1.5 minutes on a shared 16-core machine. The report below is the real output.

### Part A — The CI-failure MLP

```text
test AUC 0.721  (95% bootstrap CI 0.698-0.740)   ECE 0.023
```

**What just happened?** AUC 0.721, the same as Days 24 to 30 (this is a seed-0 run of the same architecture), but now with an interval of ±0.02 around it. Every comparison of two models on this test set has to beat that width to count.

**Reliability.**

| bin | n | mean predicted | actual |
| --- | --- | --- | --- |
| 0.0–0.1 | 524 | 0.074 | 0.090 |
| 0.1–0.2 | 1138 | 0.148 | 0.135 |
| 0.2–0.3 | 779 | 0.247 | 0.214 |
| 0.3–0.4 | 401 | 0.343 | 0.324 |
| 0.4–0.5 | 234 | 0.446 | 0.479 |
| 0.5–0.6 | 163 | 0.546 | 0.601 |
| 0.6–0.7 | 16 | 0.616 | 0.812 |
| 0.7–0.8 | 2 | 0.735 | 1.000 |

The model is **well calibrated** (ECE 0.023: on average the predicted probability is within about two percentage points of the observed rate). The last two rows look badly off — 0.616 predicted against 0.812 actual — but they hold 16 and 2 examples, so each is one or two coin flips. **Always read `n` next to the gap**; a reliability diagram without bin counts invites false stories.

**Slices.** 27 slices were evaluated (every value of repo, language, runner OS and branch type, plus thirds of the time-ordered test set), and **4 had a 95% CI entirely below the overall AUC**:

| slice | n | AUC | 95% CI |
| --- | --- | --- | --- |
| language=python | 283 | 0.616 | 0.548–0.685 |
| repo=svc-shipping | 283 | 0.616 | 0.548–0.685 |
| repo=svc-search | 273 | 0.633 | 0.534–0.714 |
| language=go | 816 | 0.667 | 0.621–0.714 |

(The report lists all 27; the best slice is `repo=svc-billing` at 0.799, CI 0.731–0.855.)

**What just happened?** Start with the trap: `language=python` and `repo=svc-shipping` are *the same rows* (identical n, AUC and CI), and `repo=svc-gateway` and `language=typescript` likewise (n=241 both, AUC 0.746). So the four flags are really three findings. Second, with 27 slices and a one-sided 2.5% chance of a false flag each, you'd expect about 0.7 spurious flags: so most of these are probably real, but `svc-search` (upper bound 0.714, barely below 0.721) is the weakest evidence. Third, `go` is the most credible of all, because it has the largest sample (816 rows) and a tight interval. Even a statistically solid slice finding needs a mechanism before you act on it. The next questions are "do we have enough training data for this slice?" and "is there a feature the model is missing for it?".

**Time drift.** AUC by thirds of the time-ordered test set: early 0.713, middle 0.716, late 0.733. No decay within the test window (these CIs overlap heavily, so don't read the late third as an improvement either).

**Robustness.** AUC under perturbation:

| case | AUC | change |
| --- | --- | --- |
| clean | 0.721 | — |
| Gaussian noise on numeric features, σ = 0.25 | 0.720 | −0.001 |
| σ = 0.5 | 0.695 | −0.026 |
| σ = 1.0 | 0.669 | −0.052 |
| `cache_hit` telemetry lost (imputed, indicator off) | 0.718 | −0.003 |
| `author_recent_failures` column zeroed | 0.706 | −0.015 |

(The noise is added to the 19 numeric columns, after preprocessing, which standardises them.) **What just happened?** The model absorbs small noise and degrades gradually: a smooth curve and no cliff, which is what you want. Losing the `cache_hit` signal costs almost nothing, whereas zeroing `author_recent_failures` costs 0.015, so the model depends more on that feature. That is a free piece of **feature-importance** and **monitoring** information: *that* column is the one to alert on if its upstream pipeline breaks.

### Part B — The FashionMNIST CNN

```text
CNN test accuracy 0.862 (95% CI 0.847-0.877), trained in 12s
```

(A small CNN trained for 4 epochs and evaluated on 2,000 test images.) **Per-class recall, weakest first:**

| class | n | recall | 95% CI |
| --- | --- | --- | --- |
| Shirt | 194 | 0.634 | 0.567–0.693 |
| Coat | 198 | 0.778 | 0.730–0.838 |
| Pullover | 217 | 0.783 | 0.733–0.832 |
| T-shirt/top | 223 | 0.794 | 0.738–0.845 |
| Dress | 195 | 0.892 | 0.846–0.933 |
| Ankle boot | 216 | 0.931 | 0.896–0.963 |
| Sneaker | 181 | 0.945 | 0.914–0.972 |
| Sandal | 198 | 0.955 | 0.924–0.980 |
| Bag | 183 | 0.956 | 0.923–0.984 |
| Trouser | 195 | 0.974 | 0.954–0.995 |

**Confusions.** Shirt → T-shirt/top 28, T-shirt/top → Shirt 23, Pullover → Coat 22, Shirt → Coat 21, Coat → Pullover 17.

**What just happened?** The 86% average hides a 34-point range. The weak classes form a **cluster of visually similar upper-body garments** (shirt, T-shirt, pullover, coat), and nearly all the top errors are among them. The fix is unlikely to be "a bigger model": the 28×28 greyscale images may simply not contain the information (the difference between a shirt and a T-shirt is a collar and buttons, a few pixels), and even humans disagree on some labels. Options are higher resolution, a merged class, a human-in-the-loop for those classes, or accepting it. This is the kind of decision error analysis makes possible.

**Robustness.**

| perturbation | accuracy |
| --- | --- |
| clean | 0.862 |
| Gaussian noise, σ = 0.25 / 0.5 / 1.0 | 0.842 / 0.777 / 0.530 |
| brightness shift of +0.5 / +1.0 (standardised units) | 0.835 / 0.775 |
| a black square of 8 / 14 px over the image centre | 0.622 / 0.582 |

**What just happened?** The CNN tolerates mild noise and dimming, but **fails sharply under occlusion**: an 8-pixel square (about 8% of the image area) takes it from 0.862 to 0.622. The noise curve is a cliff between 0.5 and 1.0 (0.777 → 0.530). That is the shape of a model trained on clean data only; had we trained with such augmentation (Day 31's shift augmentation did this for translation), these numbers would move. A robustness table turns "is it robust?" into "robust to *what*?".

**The most confident mistakes** (index: true → predicted, confidence):

```text
1782: Sandal -> Sneaker      0.996
 511: Ankle boot -> Sandal   0.995
 944: Sandal -> Sneaker      0.991
1329: T-shirt/top -> Bag     0.980
 190: Pullover -> Coat       0.978
```

**What just happened?** These are the examples to open and look at. Three possible explanations for each: the label is wrong, the image is truly ambiguous, or the model has a blind spot. The first and the third need different actions, and you can only tell them apart by looking. `T-shirt/top → Bag` at 98% confidence is the odd one out — not a plausible confusion — and is worth a look first. (The lab prints the image indices so you can plot them.)

## Week project (40 min): an evaluation report

**Scenario.** You are asked to approve a deep model for deployment. You won't take the training team's word for it: you will produce the evaluation report that goes on the model's record.

**Specification.** Write `ml-lab/week07/evaluate.py` that takes a trained model plus a test set and writes a Markdown report. Use any Week 5–7 model (the CI-failure MLP, the FashionMNIST CNN, the Day 32 recaller or the Day 34 text classifier). The report must contain:

1. The overall metric with a 95% bootstrap (or binomial) confidence interval.
2. Slice results with sample sizes and intervals, with slices defined *before* you look at results and justified in a sentence each.
3. A multiple-comparisons note (how many slices, how many flagged, how many expected by chance) and a note on any overlapping slices.
4. A calibration check (reliability table with `n` per bin, ECE) for classification probabilities.
5. At least three robustness probes that correspond to realistic failures, with a degradation table.
6. An error analysis: per-class or per-segment results, top confusions and the ten most confident mistakes, with a human-written comment on at least three of them.
7. A recommendation: ship, ship with conditions, or do not ship, with the evidence for it.

**Acceptance criteria**

- Running `python evaluate.py` produces the report with no manual steps, and it is deterministic given a seed.
- Every number in the report has an `n` or an interval next to it.
- The recommendation cites at least two numbers from the report, and names at least one *condition* or *risk*.
- A test checks that a deliberately broken model (for instance one with shuffled labels) yields an overall CI that includes chance, and the report says "do not ship".

**Rubric** (self-assessed, 2 points each, 10 total)

| Points | Criterion |
| --- | --- |
| 2 | Uncertainty reported everywhere (CIs or `n`), and no claims beyond what it supports |
| 2 | Slices are pre-defined and justified; multiple comparisons and overlaps are addressed |
| 2 | Calibration and at least three realistic robustness probes |
| 2 | Error analysis includes actual examples with human commentary |
| 2 | A clear, evidence-based recommendation, and a test that the report can say "no" |

**Stretch.** Wire the report into a GitHub Actions job (Day 19) that runs on every model PR, uploads the report as an artifact, and fails the job if any critical slice's CI upper bound falls below the production model's AUC. Then add temperature scaling and show the ECE before and after.

## Reflect (15 min)

### Week 7 review

| Day | The one-line takeaway | Evidence you produced |
| --- | --- | --- |
| 31 | Convolution builds in locality and weight sharing: fewer parameters, better accuracy on images, *equivariant* but not invariant to shifts | CNN 0.862 vs MLP 0.842 with similar parameters; shift accuracy at 4 px 0.329 (plain) vs 0.732 (augmented) |
| 32 | Recurrent models carry a hidden state through time; vanishing gradients limit the memory; gates and forget bias help; a fixed-size summary is a bottleneck | Gradient at lag 59: 1e-15 (RNN) vs 5.3e-6 (LSTM, forget bias 1); reverse accuracy 0.987 → 0.387 as length grows |
| 33 | An embedding is a learned lookup (a one-hot matrix multiply); it does not beat one-hot on small categoricals; semantic search needs a measured relevance; ANN trades recall for latency | Equivalence 0.0 difference; AUC 0.7173 vs 0.7206; precision@10 0.646 vs 0.213; HNSW recall vs `efSearch` |
| 34 | Pretrained models cut the data you need; check the Hub model (license, SHA, safetensors); fine-tune depth is a cost/accuracy trade-off | 0.686 (TF-IDF), 0.707 (frozen), 0.760 (top 2 layers), 0.776 (full) |
| 35 | An evaluation is a metric with an interval, by slice, calibrated, stress-tested and read by a human | A report with 27 slices (4 flagged, 3 distinct), ECE 0.023, robustness tables, a confusion analysis |

### Check your understanding

1. Why is a single test-set number not an evaluation? Name four additional things you want.
2. 27 slices were evaluated and 4 were flagged. What should you do before acting on them?
3. Why did `language=python` and `repo=svc-shipping` have identical results?
4. The reliability table shows 0.616 predicted vs 0.812 actual in the 0.6–0.7 bin. Should you worry?
5. A model has AUC 0.72 but poorly calibrated probabilities. For which uses does that matter, and for which does it not?
6. Describe two robustness probes for a model used on CI telemetry, based on realistic failures.
7. Why look at *confident* mistakes first?

<details>
<summary>Answers</summary>

1. A single number hides uncertainty and heterogeneity. Add: a confidence interval, slice results, calibration, robustness probes and error analysis of actual cases.
2. Treat them as hypotheses: compute how many false flags to expect by chance (about 0.7 for one-sided 2.5% tests), check for overlapping slices, look for a mechanism, confirm on other data (validation or later data) and check if the effect is big enough to matter.
3. In this data the `svc-shipping` repo is the only Python repo, so the two slices contain the same rows. Overlapping slices are one finding, not two.
4. Not on this evidence: the bin holds 16 examples, so the gap is within sampling noise. Look at the bins with large `n`, and the ECE.
5. It doesn't matter for ranking (AUC, top-k) or for choosing a threshold on a held-out set. It matters whenever the probability itself is used: expected-cost calculations, thresholds fixed in advance, combining with other probabilities, or showing it to users.
6. Examples: set `cache_hit` missing as if the telemetry pipeline failed; zero a feature that an upstream job might drop; add noise to run durations; shift a feature distribution to simulate a new runner image.
7. A confident wrong prediction is either a label error, an ambiguous example or a real blind spot. Each is actionable, and all three are hidden by the average.

</details>

### Journal prompt

In `ml-lab/journal/day-035.md`: *"Pick a model you rely on at work — a search ranking, an alert classifier, a recommender, even a vendor's AI feature. Which slices would you insist on seeing? Which perturbations match real failures there? What would make you say 'do not ship'? Write what you would have to ask the vendor or team for."*

### Study with NotebookLM

Add to your Week 7 notebook: this session, all of Days 31–35, the paper [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599), and the scikit-learn guide on [probability calibration](https://scikit-learn.org/stable/modules/calibration.html).

Prompts to run:

1. "Create a one-page checklist for evaluating a deep-learning model before release, covering confidence intervals, slices, calibration, robustness and error analysis."
2. "Quiz me on Week 7: ten mixed questions across CNNs, sequence models, embeddings, transfer learning and evaluation."
3. "Which of this week's results are the least trustworthy, and why? Rank them." (Then compare with your own list.)

## Stretch goals (optional)

- Fit **temperature scaling** on the validation set and report ECE before and after.
- Find slices *automatically*: cluster the CNN's penultimate-layer embeddings among misclassified images and look at the clusters.
- Add a **paired bootstrap** to compare two models on the same test set: resample the same indices for both, and report the CI of the *difference*.
- Explore the Python library [Fairlearn](https://fairlearn.org/) for group-based metrics.

## Further reading

- Guo et al., [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599).
- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml): see the sections on evaluation and monitoring.
- Ribeiro et al., [Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://arxiv.org/abs/2005.04118).
- scikit-learn, [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html).
- Next week: [Day 36](../week-08-databricks-and-distributed-training/day-036-databricks-fundamentals-workspace-compute-notebooks-git-folders.md) starts the Databricks platform and distributed training.

## New terms

**slice**, **multiple comparisons**, **overlapping slices**, **calibration**, **reliability table**, **expected calibration error (ECE)**, **temperature scaling**, **robustness probe**, **degradation curve**, **error analysis**, **confusion matrix**, **confident mistake**, **bootstrap confidence interval**
