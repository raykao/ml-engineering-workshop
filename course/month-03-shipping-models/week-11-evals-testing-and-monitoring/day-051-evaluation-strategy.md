# Day 51 — Evaluation strategy: offline vs online, golden sets, slices, statistical significance

> **Month 3 · Week 11 · Session 51 of 120** · ~2 hours
> **Prerequisites:** Days 11–13 (metrics, thresholds, leakage), Day 19 (the eval gate), Day 47 (the service you will evaluate)
> **You will leave with:** bootstrap intervals, a paired significance test, a slice report, a versioned golden set and a sample-size calculator — all in `evalkit.py` — plus a clear sense of when a "better" model is just a lucky draw.

## Learning objectives

- **Explain** the difference between offline and online evaluation, and why a model can win one and lose the other.
- **Attach** a confidence interval to any metric with the bootstrap, and **compare** two models on the same rows with a paired bootstrap, DeLong's test (for AUC) and McNemar's test (for decisions).
- **Slice** a metric by segment without being fooled by small-sample noise.
- **Build** a golden set and say honestly what it can and cannot tell you.
- **Estimate** how many examples an online test needs before you run it.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:45 | Learn | Offline vs online, intervals, paired tests, slices, golden sets, sample size |
| 0:45–1:40 | Build | Run the Day 51 lab; read every number; plan an online test |
| 1:40–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. In Month 1 you split data by time rather than at random. What failure does that prevent, and does it make the test metric *more* or *less* optimistic?
2. A model has 0.81 AUC on a validation set of 150 rows. Roughly how confident are you in the second decimal place?
3. Your Kubernetes experience: you canary a new deployment to 5% of traffic and watch error rate. What assumptions make "error rate is the same" a meaningful comparison? Which of those assumptions are shakier for a model's *quality* than for its error rate?

<details>
<summary>Answers</summary>

1. It prevents leakage from the future (the model sees patterns from after the rows it is tested on), so the test metric is *less* optimistic and closer to what you will see in production.
2. Not at all. With 150 rows the 95% interval is typically several AUC points wide. Report an interval, not a point.
3. The two groups must be comparable (random assignment), the metric must be observable promptly, and the sample must be large enough. Error rate is observable per request; model quality needs a *label*, which for many ML systems arrives late, sparsely or never.

</details>

## Learn (35 min)

### Offline and online evaluation

**Offline evaluation** scores a model on a fixed, labelled dataset you hold in advance: the held-out test split, a **golden set**, a benchmark. It is fast, cheap, repeatable and safe. **Online evaluation** measures the model on live traffic: an A/B test, a shadow deployment, a canary, or monitoring after a full rollout. It is the only way to learn what the model does to the *real* metric (fewer broken builds merged, more revenue, fewer tickets) in the real input distribution.

| | Offline | Online |
| --- | --- | --- |
| Data | Frozen, labelled historic rows | Live traffic; labels may arrive late or never |
| Speed | Minutes | Days to weeks |
| Risk | None | Real users see the model (unless shadowed) |
| Noise | Sampling noise of the test set | Sampling noise, seasonality, novelty effects, interference |
| Answers | "Is this model better *on the past*?" | "Is this model better *in production*?" |

They disagree for predictable reasons: the input distribution moved (Day 53), the label you evaluate offline is only a proxy for the business metric, the model's decisions change the data you later see (a **feedback loop**: if flagged runs get extra review, the flagged runs stop failing and the labels you collect no longer describe the unflagged world), or offline you used information that is not available at prediction time (leakage, Day 12). Offline evaluation is a *filter* that cheaply rejects bad candidates. It is not a *verdict*.

The ML Test Score you will meet tomorrow lists "offline and online metrics correlate" as a test in its own right. Today you will see why with real numbers.

> **In production:** the practical pipeline is offline gate → shadow (no user impact) → small canary or A/B → full rollout, with a guardrail metric watched at every stage. Day 54 builds the middle of that pipeline.

### Every number needs an interval

A test set is a random sample of the traffic you care about. Resample it and you get a slightly different AUC. The **bootstrap** (Efron, 1979) turns that into an interval with no formulas: draw n rows *with replacement* from your n test rows, recompute the metric, repeat a thousand times, and take the 2.5th and 97.5th percentiles. It works for any metric you can compute, including ones with no textbook variance formula such as recall at a threshold.

```python
point, lo, hi = bootstrap_ci(y, p, metric=auc, n_boot=1000)
```

On the 4,000-row test split from Month 1's data, the champion logistic regression has AUC **0.7140** with a 95% interval of **[0.6941, 0.7330]**: the second decimal is meaningful, the third is not.

### Is model B really better than model A?

Two intervals that overlap do not prove two models are equivalent, and two that do not overlap are a blunt test. The models are scored on the *same rows*, so their errors are correlated; the right question is about the **difference**.

- **Paired bootstrap.** Resample rows once, score both models on that resample, record the difference, repeat. Because both models see the same rows, the noise that hits both cancels and the interval on the difference is much tighter than comparing two separate intervals.
- **DeLong's test** compares two ROC AUCs computed on the same data using the variance and covariance of AUC as a U-statistic (DeLong, DeLong and Clarke-Pearson, 1988). It is fast and needs no resampling; `evalkit.py` implements the fast algorithm of Sun and Xu (2014). Use it as a cross-check on the bootstrap.
- **McNemar's test** compares two classifiers' *decisions* at a fixed threshold. Ignore the rows both get right or both get wrong; among the **discordant** rows (where exactly one is right), under the null each model is equally likely to be the one that is right. With n discordant rows, the exact test is a binomial test with p = 0.5. Dietterich (1998) is the classic comparison of such tests for classifiers.

Which test answers which question:

| Question | Tool |
| --- | --- |
| How uncertain is this one number? | Bootstrap interval |
| Does B's AUC differ from A's on the same rows? | Paired bootstrap or DeLong |
| Do A and B make different *decisions* at the shipping threshold? | McNemar |
| Does B beat A by *at least* a margin that matters? | A paired interval compared with the margin (non-inferiority or superiority) |

**Statistical significance is not practical significance.** With enough rows, a trivial difference becomes "significant". Decide *in advance* what difference would change your decision, then ask whether the interval excludes it.

### Slices: where is the model worse than its average?

An overall metric hides segments where the model is poor: a language, an operating system, a new customer type. A **slice** is a subset of rows defined by a column (or a combination). Slice analysis finds problems that aggregate metrics average away, and it is the basis for fairness checks (Day 55).

The trap is small samples. If you cut enough slices, some will look bad by chance. Always show the slice size and an interval, hide metrics for slices below a minimum size, and be suspicious of any single bad slice in a long report. Today's lab quantifies the trap: take 20 *random* groups of about 200 rows (no real segment at all) and look at the worst one.

### Golden sets

A **golden set** is a small, curated, versioned evaluation set that you keep stable across model versions. Typical contents: hand-verified labels, important customers or use cases, known hard cases, past incidents ("this input broke us in March"). It earns its place as a **regression test**: if a new model gets a golden example wrong that the old one got right, a human looks. It is *not* a population estimate: a set stratified to cover rare cells does not have the real class balance, so its accuracy is not the production accuracy. Version it (a content hash is enough) and never train on it.

### How many examples do you need?

To detect that a success rate moved from p₁ to p₂ with significance level α and power 1 − β, a standard two-sided z-test on two proportions needs roughly

n per arm ≈ ( z₍α/2₎·√(2·p̄(1−p̄)) + z₍β₎·√(p₁(1−p₁) + p₂(1−p₂)) )² / (p₁ − p₂)²

where p̄ is the mean of p₁ and p₂. **Power** is the probability that the test detects a real effect of that size. The minimum effect you care about is the **minimum detectable effect**. The formula says the sample you need grows with the *inverse square* of the effect: halve the lift, quadruple the traffic. Compute this before you launch an A/B test, not after you stare at a dashboard.

> **Where it breaks:** peeking. If you check an A/B test every day and stop when p < 0.05, your real false-positive rate is far above 5%. Fix the sample size in advance, or use a sequential method designed for repeated looks (Evan Miller's "How not to run an A/B test" is the clearest short explanation).

## Build (60 min)

### Step 1: run the lab

```bash
uv run python labs/week_11/day_051_evaluation_strategy.py
```

(About a minute.) The script uses [`evalkit.py`](../../../labs/week_11/evalkit.py) and compares two models trained on the Month 1 data: a **champion** (logistic regression) and a **challenger** (gradient boosting). You may substitute your Month 2 PyTorch model: the toolkit needs only arrays of labels and scores.

If you have not generated the dataset yet, `load_ci_runs()` creates and caches it on first use. The numbers below are from one reference run; yours should match closely (the seeds are fixed) but latencies in later days will not.

### Step 2: read the numbers

**Intervals.** Test split: 4,000 rows, failure rate 0.221, shipping threshold 0.2.

| Model | AUC [95% CI] | Recall at 0.2 [95% CI] | PR-AUC |
| --- | --- | --- | --- |
| Champion (logistic regression) | 0.7140 [0.6941, 0.7330] | 0.698 [0.667, 0.728] | 0.4579 |
| Challenger (gradient boosting) | 0.7047 [0.6844, 0.7233] | 0.692 [0.660, 0.722] | 0.4365 |

**Is the challenger different?** (challenger minus champion)

| Test | Result |
| --- | --- |
| Paired bootstrap, ΔAUC | −0.0094, 95% CI [−0.0162, −0.0026], p = 0.008 |
| DeLong, ΔAUC | −0.0094, SE 0.0036, p = 0.009 |
| McNemar at 0.2 | only champion right: 207; only challenger right: 211; p = 0.8834 |

Three tests, three honest readings. The two AUC tests agree with each other (as they should): the champion's *ranking* is slightly but really better. McNemar finds nothing: at the shipping threshold the two models make wrong decisions in a balanced pattern (accuracy 0.6200 vs 0.6210). The correct summary is not "champion wins" but "the ranking difference is 0.009 AUC, real, and too small to change decisions at this threshold". Whether to care is a product question.

**Winner flips on small test sets.** The lab draws random subsets of the test set and checks which model wins:

| Test-set size | Challenger "wins" | Median ΔAUC | 5–95% range of ΔAUC |
| --- | --- | --- | --- |
| 200 | 28% | −0.0079 | [−0.0336, +0.0165] |
| 500 | 17% | −0.0089 | [−0.0257, +0.0050] |
| 1,000 | 9% | −0.0093 | [−0.0196, +0.0018] |
| 2,000 | 1% | −0.0094 | [−0.0147, −0.0029] |

On a 200-row test set the challenger wins more than a quarter of the time even though it is the worse model. If you ever pick a "best" model on a few hundred rows, you are mostly picking noise. (The 4,000-row row is a single draw with no spread, which is why the lab prints a degenerate range there.)

**Slices.** Champion AUC by `runner_os` (overall 0.7140):

| runner_os | n | AUC [95% CI] | vs overall |
| --- | --- | --- | --- |
| macos | 424 | 0.6700 [0.6111, 0.7358] | −0.0440 |
| ubuntu | 2,954 | 0.6961 [0.6710, 0.7193] | −0.0179 |
| windows | 622 | 0.7467 [0.7040, 0.7852] | +0.0326 |

and by `language`, where python (345 rows) scores 0.6384 [0.5701, 0.7091]: its whole interval sits below the overall 0.7140, which makes it the one slice worth a closer look, while go (988 rows, 0.6704, interval [0.6295, 0.7194]) is lower but its interval still contains the overall value. Note also that slices differ in their *base rate* (windows runs fail 33.9% of the time, dependabot 32.3%), so slice metrics are not directly comparable without that context.

**The slice lottery.** Twenty random groups of about 200 rows have, by construction, no real difference from the overall population. Yet the worst has AUC 0.617 against 0.714 overall, five of the twenty are more than 0.03 below, and one has an interval entirely below the overall value. Slice reports find real problems *and* manufacture imaginary ones. That is why the lab's `slice_report` blanks metrics below a minimum size, and why a slice you act on should have a plausible *reason* (python builds in this data really are different), not just a low number.

**Golden set.** The lab builds a golden set of 150 rows (25 per runner-OS × outcome cell), version hash `dffb3cb789a3`. Its AUC is 0.711 [0.623, 0.789] against the full test's 0.714. The interval is wide because 150 rows is small, and its positive rate is 0.50 against the population's 0.22: it is stratified, not representative. Use it to catch regressions, not to estimate production performance.

**Offline vs "online".** The Month 1 generator can produce a drifted "next year" (Day 53 explains how). Treating it as an online stand-in, the champion and challenger score:

| Data | Model | AUC | Brier | ECE | Mean score | Actual rate | Flagged at 0.2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Offline (held-out test) | champion | 0.7140 | 0.1510 | 0.0122 | 0.2238 | 0.2205 | 0.4675 |
| Offline (held-out test) | challenger | 0.7047 | 0.1533 | 0.0114 | 0.2234 | 0.2205 | 0.4635 |
| Drifted year | champion | 0.7075 | 0.1972 | 0.0525 | 0.2803 | 0.3328 | 0.6570 |
| Drifted year | challenger | 0.6990 | 0.2001 | 0.0572 | 0.2765 | 0.3328 | 0.6587 |

Read the champion's rows. **AUC** barely moves (0.714 → 0.708): the model still *ranks* runs about as well. But the Brier score (mean squared error of the probabilities) worsens from 0.151 to 0.197, expected calibration error (ECE) grows from 0.012 to 0.053, the model underestimates the failure rate (mean score 0.280 vs actual 0.333), and the share of runs flagged at the fixed threshold jumps from 47% to 66%. Anything that consumes the probability, or counts alerts per day, changes even though AUC says nothing happened. Choose offline metrics that match how the output is *used*.

**Planning the online test.** `required_n_two_proportions` gives examples per arm at 80% power and α = 0.05:

| Baseline | New | n per arm |
| --- | --- | --- |
| 0.50 | 0.55 | 1,565 |
| 0.50 | 0.60 | 388 |
| 0.60 | 0.65 | 1,471 |
| 0.90 | 0.92 | 3,213 |
| 0.20 | 0.21 | 25,583 |

Detecting a one-point lift on a 20% base rate needs about 25,600 examples per arm. Many ML improvements are that small. If your service handles a few hundred decisions a day, you cannot A/B test it to significance in any reasonable time, and should say so instead of reading noise.

### Step 3: apply it to your own model

1. Open `day_051_evaluation_strategy.py` and replace the champion's scores with your Month 2 model's (any array of probabilities for the same test rows). Which of today's conclusions survive?
2. Write the *decision rule* you would use to promote a challenger: which metric, what margin, on which slices, with what interval condition. Keep it to five lines in `ml-lab/journal/day-051.md`. Day 54 turns it into code.

### Extension tasks

1. Add a bootstrap interval for the *difference in recall at the shipping threshold* between two models, and compare it with the McNemar result. Why can recall differ while accuracy does not?
2. Make the golden set larger (50 per cell) and measure how its interval narrows. How does that compare with the 1/√n rule?
3. Add a minimum-size rule to the slice report that also requires *both* classes to have at least 20 rows. Which of today's slices does it change?

## Reflect (15 min)

### Check your understanding

1. Two models have overlapping 95% intervals on the same test set. Does that mean their difference is not significant?
2. The challenger is significantly worse by AUC (p ≈ 0.009) but McNemar gives p = 0.88. Is that a contradiction?
3. You evaluate 40 slices and find one "significantly" worse at p = 0.03. Why should you hesitate?
4. Your golden set's accuracy is 96%. What can you conclude about production accuracy?
5. Offline AUC is unchanged after a data shift, but the alert volume doubled. What changed, and which metric would have shown it?

<details>
<summary>Answers</summary>

1. No. The models are scored on the same rows, so their errors are positively correlated; the interval on the *difference* (paired bootstrap or DeLong) is typically narrower than the two separate intervals suggest. Overlap is a conservative, indirect test.
2. No. They test different things. AUC measures ranking over all thresholds; McNemar measures decisions at one threshold. A model can rank slightly worse overall and still make equally many errors at the threshold you ship.
3. With 40 slices and α = 0.05 you expect about two "significant" results by chance (the multiple-comparisons problem). Check the slice size, correct for the number of slices or treat the finding as a hypothesis, and look for a causal story.
4. Almost nothing. A golden set is curated, not a random sample, so its class balance and difficulty differ from production. It detects regressions on cases you care about.
5. Calibration shifted: the same scores now map to different failure frequencies, or the score distribution moved so more rows cross the fixed threshold. Brier score, ECE, mean score vs actual rate, or the flag rate would show it; AUC cannot.

</details>

### Journal prompt

In `ml-lab/journal/day-051.md`: *"Which decision did I last make on the strength of a single metric on a small set? How would I now check it, and what would change my mind?"* Then write your five-line promotion rule from Step 3.

### Study with NotebookLM

Add to your Week 11 notebook:

- this session file,
- [`evalkit.py`](../../../labs/week_11/evalkit.py) and [`day_051_evaluation_strategy.py`](../../../labs/week_11/day_051_evaluation_strategy.py) (upload the files),
- Raschka, [*Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning*](https://arxiv.org/abs/1811.12808), and Evan Miller, [*How Not To Run An A/B Test*](https://www.evanmiller.org/how-not-to-run-an-ab-test.html) (as URLs).

Prompts to run:

1. "Explain the bootstrap to a software engineer who knows load testing. What assumptions does it make, and when does it fail?"
2. "When is McNemar's test the right choice for comparing two classifiers and when is a paired bootstrap better?"
3. "List five ways an offline metric can mislead about online performance, with an example of each."

## Stretch goals (optional)

- Implement the *unpaired* bootstrap on the difference of two AUCs and show how much wider the interval is than the paired one.
- Add a calibration plot (reliability diagram) to the lab and compare the offline and drifted curves.
- Read the chapter on sample ratio mismatch in Kohavi, Tang and Xu's *Trustworthy Online Controlled Experiments* and list three causes you could check in a model-serving A/B test (Day 54 implements the check).

## Further reading

- Efron, B. (1979). *Bootstrap methods: another look at the jackknife.* Annals of Statistics.
- DeLong, E., DeLong, D., Clarke-Pearson, D. (1988). *Comparing the areas under two or more correlated receiver operating characteristic curves.* Biometrics.
- Sun, X. and Xu, W. (2014). *Fast implementation of DeLong's algorithm for comparing the areas under correlated ROC curves.* IEEE Signal Processing Letters.
- Dietterich, T. (1998). *Approximate statistical tests for comparing supervised classification learning algorithms.* Neural Computation.
- Kohavi, R., Tang, D., Xu, Y. (2020). *Trustworthy Online Controlled Experiments.* Cambridge University Press.
- scikit-learn, [Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html).

## New terms

**Offline evaluation**, **online evaluation**, **feedback loop**, **bootstrap**, paired bootstrap, **DeLong's test**, **McNemar's test**, discordant pairs, **slice**, **golden set**, **power**, **minimum detectable effect**, multiple comparisons, **Brier score**, **expected calibration error (ECE)**
