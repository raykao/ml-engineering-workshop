# Day 53 — Drift and monitoring: data drift vs concept drift, PSI and KS tests, Evidently

> **Month 3 · Week 11 · Session 53 of 120** · ~2 hours
> **Prerequisites:** Day 50 (metrics and prediction logging), Day 51 (intervals and calibration), Day 52 (schemas)
> **You will leave with:** PSI, KS and chi-square drift checks implemented from scratch, a feel for how noisy they are at small sample sizes, a demonstration that drift in the inputs and drift in the *meaning* of the inputs are different problems, and a working knowledge of Evidently's current API.

## Learning objectives

- **Distinguish** data drift, prediction drift, label (prior) drift and concept drift, and say which of them can be detected without labels.
- **Implement** the Population Stability Index (PSI) and run Kolmogorov–Smirnov (KS) and chi-square tests; **explain** how each behaves with large and small samples.
- **Choose** thresholds and windows deliberately, and **quantify** the false-alarm rate of checking many features.
- **Explain** what Evidently reports and why its numbers can disagree with PSI.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:45 | Learn | Kinds of drift, PSI, KS, chi-square, windows, Evidently |
| 0:45–1:40 | Build | Run the lab; tabulate drift; test noise; build a concept-drift counter-example |
| 1:40–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Which metrics from Day 50 would you alert on first for a model service that has just been deployed, before labels arrive?
2. Why is "p < 0.05" a poor alert rule when you have a million requests a day?
3. In Kubernetes terms: what is the equivalent of a model whose *dependencies* changed meaning while the process kept running healthily?

<details>
<summary>Answers</summary>

1. Request rate, errors, latency (the RED metrics), plus the distribution of the model's *outputs* and the share of missing or out-of-range inputs. They need no labels.
2. With large n, any trivial difference is "statistically significant". You alert on the *size* of the shift (effect size), possibly gated by significance.
3. A healthy pod serving the wrong answers: an upstream API changed units or semantics. Readiness probes cannot see it; only monitoring the data and the outcomes can.

</details>

## Learn (35 min)

### Why models decay

A model is a frozen summary of the relationship between inputs and outcomes *at training time*. The world moves on. "Drift" is the umbrella term for the ways that relationship stops holding. Write the joint distribution as P(X, y) = P(X) · P(y | X) and the vocabulary falls out:

| Name | What changes | Detectable without labels? | CI example |
| --- | --- | --- | --- |
| **Data drift** (covariate shift) | P(X): the inputs | Yes | The team moves to Windows runners; commits get bigger |
| **Prediction drift** | The distribution of the model's *scores* | Yes | Share of runs flagged jumps from 47% to 66% |
| **Label drift** (prior shift) | P(y): the outcome rate | Only with labels | Failure rate rises from 22% to 33% |
| **Concept drift** | P(y \| X): the relationship | **No** | The CI system starts retrying flaky dependency updates; the same inputs now fail less often |

The important asymmetry: the first two can be measured from the request stream. **Concept drift cannot** — every input and output statistic can look perfect while the model becomes wrong. Only labels (or a proxy that arrives sooner) reveal it. That is why a monitoring plan needs both *input* checks (cheap, immediate, ambiguous) and *outcome* checks (authoritative, delayed, often sparse).

Not all drift hurts. A shift in an input the model barely uses may be harmless, while a tiny shift in a heavily weighted feature may matter a lot. Drift statistics are **symptoms to investigate**, not verdicts.

### The Population Stability Index (PSI)

PSI comes from credit-risk scoring and measures how much a distribution moved. For a **reference** sample (for example the training data) and a **current** sample:

1. Cut the reference feature into bins — conventionally ten, at the reference deciles.
2. Compute the fraction of each sample in each bin: rᵢ and cᵢ.
3. PSI = Σ (cᵢ − rᵢ) · ln(cᵢ / rᵢ).

It is a symmetric divergence summed over bins; zero means identical histograms. Empty bins would give ln(0), so fractions are clipped at a tiny epsilon (1e-4 in the lab). For a categorical feature use the categories as bins. The common rule of thumb — below 0.1 stable, 0.1–0.25 worth watching, above 0.25 significant shift — is **an industry convention from credit scoring, not a statistical law**. It deserves calibration against your own data, and Step 3 below shows why.

Properties worth knowing: PSI is *not* a hypothesis test (no p-value); it depends on the number of bins and the binning scheme; and the bins must be derived from the *reference* only (otherwise the same feature gets different bins each day).

### The KS test and the chi-square test

The **two-sample Kolmogorov–Smirnov (KS) test** compares two samples of a numeric feature through the largest vertical gap D between their empirical cumulative distribution functions; it returns D and a p-value under the null that both samples come from the same distribution. It needs no binning and is sensitive to any shape change, but it is designed for continuous data: on tied, discrete values (counts, hours) the exact p-value is unreliable and the asymptotic one is slightly conservative. For **categorical** features use a **chi-square test** of independence on the 2 × k table (dataset × category).

These return p-values, and p-values answer "could this be sampling noise?", not "does this matter?". With a large sample both tests will flag shifts too small to care about; with a small one they will miss big ones. Pair a *significance* signal with an *effect size* (PSI, D, Wasserstein distance) and require both, or alert on the effect size alone.

### Windows and reference data

Choosing the comparison is half the work:

- **Reference:** the training set (answers "has the world moved since I trained?") or the previous window (answers "did something change *recently*?"). Using the training set as reference gives a persistent alert once drift has happened; a rolling reference notices *change* but can slowly follow a degrading signal without ever alerting.
- **Window size:** big enough for stable statistics, small enough to react. Step 3 puts numbers on this.
- **Seasonality:** compare Monday with Monday, not with Sunday.

### Evidently

**Evidently** is an open-source Python library that computes dataset- and column-level drift reports and test suites and renders them as HTML or exports JSON. It is a convenient way to get reference-vs-current reports without writing the statistics yourself, and its default choices are worth knowing:

- Numeric columns: normalised **Wasserstein distance**, flagged when it exceeds 0.1. Categorical (and low-cardinality) columns: **Jensen–Shannon distance**, threshold 0.1. A dataset-level result such as `DriftedColumnsCount` flags the share of drifted columns (default share 0.5).
- The current API (verified against 0.7.23 and the docs quickstart, <https://docs.evidentlyai.com/quickstart_ml.md>) looks like this:

```python
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

definition = DataDefinition(numerical_columns=[...], categorical_columns=[...])
reference = Dataset.from_pandas(ref_df, data_definition=definition)
current = Dataset.from_pandas(cur_df, data_definition=definition)

snapshot = Report([DataDriftPreset()]).run(current, reference)
snapshot.dict()          # or .json(), or .save_html("report.html")
```

Older tutorials use `Report(metrics=[DataDriftPreset()])` and `report.run(reference_data=..., current_data=...)`; that is the older API (it now lives under `evidently.legacy`) and is not what the current documentation shows.

> **Not executed in the course venv:** Evidently is **not installed** in this workshop's environment. Version 0.7.23 declares `pandas>=1.3.5` with no upper bound, but importing it under pandas 3 fails (`ImportError: cannot import name 'infer_dtype_from_object' from 'pandas.core.dtypes.common'`, raised from `evidently/legacy/tests/data_integrity_tests.py`), and this course uses pandas 3. So Evidently does not yet work with pandas 3 as of this writing. [`evidently_demo.py`](../../../labs/week_11/evidently_demo.py) is the code for a throwaway virtual environment with pandas 2; the numbers in Step 4 came from that. Re-check when you read this: if a newer Evidently supports pandas 3, you can `uv add evidently` and run the demo directly.

> **In production:** whichever library computes it, a drift check should become a **metric** (Day 50's Prometheus histograms and gauges, one series per feature) with an alert, and a dashboard linking to a report for investigation. An HTML report nobody opens is not monitoring.

## Build (60 min)

### Step 1: reference versus drifted data

```bash
uv run python labs/week_11/day_053_drift.py
```

(About a minute.) `labs.common.data.load_ci_runs()` is the reference ("last year"); `load_ci_runs(drifted=True)` is the same CI system a year later, with a different runner-OS mix (55/15/30 vs 75/15/10 ubuntu/macos/windows), commits about 1.6× larger and a higher base failure rate. [`drift.py`](../../../labs/week_11/drift.py) computes the statistics. A real run printed (abridged to the informative rows):

| Feature | Kind | PSI | Verdict | Test p-value |
| --- | --- | --- | --- | --- |
| `runner_os` | categorical | 0.2902 | ALERT | chi-square ≈ 0 |
| `branch_type` | categorical | 0.2313 | watch | ≈ 0 |
| `dependency_update` | numeric (0/1) | 0.1841 | watch | KS ≈ 8e-321 |
| `lines_deleted` | numeric | 0.1074 | watch | ≈ 2e-158 |
| `lines_added` | numeric | 0.0524 | ok | KS ≈ 1e-50 |
| `files_changed` | numeric | 0.0437 | ok | ≈ 3e-56 |
| `tests_changed` | numeric | 0.0119 | ok | ≈ 1e-18 |
| `day_of_week` | numeric | 0.0016 | ok | 0.86 |
| the other seven | — | ≈ 0 | ok | ≥ 0.87 |

Verdict counts: 11 ok, 3 watch, 1 ALERT. Three observations:

- **Statistical significance and effect size disagree.** `lines_added` has a PSI of 0.052 ("ok") but a KS p-value of 1e-50. With tens of thousands of rows, KS sees a real shift; PSI judges it small. Both are right about different questions.
- **A control.** Splitting the *unchanged* data in two halves gives a max PSI of 0.0057 and one feature (`author_tenure_days`, p = 0.0065) below 0.05. A single p-value below 0.05 among 15 features is expected by chance.
- **Missing data moved nowhere.** `cache_hit` is missing in 7.2% of rows in both datasets: missing-rate belongs in the table next to the distribution statistics (Day 52 validates it; here it is tracked).

### Step 2: how noisy are these statistics?

PSI's rules of thumb assume enough data. The lab draws windows of `lines_added` from the *same* distribution as the reference (200 draws each) and reports what the statistics do when nothing has changed:

| Window n | Median PSI | 95th percentile PSI | P(KS p < 0.05) |
| --- | --- | --- | --- |
| 50 | 0.1938 | 0.5836 | 0.025 |
| 100 | 0.0847 | 0.1871 | 0.030 |
| 500 | 0.0166 | 0.0354 | 0.030 |
| 2,000 | 0.0037 | 0.0070 | 0.015 |
| 10,000 | 0.0004 | 0.0008 | 0.000 |

With **no drift at all**, a 50-row window has a *median* PSI of 0.19 — squarely in "watch" and sometimes past the 0.25 "alert" line — and the 95th percentile is 0.58. With 500 rows the 95th percentile (0.035) is below 0.1. PSI on small windows is mostly noise. The KS false-positive rate stays near the nominal 5% or below at every n, which is what a test is designed to do, but note what happens to its **power**. Subsampling the *drifted* data:

| Window n | Median PSI | 5th percentile PSI | P(KS p < 0.05) |
| --- | --- | --- | --- |
| 50 | 0.2461 | 0.1059 | 0.170 |
| 100 | 0.1428 | 0.0530 | 0.260 |
| 500 | 0.0680 | 0.0378 | 0.920 |
| 2,000 | 0.0557 | 0.0433 | 1.000 |
| 10,000 | 0.0526 | 0.0474 | 1.000 |

The `lines_added` shift is real (about PSI 0.05 with a lot of data) but KS only detects it 17% of the time at n = 50 and 26% at n = 100. Compare the two n = 50 rows: a window from the *unchanged* data has a median PSI of 0.19, while one from the drifted data has 0.25, barely higher, because **PSI measured on a small window is biased upwards** and the noise swamps the signal. The practical rules are: size your windows (hundreds to thousands of rows per window), or use more bins only when you have more data; do not put an absolute PSI threshold on a tiny window; and aggregate (for example a daily window) before alerting.

**Multiple testing.** A model has 15 features. Take 200 pairs of 1,000-row windows from unchanged data: on average 0.30 features per pair have p < 0.05, and **25% of windows have at least one false alarm**. A per-feature p < 0.05 alert across dozens of features pages you constantly. (PSI ≥ 0.1 never fired in those windows.) Options: use effect-size thresholds, correct for multiplicity (Bonferroni, Benjamini–Hochberg), or alert on a *dataset-level* summary ("at least N features above threshold") the way Evidently's `DriftedColumnsCount` does.

### Step 3: concept drift is invisible to input monitoring

The lab then builds the counter-example. Baseline model on the reference test set: AUC 0.7140, mean score 0.224, failure rate 0.221.

| Scenario | AUC | Mean score | Actual failure rate | Max feature PSI |
| --- | --- | --- | --- | --- |
| Baseline | 0.7140 | 0.224 | 0.221 | — |
| (a) Real data drift (the drifted year) | 0.7075 | 0.280 | 0.333 | large (Step 1) |
| (b) Injected concept drift | 0.6466 | 0.224 | 0.171 | **0.0000** |

For (b) the lab takes the *same rows* and changes only the labels: for dependency-update runs (793 of them) the failure rate falls from 0.329 to 0.078, as if CI had started retrying flaky dependency updates. Every input is untouched, so **every feature statistic and the score distribution are exactly zero by construction**, and yet AUC falls by 0.067. No input monitor can see this. Only labels reveal it, which is why you need an outcomes pipeline and an alert on delayed quality metrics (Day 54 uses them as a retraining trigger).

Case (a) shows the opposite lesson: the inputs moved massively but AUC fell only 0.007. The model's *ranking* survived; its **calibration** did not (mean score 0.280 vs actual 0.333 — see Day 51). Drift in inputs is neither necessary nor sufficient for a quality problem.

**Prediction drift** is the label-free middle ground. In (a) the score distribution has PSI 0.2193 and KS D = 0.1945 versus baseline, and the share of runs flagged at 0.2 rose from 0.468 to 0.657. It is cheap, it is model-aware, and it caught the shift. It would not have caught (b).

### Step 4: Evidently (throwaway environment)

If you want to run it, make a separate virtual environment with pandas 2 and run the demo there (do **not** add it to the course environment):

```bash
uv venv labs/week_11/output/evvenv --python 3.12
uv pip install --python labs/week_11/output/evvenv/bin/python "pandas<3" evidently
labs/week_11/output/evvenv/bin/python labs/week_11/evidently_demo.py
```

In the reference run (pandas 2.3.3, evidently 0.7.23) the default drift preset reported **7 of 15 columns drifted** (share 0.467, just under the 0.5 dataset threshold):

| Column | Method | Value | Flagged (> 0.1) |
| --- | --- | --- | --- |
| `lines_deleted` | Wasserstein (normed) | 0.2164 | yes |
| `files_changed` | Wasserstein (normed) | 0.2114 | yes |
| `lines_added` | Wasserstein (normed) | 0.1346 | yes |
| `tests_changed` | Wasserstein (normed) | 0.1104 | yes |
| `runner_os` | Jensen–Shannon | 0.1867 | yes |
| `branch_type` | Jensen–Shannon | 0.1681 | yes |
| `dependency_update` | Jensen–Shannon | 0.1506 | yes |

Compare with Step 1. Evidently flags `lines_added` (0.135) while our PSI called it "ok" (0.052); PSI called `lines_deleted` "watch" while Evidently calls it the *biggest* shift. Different metrics weight different aspects of a distribution (PSI sees the decile histogram; normalised Wasserstein sees roughly how far probability mass moved along the value axis relative to the reference spread). Neither is wrong. The lesson is to **pick your metrics and thresholds on purpose**, validate them with a drift you know happened, and not treat a library's defaults as ground truth.

Pass only the model's *input columns* to Evidently. An early run that included the `timestamp` column reported it as a drifted text column — the dates are, trivially, different — which inflated the drifted-column share.

### Extension tasks

1. Change PSI to use 20 bins. How do the Step 2 numbers change at n = 100?
2. Add a **Wasserstein** distance (`scipy.stats.wasserstein_distance`) normalised by the reference standard deviation, and reproduce Evidently's `lines_added` value approximately.
3. Design the monitoring job: which statistics per feature, what window, which reference, which thresholds, which pager vs ticket. Write it as a table in your journal. Then say how Day 50's Prometheus metrics would carry it.

## Reflect (15 min)

### Check your understanding

1. Which of data, prediction, label and concept drift can you detect without ground-truth labels?
2. `lines_added` has PSI 0.05 and a KS p-value of 1e-50. Is the feature drifting?
3. Why is PSI on a 50-row window unreliable, and what would you do about it?
4. You monitor 200 features with per-feature KS tests at α = 0.05 every day. What happens, roughly?
5. The inputs and the score distribution are unchanged, but AUC fell from 0.71 to 0.65. Name the kind of drift and a way to find it.

<details>
<summary>Answers</summary>

1. Data drift and prediction drift. Label drift and concept drift need labels (or a delayed proxy).
2. Yes, there is a statistically detectable shift (KS), but it is *small* by the PSI measure. Whether it matters depends on how much the model relies on that feature; check feature importance (Day 55) and the effect on quality before acting.
3. Small samples give very noisy bins and a positive bias; stable statistics need hundreds to thousands of rows per window. Use larger or aggregated windows, or alert on a persistent signal over several windows.
4. You would see about 10 false alarms a day on average (200 × 0.05), so the alerts are meaningless. Use effect-size thresholds, multiplicity corrections or a dataset-level aggregate.
5. Concept drift: the relationship between inputs and outcome changed. Monitor delayed labels or a faster proxy, slice by suspected segments (for example dependency updates) and compare outcome rates over time.

</details>

### Journal prompt

In `ml-lab/journal/day-053.md`: *"For the model I care most about, what would concept drift look like, how long until I would have the label, and what is my fastest proxy?"* Include your monitoring-job table from the extension task.

### Study with NotebookLM

Add to your Week 11 notebook:

- this session file,
- [`drift.py`](../../../labs/week_11/drift.py), [`day_053_drift.py`](../../../labs/week_11/day_053_drift.py) and [`evidently_demo.py`](../../../labs/week_11/evidently_demo.py) (upload the files),
- the [Evidently documentation](https://docs.evidentlyai.com/) and Gama et al., [*A Survey on Concept Drift Adaptation*](https://dl.acm.org/doi/10.1145/2523813) (as URLs).

Prompts to run:

1. "Contrast PSI, KS, Wasserstein and Jensen–Shannon for drift detection: what each is sensitive to and when each fails."
2. "Which concept-drift adaptation strategies fit a model whose labels arrive 30 days late?"
3. "Why does covariate shift hurt a misspecified model more than a well-specified one?"

## Stretch goals (optional)

- Implement the **Page–Hinkley** or **CUSUM** change detector on the daily error rate and compare its detection delay with a fixed-threshold alert.
- Add a *multivariate* drift check: train a classifier to distinguish reference from current rows and use its AUC as a drift score. What does it catch that per-feature tests do not?
- Emit your drift table as Prometheus gauges using the Week 10 metrics module and write the alert rule.

## Further reading

- Gama, J. et al. (2014). *A survey on concept drift adaptation.* ACM Computing Surveys.
- Rabanser, S., Günnemann, S., Lipton, Z. (2019). *Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift.* NeurIPS.
- Quiñonero-Candela, J. et al. (2009). *Dataset Shift in Machine Learning.* MIT Press.
- [Evidently documentation](https://docs.evidentlyai.com/).
- [SciPy `ks_2samp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html).

## New terms

**Data drift**, **covariate shift**, **prediction drift**, **label drift**, **concept drift**, **Population Stability Index (PSI)**, **Kolmogorov–Smirnov (KS) test**, **chi-square test**, **Wasserstein distance**, **Jensen–Shannon distance**, **Evidently**, reference window, multiple testing
