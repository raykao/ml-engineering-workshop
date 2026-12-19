# Day 4 — pandas and exploratory data analysis

> **Month 1 · Week 1 · Session 4 of 120** · ~2 hours
> **Prerequisites:** Day 3 (arrays, dtypes, boolean masks, axis-wise reductions)
> **You will leave with:** fluency with pandas DataFrames for real analysis, a complete exploratory data analysis (EDA) of the continuous integration (CI) runs dataset with six saved plots, and a list of findings (including one suspicious column) that will shape every model you build this month.

## Learning objectives

- **Use** pandas DataFrames and Series to load, inspect, filter, group and aggregate tabular data.
- **Choose** appropriate dtypes (categoricals, datetimes, nullable values) and explain the memory and correctness benefits.
- **Analyze** distributions, skew, missing data and class imbalance, and say what each implies for modelling.
- **Compare** groups with `groupby`/`agg` and interpret failure rates with their sample sizes.
- **Evaluate** a correlation critically: distinguish correlation from causation, and question whether a feature would be available when the prediction is made.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 1–3 |
| 0:10–0:50 | Learn | DataFrames, dtypes, missing data, groupby, distributions, correlation vs causation, imbalance, plotting |
| 0:50–1:45 | Build | Full EDA of the CI dataset, eight steps, six plots |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. What's the result shape of `X.mean(axis=0)` when `X.shape == (20000, 3)`, and what does it mean
   in machine learning (ML) terms?
2. Why does a single missing value turn a NumPy integer array into `float64`?
3. You computed yesterday that off-hours runs fail 25.5% of the time vs 20.5% in daytime. Name two
   different explanations for that gap.
4. What was the failure rate in the CI dataset, and why does it make accuracy misleading?

<details>
<summary>Answers</summary>

1. `(3,)`: one mean per feature (column).
2. The missing marker `NaN` (not a number) only exists for floating-point types.
3. For example: night runs are a different *mix* of work (scheduled jobs, dependency bumps,
   rushed fixes) that fails more; or something about the infrastructure is worse at night
   (maintenance windows, fewer warm caches). EDA can show the gap; it can't tell you which
   explanation is true by itself.
4. About 22%. A model that always predicts "pass" scores ~78% accuracy without learning anything.

</details>

## Learn (40 min)

### Why EDA comes before modelling

**Exploratory data analysis (EDA)** is the systematic first look at a dataset: what's in it,
what's broken, what's surprising, and what's suspicious. Experienced practitioners spend far
more time here than beginners expect, because almost every serious ML failure traces back to
something visible in the data: a mislabelled class, a column that leaks the answer, a population
that shifted. The infra analogy is reading the logs and dashboards *before* you change a
production system. You don't tune what you haven't observed.

EDA has a deliverable: a short written list of findings and the modelling decisions they imply.
Friday's week challenge is exactly that report.

### DataFrames and Series

**pandas** is the standard Python library for tabular data. Two core types:

- A **Series** is a one-dimensional labelled array: values (a NumPy or Arrow array) plus an
  **index** (row labels).
- A **DataFrame** is a table: an ordered collection of Series (columns) that share one index.
  Each column has its own dtype, which is the big difference from a 2-D NumPy array.

```python
df = load_ci_runs()                  # pandas.DataFrame, 20,000 rows x 19 columns
df["runner_os"]                      # a Series (one column)
df[["lines_added", "failed"]]        # a DataFrame (list of columns)
df.loc[df["runner_os"] == "windows", "failed"].mean()    # boolean mask + column, by label
df.iloc[:5]                          # first 5 rows, by position
df.assign(churn=df["lines_added"] + df["lines_deleted"])  # new column, returns a new frame
```

Under the hood each column is an array, so everything from Day 3 applies: vectorized operations
are fast, Python loops over rows (`iterrows`) are slow, and boolean masks select rows.

**pandas 3 note.** This course uses pandas 3.x, which changed two defaults you'll notice if you
read older tutorials. String columns now get a dedicated **`str` dtype** instead of the generic
`object` dtype, so `df.dtypes` shows `str`. And **Copy-on-Write** is always on: anything derived
from a DataFrame behaves like a copy, so the old `SettingWithCopyWarning` and the Day 3 "write
through a view" surprise no longer happen with pandas objects. Use `df.loc[mask, col] = value`
to modify a frame.

### dtypes: make them honest

The first EDA step is checking that every column has the dtype its meaning implies:

| Meaning | Good dtype | Why |
| --- | --- | --- |
| Count or measurement | `int64` / `float64` | Arithmetic works |
| A label from a small fixed set (`runner_os`, `language`) | **`category`** | Stores small integer codes plus a lookup table: less memory, faster groupby, and the set of valid values is explicit |
| A point in time | **`datetime64`** | `.dt.hour`, `.dt.to_period("M")`, time-range filtering, resampling |
| Yes/no with possible missing values | `float64` with `NaN`, or nullable `boolean` | Distinguishes "no" from "unknown" |

In the lab, converting the four string columns to `category` cuts memory from 3.6 MB to 2.5 MB.
On a 200-million-row production table, the same change is the difference between fitting in random-access memory (RAM)
or not.

### Missing data

Missing values (`NaN`, `None`, `NaT` for times) are information. Ask three questions:

1. **How much?** `df.isna().sum()`. A column that's 90% missing is a different problem from one
   that's 1% missing.
2. **Why?** Missing because a sensor failed at random is harmless. Missing because of something
   related to the outcome (the cache service was down, which *also* causes failures) is a
   signal. Compare the target rate for missing vs non-missing rows.
3. **What will you do?** Drop rows, fill (**impute**) with a constant or median, or keep
   "missing" as its own category. That decision belongs inside the model pipeline (Day 15),
   because the same rule has to apply at prediction time.

### groupby, value_counts, describe

Three tools do most of the work:

```python
df["runner_os"].value_counts(normalize=True)      # share of each value
df.describe()                                     # count, mean, std, min, quartiles, max per numeric column
df.groupby("runner_os", observed=True)["failed"].agg(runs="size", failures="sum", failure_rate="mean")
```

`groupby` is split–apply–combine: split rows into groups by a key, apply an aggregation to each,
combine into a table. It's `GROUP BY` in SQL (Structured Query Language). Always look at the
group sizes next to the rates: a 40% failure rate from 10 runs is noise; from 3,000 runs it's a
finding. (`observed=True` limits the output to category values that actually occur.)

A useful derived number is **lift**: a group's rate divided by the overall rate. Lift 1.48 means
"48% more likely to fail than an average run".

### Distributions and skew

`describe()` shows `lines_added` has mean 52 but median 23 and max 4,614. When the mean is far
above the median, a few huge values are pulling it up: the distribution is **right-skewed**
(long tail to the right). **Skewness** is a number that measures this: about 0 for symmetric data,
greater than about 1 for strongly right-skewed data.

Code churn, latencies, file sizes, request counts and prices are almost always right-skewed.
Many models (especially linear ones, Day 10) behave better when you compress the tail with a
**log transform**. `np.log1p(x)` computes `log(1 + x)`, which handles zeros. In the lab it brings
`lines_added` skew from 11.5 to 0.17. Tree-based models (Day 14) don't care about skew, because
they only use the order of values.

### Class imbalance

**Class imbalance** means one label is much rarer than the other. Here 22% of runs fail. Fraud,
outages and security incidents are far more extreme (often under 1%). Consequences you'll handle
later: accuracy becomes misleading (Day 1, Day 12), splits must preserve the ratio
(**stratified** splits, Day 11), and the decision threshold becomes a business choice (Day 12).
EDA's job today is to measure it and write it down.

### Correlation is not causation

The **Pearson correlation coefficient** measures how well two variables fit a straight line:
+1 perfectly increasing, −1 perfectly decreasing, 0 no *linear* relationship. Correlating each
feature with the 0/1 target is a quick screen for useful features. Keep three cautions in mind:

- **Correlation isn't causation.** Dependabot branches fail more, but that doesn't mean
  Dependabot breaks builds; dependency updates do, and they mostly arrive on Dependabot branches.
  A **confounder** is a third variable that drives both.
- **Linear only.** A correlation near 0 can hide a strong curved relationship, and one outlier can
  create a large correlation.
- **Too good to be true is a smell.** If one feature predicts the target almost perfectly, the
  most likely explanation isn't that you've found a law of nature. It's that the feature contains
  information about the outcome that you wouldn't have at prediction time. Ask: **"is this
  value known at the moment we need to make the prediction?"** You'll meet one of these in the
  lab. The full treatment (name, causes, how to detect and prevent it) is Day 11.

### Plotting: matplotlib and seaborn

**matplotlib** is the low-level plotting library: figures, axes, lines, bars. **seaborn** builds
statistical plots on top of it from DataFrames in one call (`histplot`, `countplot`, `barplot`,
`heatmap`). The pattern used in every lab:

```python
fig, ax = plt.subplots(figsize=(7, 3.5))
sns.histplot(data=df, x="build_duration_sec", hue="failed", stat="density", common_norm=False, ax=ax)
ax.set_title("...")
fig.savefig("output/plot.png", dpi=110, bbox_inches="tight")
plt.close(fig)
```

Saving plots to files (rather than only showing them) makes your EDA reproducible from a script,
reviewable in a pull request (PR) and usable in a report. `matplotlib.use("Agg")` selects a
non-interactive backend so the script also runs in CI with no display.

Which plot for which question:

| Question | Plot |
| --- | --- |
| How is one numeric column distributed? | Histogram (`histplot`), on a log scale if skewed |
| How many of each category? | `countplot` |
| Does a rate differ by group? | Bar chart of the group rates, with the overall rate as a reference line |
| Does a numeric column separate the classes? | Overlaid histograms by class (`hue=`), normalized per class |
| Which numeric columns move together? | Correlation `heatmap` |

## Build (55 min)

The reference solution is
[`labs/week_01/day_004_eda.py`](../../../labs/week_01/day_004_eda.py), tested by
[`labs/week_01/test_day_004.py`](../../../labs/week_01/test_day_004.py). Write your own
`notebooks/day_004_eda.py` in `ml-lab`, cell by cell in VS Code. Run the reference with:

```bash
uv run python labs/week_01/day_004_eda.py
```

It saves six plots to `labs/week_01/output/` (ignored by Git). In `ml-lab`, save yours to an
`output/` folder and add `output/` to `.gitignore`.

### Step 1 — First look (5 min)

Load the data with `load_ci_runs()`. Print the shape, a count of dtypes, and the first three rows
transposed (`df.head(3).T` is much easier to read for wide tables).

Expected (first lines):

```text
20,000 rows x 19 columns
int64             12
str                4
float64            2
datetime64[us]     1
```

Read the transposed rows. Every column describes one CI run: what changed (`lines_added`,
`files_changed`, `tests_changed`, `dependency_update`), who changed it (`author_tenure_days`,
`author_recent_failures`), where it ran (`repo`, `language`, `runner_os`, `branch_type`), when
(`timestamp`, `hour_of_day`, `day_of_week`), the environment (`repo_flaky_tests`, `cache_hit`),
`build_duration_sec`, and the target `failed`.

### Step 2 — Honest dtypes (5 min)

Convert `repo`, `language`, `runner_os` and `branch_type` to `category`, and compare
`df.memory_usage(deep=True).sum()` before and after. Use the `timestamp` column's `.dt` accessor
to find the time range and the number of runs and failure rate per month.

Expected:

```text
memory: 3.6 MB -> 2.5 MB after converting 4 string columns to category
runner_os categories: ['macos', 'ubuntu', 'windows']
time range: 2026-01-01 -> 2026-12-31
runs per month: 1549-1744, monthly failure rate: 20.4%-23.3%
```

**What just happened?** One year of data, fairly even volume, and a failure rate that's stable
month to month. Write that down: on Day 15 you'll split by time, and a stable rate means a time
split won't change the class balance much.

### Step 3 — The target (5 min)

Count passes and failures with `value_counts()` and `value_counts(normalize=True)`. Plot a
`countplot` and save it as `day_004_class_balance.png`.

Expected:

```text
         runs  share
failed
0       15568  0.778
1        4432  0.222
```

Finding #1: **class imbalance**, 22.2% failures. Any metric you report must beat the 77.8%
"always pass" baseline before it means anything.

### Step 4 — Summary statistics and skew (8 min)

Run `describe()` on the numeric columns. Compare mean and median (`50%`) for each. Then compute
skewness before and after `np.log1p` for `lines_added`, `lines_deleted`, `files_changed` and
`author_tenure_days`, and plot raw vs log histograms of `lines_added` side by side
(`day_004_lines_added_skew.png`).

Expected (excerpt):

```text
                           mean    50%      std   min     max
lines_added              51.983   23.0  115.111   0.0  4614.0
lines_deleted            32.175   11.0   90.582   0.0  6697.0
...
                    skew_raw  skew_log1p
lines_added           11.502       0.172
lines_deleted         27.278       0.256
files_changed          0.617      -0.395
author_tenure_days     1.907      -0.996
```

Finding #2: **`lines_added` and `lines_deleted` are heavily right-skewed**; `log1p` makes them
roughly symmetric. Note that `author_tenure_days` over-corrects to −1.0 after the log: a log
transform isn't automatically right for every column. Look at the plot to decide.

### Step 5 — Missing data (8 min)

Write `missing_report(df)` that lists columns with missing values, with counts and percentages.
Then compare the failure rate for `cache_hit` = hit, miss and unknown (missing). Hint: map 1.0 →
`"hit"`, 0.0 → `"miss"`, then `fillna("unknown")`.

Expected:

```text
           n_missing  pct_missing
cache_hit       1440          7.2
            runs  failures  failure_rate   lift
cache_hit
miss        3723       938         0.252  1.137
unknown     1440       333         0.231  1.044
hit        14837      3161         0.213  0.961
```

Finding #3: **`cache_hit` is missing for 7.2% of runs**, and those runs fail at 23.1%, between
hits (21.3%) and misses (25.2%). Missing here isn't obviously harmful, but it isn't neutral
either, so keep "unknown" as its own category rather than silently dropping 1,440 rows.

### Step 6 — Failure rate by group (10 min)

Write `failure_rate_by(df, column)` returning runs, failures, failure rate and lift per value,
sorted by rate. Apply it to `runner_os`, `branch_type` and `language`, and plot the three as bar
charts with a dashed line at the overall rate (`day_004_failure_rate_by_group.png`). Then plot the
failure rate by `hour_of_day` (`day_004_failure_rate_by_hour.png`).

Expected (excerpt):

```text
            runs  failures  failure_rate   lift
runner_os
windows     3075      1009         0.328  1.481
macos       1999       482         0.241  1.088
ubuntu     14926      2941         0.197  0.889

              runs  failures  failure_rate   lift
branch_type
dependabot    2974       938         0.315  1.423
feature      12014      2613         0.217  0.981
release        995       184         0.185  0.834
main          4017       697         0.174  0.783
...
failure rate 22:00-05:59: 25.5% vs 06:00-21:59: 20.5%
```

Finding #4: **failure rate varies a lot by group.** Windows runners fail 1.5× as often as
average and Dependabot branches 1.4×; `main` and `release` are the most stable. Late-night runs
(22:00–05:59) fail more. Remember the group sizes: macOS has only about 2,000 runs, so its rate is
less certain than Ubuntu's (Day 9 shows how to put an interval on it).

### Step 7 — Correlation (7 min)

Correlate every numeric column (including `build_duration_sec`) with `failed` using
`df[cols].corrwith(df["failed"])`, sorted by absolute value. Save a correlation heatmap of all
numeric columns (`day_004_correlation_heatmap.png`).

Expected (top and bottom):

```text
build_duration_sec       -0.761
author_recent_failures    0.127
dependency_update         0.108
lines_added               0.094
...
hour_of_day              -0.028
day_of_week               0.011
```

Two things stand out. Most features are only weakly correlated with failure (|r| ≤ 0.13), which
is normal: failure depends on many factors together. And `hour_of_day` has almost no *linear*
correlation (−0.028), even though Step 6 showed a clear late-night effect. The relationship isn't
a straight line in hour number (hours 22 and 2 are close in time but far apart as numbers), so
correlation misses it.

Then there's `build_duration_sec` at −0.761, six times stronger than anything else.

### Step 8 — One column is too good to be true (7 min)

For each numeric column, find the best accuracy you can get with a single rule of the form
"predict failure if `x <= t`" (or `x > t`). The reference `best_threshold_accuracy` tries the 1st
to 99th percentiles as thresholds in one broadcast, which is Day 3 in action. Then plot
`build_duration_sec` by outcome with `hue="failed"` (`day_004_build_duration_by_class.png`).

Expected:

```text
baseline (always 'pass'): 77.8%
                        threshold  accuracy  gain_over_baseline
build_duration_sec           97.2     0.959               0.180
cache_hit                     1.0     0.779               0.001
author_recent_failures        4.0     0.779               0.001
dependency_update             1.0     0.778               0.000
repo_flaky_tests              4.0     0.778               0.000
QUESTION: would we know build_duration_sec at the moment we want to predict?
```

A single `if build_duration_sec <= 97.2` rule gets 95.9% accuracy. No other column alone beats
the baseline by more than 0.1 points. Median duration is 61 s for failed runs and 173 s for passed
runs, and the histogram shows two almost separate humps.

Finding #5: **`build_duration_sec` separates the classes almost perfectly. Suspicious.** Before
celebrating, go back to Day 1's problem framing: we want to predict failure *before or as the run
starts*, so we can reorder or warn. Is the build duration known at that moment? Think about why
failed builds might be short. Write your answer in the journal; don't use this column in a model
until Day 11, where this goes from "suspicious" to a full diagnosis.

Run the tests when you're done:

```bash
uv run pytest labs/week_01/test_day_004.py -q
```

## Reflect (15 min)

### Check your understanding

1. Why convert `runner_os` to `category`? Give two reasons.
2. A column is missing for 7% of rows. What should you compare before deciding to drop those rows?
3. `lines_added` has mean 52 and median 23. What does that tell you about its distribution, and
   what transform might help a linear model?
4. Group A has a 40% failure rate from 12 runs; group B has 30% from 3,000 runs. Which finding is
   stronger, and why?
5. `hour_of_day` has correlation −0.03 with failure, but the hourly bar chart shows a clear effect.
   How can both be true?
6. Dependabot branches fail 31.5% of the time. Does that mean switching off Dependabot would
   reduce failures? What would you check?
7. Why is a feature with 96% single-threshold accuracy a warning sign rather than good news here?

<details>
<summary>Answers</summary>

1. Less memory (small integer codes instead of repeated strings), faster `groupby`, and an
   explicit set of valid values (an unknown value becomes obvious).
2. The target rate (and other columns' distributions) for missing vs non-missing rows. If they
   differ, missingness carries information, and dropping rows biases the data.
3. Right-skewed (a long tail of very large changes pulls the mean up). `log1p` compresses the tail.
4. Group B. With 12 runs, 40% is 5 failures; a few runs either way changes the rate a lot.
   Always read rates next to counts.
5. Pearson correlation only measures *linear* relationships. The effect is concentrated in
   certain hours (late night), not a steady trend from hour 0 to hour 23.
6. Not necessarily: correlation isn't causation. Dependabot branches are mostly dependency
   updates, so the likely cause is the update itself. Check the failure rate of
   `dependency_update == 1` runs on non-Dependabot branches: if it's about as high as
   Dependabot's, the update is the driver, not the bot.
7. Real failure predictors are usually weak individually. Near-perfect separation usually means
   the feature encodes the outcome. Here duration is only known after the run finishes, and
   failed runs stop early. (Day 11 names and fixes this.)

</details>

### Journal prompt

In `ml-lab/journal/day-004.md`, list your five findings in one sentence each, with the number
that supports each one. Then answer: *"Which of these would change what I do on a real CI
platform tomorrow, without any ML at all?"* (Good EDA often pays off before a model exists.)

### Study with NotebookLM

Add to your Week 1 notebook:

- this session file,
- the pandas [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html) guide and
  the pandas 3.0 [release notes](https://pandas.pydata.org/docs/whatsnew/v3.0.0.html) (as web URLs).

Prompts to run:

1. "Create a study guide for this session: key terms, the five EDA findings with their numbers, and
   three practice questions."
2. "Using only the pandas 3.0 release notes, what changed about string dtypes and Copy-on-Write,
   and how would code written for pandas 2 break?"
3. "Give me three new examples, from domains other than CI, of a feature that correlates strongly
   with an outcome but would not be known at prediction time."

## Stretch goals (optional)

- Compute the failure rate for each `runner_os` × `branch_type` combination with
  `pd.crosstab(df.runner_os, df.branch_type, values=df.failed, aggfunc="mean")` and plot it as a
  heatmap. Are Windows Dependabot runs worse than either effect alone suggests?
- Check whether Dependabot's high rate is explained by `dependency_update`: group by
  `[df.branch_type == "dependabot", "dependency_update"]` and compare failure rates. How many of
  the four possible combinations actually occur, and what does that tell you?
- Visit [Spurious Correlations](https://www.tylervigen.com/spurious-correlations) and pick your
  favourite. Write one sentence on what a confounder or coincidence would explain it.

## Further reading

- pandas, [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html), [Categorical data](https://pandas.pydata.org/docs/user_guide/categorical.html) and [Working with missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html).
- pandas, [What's new in 3.0.0](https://pandas.pydata.org/docs/whatsnew/v3.0.0.html). String dtype and Copy-on-Write.
- W. McKinney, [*Python for Data Analysis*, 3rd edition](https://wesmckinney.com/book/) (free online). By the creator of pandas; chapters 5, 7 and 10 cover today.
- seaborn, [User guide and tutorial](https://seaborn.pydata.org/tutorial.html).
- T. Vigen, [Spurious Correlations](https://www.tylervigen.com/spurious-correlations).

## New terms

exploratory data analysis (EDA), pandas, Series, index, DataFrame, `str` dtype, Copy-on-Write, category (categorical dtype), datetime64, impute, groupby, lift, right-skewed, skewness, log transform, stratified split, Pearson correlation coefficient, confounder, matplotlib, seaborn
