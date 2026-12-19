# Day 9 — Probability and statistics for ML

> **Month 1 · Week 2 · Session 9 of 120** · ~2 hours
> **Prerequisites:** Day 4 (the continuous integration (CI) runs dataset, distributions in pandas) and Day 8 (optimization)
> **You will leave with:** failure rates per runner OS with bootstrap confidence intervals, a Bayes'-rule answer to "the alert fired, is the build really bad?", and a feel for how sample size controls uncertainty.

## Learning objectives

- **Describe** data with random variables and the Bernoulli, binomial, normal and log-normal distributions, and compute their expectation and variance.
- **Calculate** conditional probabilities, test for independence, and **apply** Bayes' rule to a base-rate problem.
- **Explain** likelihood and maximum likelihood estimation, the idea behind almost every ML loss function.
- **Demonstrate** the law of large numbers and the central limit theorem by simulation.
- **Construct** bootstrap confidence intervals for a rate and for a difference between two rates, and **predict** how their width changes with sample size.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 8 |
| 0:10–0:50 | Learn | Distributions, conditional probability, Bayes, likelihood, LLN, CLT, confidence intervals, bootstrap |
| 0:50–1:45 | Build | Simulate, estimate failure rates with confidence intervals, Bayes for alerts, CI width vs n |
| 1:45–2:00 | Reflect | Check your understanding, journal, NotebookLM |

## Warm-up (10 min)

1. Write the gradient descent update rule and say in words what each symbol means.
2. Your loss goes down smoothly but very slowly. What's the first hyperparameter you'd change, and
   which way?
3. What is an epoch? If you have 20,000 examples and a batch size of 100, how many updates are in
   one epoch?
4. Why does a mini-batch gradient work at all, when it only looks at a small slice of the data?

<details>
<summary>Answers</summary>

1. $\theta_{t+1} = \theta_t - \eta \nabla L(\theta_t)$: the new parameters are the old ones minus the
   learning rate times the gradient of the loss.
2. The learning rate. Increase it, carefully, watching for oscillation or divergence.
3. One full pass over the training data. 20,000 / 100 = 200 updates.
4. The full gradient is an *average* of per-example gradients. A random mini-batch's average is an
   unbiased but noisy estimate of it, in the same way a poll estimates an election. Today explains
   why such estimates work and how to measure how noisy they are.

</details>

## Learn (40 min)

### Why an ML engineer needs statistics

Two reasons, and both are practical.

1. **Models are probabilistic.** A classifier outputs $P(\text{fail} \mid \text{features})$, a
   probability. An LLM (large language model) outputs a probability distribution over the next
   token and *samples* from it. Loss functions come from probability theory (Day 10).
2. **Every measurement is a sample.** Your test-set accuracy, the failure rate of Windows runners, an
   LLM eval score on 200 prompts: each is an estimate from a finite sample, with noise. If you
   can't put an error bar on it, you can't tell whether model B really beats model A. This is the
   single most common mistake in ML evaluation, and the skill you build today returns in Day 12
   (metrics), Day 51 (evaluation strategy) and every LLM eval you'll write in Phase 2.

For visual intuition, keep Brown University's interactive [*Seeing Theory*](https://seeing-theory.brown.edu/)
open in a tab while you read.

### 1. Random variables and distributions

A **random variable** is a quantity whose value comes from a random process: whether the next CI
run fails, how many lines it adds, how long it takes. Its **distribution** says which values are
possible and how likely each is.

**Bernoulli: one yes/no outcome.** A single CI run fails ($X = 1$) with probability $p$, or passes
($X = 0$) with probability $1 - p$. In the dataset $p \approx 0.22$. This is the distribution of
every binary label you'll ever predict.

**Binomial: count of successes in $n$ independent tries.** If you run 50 builds a day, the number
that fail follows a Binomial(50, 0.22). It averages 11 a day, but some days are worse. How likely
is a day with 20 or more failures? About 0.3%. You'll compute it exactly and by simulation, and the
two agree.

**Normal (Gaussian): the bell curve.** Defined by its mean $\mu$ (mu, the centre) and standard
deviation $\sigma$ (sigma, the spread). About 68% of values fall within $\mu \pm \sigma$ and 95%
within $\mu \pm 1.96\sigma$. Measurement noise and averages of many things tend to be normal
(section 6 explains why).

**Log-normal: a variable whose logarithm is normal.** Many things that grow by multiplication are
log-normal: file sizes, request latencies, salaries, and the dataset's `lines_added`. On Day 4 you
saw its long right tail: a median of 24 lines but a maximum of 4,614. Take the log, and the
histogram becomes a tidy bell curve. That's why you'll **log-transform** skewed features like this
before feeding them to a linear model (Day 10, Day 15).

> **Infra analogy.** You already think in distributions: you report p50/p95/p99 latency precisely
> because latency is skewed (roughly log-normal) and its mean hides the tail. **Where it breaks:**
> for ML you also need to reason about the distribution of an *estimate*, like a failure rate, not
> just of the raw data. That's sections 6 and 7.

### 2. Expectation, variance and standard deviation

The **expectation** (or expected value, or mean) is the probability-weighted average:

$$\mathbb{E}[X] = \sum_x x \, P(X = x)$$

*Read it as:* "add up each possible value times its probability."

The **variance** is the expected squared distance from the mean, and the **standard deviation** is
its square root, which puts it back in the original units:

$$\operatorname{Var}(X) = \mathbb{E}\big[(X - \mathbb{E}[X])^2\big], \qquad \sigma = \sqrt{\operatorname{Var}(X)}$$

*Read it as:* "variance is the average squared surprise; standard deviation is a typical surprise."

**By hand.** For a Bernoulli($p$): $\mathbb{E}[X] = 1 \cdot p + 0 \cdot (1 - p) = p$. Its variance
is $p(1 - p)$, which for $p = 0.22$ is $0.1716$, so $\sigma \approx 0.414$. For a Binomial($n$, $p$),
the sum of $n$ independent Bernoullis, the mean is $np = 11$ and the variance is
$np(1 - p) = 8.58$, so a typical day has $11 \pm 2.9$ failures.

You already used both on Day 6: standardization subtracts the mean and divides by the standard
deviation.

### 3. Conditional probability and independence

**Conditional probability** narrows the world to the cases where something is known:

$$P(A \mid B) = \frac{P(A \text{ and } B)}{P(B)}$$

*Read it as:* "the probability of $A$ given $B$ is the share of the $B$ cases in which $A$ also
happens."

From the dataset: $P(\text{fail}) = 0.222$, but $P(\text{fail} \mid \text{windows}) = 0.328$. Among
Windows runs, failures are about 50% more common.

Order matters. $P(\text{windows} \mid \text{fail}) = 0.228$ is a completely different question:
"what share of failures are on Windows?" Confusing $P(A \mid B)$ with $P(B \mid A)$ has a name, the
*prosecutor's fallacy*, and it causes real damage in alerting, medicine and courts.

Two events are **independent** if knowing one tells you nothing about the other: $P(A \mid B) =
P(A)$, or equivalently $P(A \text{ and } B) = P(A)\,P(B)$. Failure and Windows are not independent:
$P(\text{fail and windows}) = 0.0505$, but $0.222 \times 0.154 = 0.0341$. Features that aren't
independent of the label are exactly the ones a model can learn from.

Independence is also a modelling *assumption* everywhere in ML. You assume training examples are
**i.i.d.** (independent and identically distributed): each is drawn separately, from the same
distribution as the data the model will see in production. When that breaks (the data drifts, or
runs from the same pull request leak across train and test), models quietly fail. That's Day 11 and
Day 53.

### 4. Bayes' rule and the base-rate trap

**Bayes' rule** flips a conditional probability around:

$$P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$$

*Read it as:* "the probability of the cause given the evidence equals how likely the evidence is
under that cause, times how common the cause was to begin with, divided by how common the evidence
is overall."

Here's why it matters. Suppose you build a "risky build" alert. It catches 80% of truly bad builds
(its **sensitivity**, or true positive rate) and fires on only 10% of good builds (its **false
positive rate**). It sounds good. The alert fires. What's the chance the build is really bad?

**By hand, with counts.** Suppose 5% of builds are truly bad (the **base rate**, or **prior**). Take
1,000 builds:

| | Alert fires | Alert silent | Total |
| --- | --- | --- | --- |
| Truly bad (5%) | 40 (80% of 50) | 10 | 50 |
| Good (95%) | 95 (10% of 950) | 855 | 950 |
| Total | **135** | 865 | 1,000 |

Of 135 alerts, 40 are real: $40 / 135 \approx 0.30$. **Seven out of ten alerts are false alarms**,
even though the alert "is 80% accurate". In Bayes' notation:

$$P(\text{bad} \mid \text{alert}) = \frac{0.8 \times 0.05}{0.8 \times 0.05 + 0.1 \times 0.95} = \frac{0.04}{0.135} \approx 0.296$$

The answer, the **posterior**, depends heavily on the prior:

| Base rate $P(\text{bad})$ | $P(\text{bad} \mid \text{alert})$ |
| --- | --- |
| 1% | 0.075 |
| 5% | 0.296 |
| 22% | 0.693 |
| 50% | 0.889 |

> **In production.** This is the base-rate trap, and you've lived it: a security scanner or anomaly
> detector with a "low" false positive rate that still floods the on-call channel, because real
> incidents are rare. The same arithmetic decides whether an ML classifier's alerts are usable.
> On Day 12 you'll meet the same idea as *precision*, which is literally $P(\text{bad} \mid
> \text{alert})$, and learn why it collapses on rare classes even when other metrics look great.

3Blue1Brown's [Bayes' theorem lesson](https://www.3blue1brown.com/lessons/bayes-theorem) draws
exactly this table as a picture. It's worth 15 minutes.

### 5. Likelihood and maximum likelihood

So far you've gone from a known $p$ to data. ML goes the other way: from data to parameters.

The **likelihood** of a parameter value is the probability of the observed data *if* that value
were true. Windows runners had $k = 1009$ failures in $n = 3075$ runs. For a candidate failure rate
$p$, with independent runs:

$$\mathcal{L}(p) = p^{k} (1 - p)^{n - k}, \qquad \log \mathcal{L}(p) = k \log p + (n - k)\log(1 - p)$$

*Read it as:* "the likelihood of $p$ is the probability of seeing exactly these failures and
passes if the true rate were $p$." You use the log because products of thousands of small
probabilities underflow to zero, while sums of logs don't. The log doesn't move the peak.

**Maximum likelihood estimation (MLE)** picks the parameter that makes the data most probable. Set
the derivative of $\log \mathcal{L}$ to zero (Day 8):

$$\frac{k}{p} - \frac{n - k}{1 - p} = 0 \quad\Rightarrow\quad \hat{p} = \frac{k}{n} = \frac{1009}{3075} = 0.328$$

*Read it as:* "the most likely failure rate is the observed failure rate." Reassuring, not
surprising. The hat on $\hat{p}$ marks it as an *estimate*.

That result is obvious; the *method* is what matters. Training a model is maximum likelihood with
far more parameters: choose the weights that make the training labels most probable. **Minimizing
log loss is exactly maximizing the Bernoulli log-likelihood**, and minimizing mean squared error
is maximum likelihood under Gaussian noise. You'll show both tomorrow. An LLM's pre-training loss
is the same idea: maximize the log-likelihood of the next token.

### 6. Sampling, the law of large numbers and the central limit theorem

You almost never see the whole population: all builds ever, all users, all prompts. You see a
**sample**, compute a **statistic** from it (a mean, a rate, an accuracy), and use it as an
estimate. Two theorems tell you how much to trust it.

**The law of large numbers (LLN):** as the sample grows, the sample average converges to the true
expectation. In the lab, a simulated stream of runs with $p = 0.22$ gives running failure rates of
0.000 after 10 runs, 0.180 after 100, and 0.213 after 10,000. It gets there, but slowly, and the
early estimates are wild.

**The central limit theorem (CLT):** averages of many independent values are approximately normal,
*whatever the shape of the original distribution*, with a spread that shrinks like $1/\sqrt{n}$:

$$\bar{X}_n \;\approx\; \mathcal{N}\!\left(\mu,\; \frac{\sigma^2}{n}\right), \qquad \text{SE} = \frac{\sigma}{\sqrt{n}}$$

*Read it as:* "the mean of $n$ draws is approximately normal, centred on the true mean, with
standard deviation $\sigma/\sqrt{n}$." That standard deviation *of an estimate* has its own name:
the **standard error (SE)**.

In the lab you'll average $n$ random values of the very skewed `lines_added`. For $n = 1$ the
histogram is the raw, lopsided distribution (skew 8.2). By $n = 30$ it's much more symmetrical, and
by $n = 200$ it's nearly a bell curve, with a spread of 8.77, matching the theory's 8.78.

The $\sqrt{n}$ is the most important number in experimental design. **To halve your uncertainty,
you need four times as much data.** Going from 100 to 400 eval examples buys you half the error bar;
going to 10,000 buys you a tenth.

3Blue1Brown has a [lesson on the CLT](https://www.3blue1brown.com/lessons/clt) with beautiful
animations of exactly this.

### 7. Confidence intervals

A point estimate alone ("Windows fails 32.8% of the time") hides how sure you are. A **confidence
interval (CI)** gives a range. A 95% CI is built by a procedure that captures the true value in 95%
of repeated samples. Informally: "the data are consistent with any value in here." (Careful: in
this course "CI" usually means continuous integration. Context tells you which; in this file, "CI
runs" are builds and a bare "CI" is an interval.)

For a proportion, the CLT gives the textbook (Wald) interval:

$$\hat{p} \pm 1.96 \sqrt{\frac{\hat{p}(1 - \hat{p})}{n}}$$

*Read it as:* "the estimate, plus or minus about two standard errors."

**By hand.** Windows: $\hat{p} = 0.328$, $n = 3075$. The SE is $\sqrt{0.328 \times 0.672 / 3075}
\approx 0.0085$, so the CI is $0.328 \pm 0.017 = [0.312, 0.345]$.

Now the trick: an interval of width $2 \times 1.96 \times \sqrt{p(1-p)/n}$ shrinks like $1/\sqrt{n}$.
With $p = 0.22$:

- 50 samples give a width of about ±0.11. An "eval" on 50 examples can't tell 0.22 from 0.30.
- 1,000 samples give about ±0.026.
- 20,000 samples give about ±0.006.

### 8. The bootstrap

The formula above works for a simple proportion. What about a median, a ROC-AUC (Day 12), the
difference between two models' scores, or an LLM judge's average rating? Deriving a formula for
each is hard. The **bootstrap** replaces the math with computation:

1. Take your sample of $n$ values.
2. Draw $n$ values from it **with replacement**: a *resample*. Some values appear twice, some not at
   all.
3. Compute the statistic on the resample.
4. Repeat 2,000 times. The middle 95% of those 2,000 statistics (the 2.5th to 97.5th percentiles)
   is your 95% CI.

```mermaid
flowchart LR
    S["Sample<br/>(n runs)"] --> R1["Resample 1<br/>(n, with replacement)"] --> M1["rate₁"]
    S --> R2["Resample 2"] --> M2["rate₂"]
    S --> R3["…"] --> M3["…"]
    S --> RB["Resample 2,000"] --> MB["rate₂₀₀₀"]
    M1 & M2 & M3 & MB --> P["2.5th and 97.5th<br/>percentiles = 95% CI"]
```

Why does this work? The sample is your best picture of the population. Resampling from it mimics
"what if I'd collected a different sample of the same size?", which is exactly the variability a CI
needs to capture.

For **comparisons**, bootstrap the *difference*. Resample each group, compute rate A minus rate B,
and repeat. If the 95% CI of the difference excludes 0, the gap is unlikely to be noise. In the lab,
Windows minus Ubuntu is $+0.131$, CI $[+0.114, +0.150]$: a real gap.

> **In production.** This is how you should report every eval: "model B's accuracy is 0.84 vs
> 0.82, difference +0.02, 95% CI [−0.01, +0.05]". That interval includes zero, so you haven't shown
> B is better. Anthropic's [*Adding Error Bars to Evals*](https://arxiv.org/abs/2411.00640) makes
> exactly this case for LLM benchmarks. When you build eval gates into GitHub Actions (Day 19) and LLM eval
> suites in Phase 2, use bootstrap intervals, and size your eval sets so the intervals are narrow
> enough to answer your question.

## Build (55 min)

You'll simulate builds, check theory against simulation, apply Bayes' rule, and compute failure
rates with confidence intervals on the real dataset.

**Reference solution:**
[`labs/week_02/day_009_probability_and_statistics.py`](../../../labs/week_02/day_009_probability_and_statistics.py),
with helpers in [`labs/week_02/stats_tools.py`](../../../labs/week_02/stats_tools.py) and tests in
[`labs/week_02/test_stats_tools.py`](../../../labs/week_02/test_stats_tools.py).

Set up as on Day 6, with a seeded generator so your numbers match:

```python
import numpy as np
import pandas as pd
from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import TARGET   # "failed"

rng = np.random.default_rng(42)
df = load_ci_runs()
y = df[TARGET].to_numpy()
```

If you're working in your own `ml-lab` repo rather than a clone of the course repo, load the CSV
you generated on Day 4 with `pd.read_csv` instead. Your simulated numbers will match only if you
make the same random calls in the same order as the reference script.

### Step 1 — Binomial: simulate a day of builds (6 min)

Simulate 100,000 days of 50 builds each with `rng.binomial(n=50, p=0.22, size=100_000)`. Compare
the mean and variance with $np$ and $np(1-p)$, and estimate $P(\geq 20 \text{ failures})$ both by
simulation and exactly, by summing $\binom{50}{k} p^k (1-p)^{50-k}$ for $k = 20 \ldots 50$
(`math.comb`):

```text
simulated failures/day: mean 11.00 (theory n·p = 11.0), var 8.59 (theory n·p·(1-p) = 8.58)
P(>= 20 failures in a day): simulated 0.0033, exact 0.0031
```

**What just happened?** Simulation and theory agree. When the math gets hard (and in ML it often
does), simulation is a perfectly respectable way to get an answer. A day with 20 failures is a
1-in-300 event *if nothing has changed*. If you see two in a week, something probably has: that's
the logic behind anomaly alerts.

### Step 2 — The law of large numbers (5 min)

Simulate 10,000 runs with `rng.random(10_000) < 0.22`, compute the running failure rate with
`np.cumsum(flips) / np.arange(1, 10_001)`, and plot it on a log x-axis with the true value as a
dashed line:

```text
after     10 runs: estimated failure rate 0.000
after    100 runs: estimated failure rate 0.180
after  1,000 runs: estimated failure rate 0.179
after 10,000 runs: estimated failure rate 0.213
```

Open `output/day009_lln.png`. **What just happened?** After 10 runs you'd have concluded "this
never fails". The estimate converges, but small samples are wild, and even 1,000 runs leaves you
about 0.04 off. Section 7's intervals quantify exactly this.

### Step 3 — A log-normal feature (6 min)

Take `lines_added` for non-Dependabot runs (the generator gives Dependabot a different, uniform
size) and with more than 0 lines. Compare the mean and median, then the mean and standard deviation
of `np.log(lines)`:

```text
lines_added: mean 58.1, median 24, max 4,614 -> mean >> median means right skew
log(lines_added): mean 3.19, std 1.32  (generator used mu=3.2, sigma=1.3 before rounding down)
```

Plot both histograms side by side, with a normal curve over the log version
(`output/day009_lognormal.png`). **What just happened?** You recovered the parameters the data
generator used. A mean more than twice the median is the fingerprint of a right-skewed
distribution. On the log scale, the data are well described by just two numbers.

### Step 4 — Conditional probability on real data (6 min)

```python
win = (df["runner_os"] == "windows").to_numpy()
p_fail, p_win = y.mean(), win.mean()
p_fail_given_win = y[win].mean()        # restrict to Windows rows, then average
p_win_given_fail = win[y == 1].mean()   # restrict to failures, then average
```

Print them, check Bayes' rule, and check independence:

```text
P(fail) = 0.222   P(windows) = 0.154
P(fail | windows) = 0.328   P(windows | fail) = 0.228
Bayes check: P(windows|fail)·P(fail)/P(windows) = 0.328
independence check: P(fail and windows) = 0.0505 vs P(fail)·P(windows) = 0.0341  -> not independent
```

**What just happened?** "Conditioning on B" is just "filter to the B rows". Bayes' rule computed
$P(\text{fail} \mid \text{windows})$ from the reverse conditional, and it matches the direct count.

### Step 5 — "The alert fired. Is the build really bad?" (8 min)

Write `bayes_posterior(prior, sensitivity, false_positive_rate)`:

```python
def bayes_posterior(prior, sensitivity, false_positive_rate):
    evidence = sensitivity * prior + false_positive_rate * (1 - prior)   # P(alert)
    return sensitivity * prior / evidence
```

Tabulate it for priors 1%, 5%, 22% and 50%, with sensitivity 0.8 and a false positive rate of 0.1.
Then check the 5% case by simulating 200,000 builds:

```python
bad = rng.random(200_000) < 0.05
alert = np.where(bad, rng.random(bad.size) < 0.8, rng.random(bad.size) < 0.1)
print(alert.sum(), bad[alert].mean())
```

Expected:

```text
 base rate P(bad)  P(bad | alert)
             0.01           0.075
             0.05           0.296
             0.22           0.693
             0.50           0.889
simulation, prior 5%: alerts fired 26,760, of which truly bad 0.295
```

**What just happened?** The same alert is nearly useless when bad builds are rare (1 real alert in
13) and quite trustworthy when they're common. Before you trust any classifier's alerts, ask what
the base rate is.

### Step 6 — Likelihood (5 min)

Write `bernoulli_log_likelihood(p, successes, n)` using `np.log` and `np.log1p(-p)` (an accurate
$\log(1-p)$). Evaluate it on a grid of 981 values of $p$ from 0.01 to 0.99 for the Windows runs and
find the peak:

```text
windows: 1009 failures in 3075 runs; log-likelihood is maximized at p = 0.328 (= k/n = 0.328)
```

Plot it (`output/day009_likelihood.png`). **What just happened?** The likelihood peaks at the
sample proportion, as the calculus predicted. Notice how sharply it falls away: with 3,075 runs,
values of $p$ far from 0.328 make the data astronomically unlikely. A sharper peak means a more
confident estimate, which is another view of the narrow confidence interval you'll compute in Step 8.

### Step 7 — The central limit theorem (6 min)

From the non-Dependabot `lines` array, draw 20,000 random samples of size $n$ for
$n \in \{1, 5, 30, 200\}$ and average each one:

```python
means = lines[rng.integers(0, len(lines), size=(20_000, n))].mean(axis=1)
```

Plot a histogram for each $n$ and print the standard deviation of the means against
$\sigma/\sqrt{n}$:

```text
n=  1: std of sample mean 122.05 (theory sigma/sqrt(n) = 124.19), skew 8.22
n=  5: std of sample mean  54.59 (theory sigma/sqrt(n) =  55.54), skew 4.32
n= 30: std of sample mean  23.02 (theory sigma/sqrt(n) =  22.67), skew 2.06
n=200: std of sample mean   8.77 (theory sigma/sqrt(n) =   8.78), skew 0.78
```

Open `output/day009_clt.png`. **What just happened?** The spread shrinks exactly like
$1/\sqrt{n}$. The shape turns into a bell, but slowly for such a skewed variable: even at $n = 30$
some skew remains (skewness 0 means symmetrical). "$n = 30$ is enough for the CLT" is a rule of
thumb that fails for heavy-tailed data, which is one more reason to prefer the bootstrap.

### Step 8 — Failure rate per runner OS, with confidence intervals (10 min)

Write `bootstrap_ci(values, statistic=np.mean, n_boot=2000, confidence=0.95, seed=0)`:

```python
def bootstrap_ci(values, statistic=np.mean, n_boot=2_000, confidence=0.95, seed=0):
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    n = len(values)
    boot = np.array([statistic(values[rng.integers(0, n, size=n)]) for _ in range(n_boot)])
    alpha = (1 - confidence) / 2
    lower, upper = np.quantile(boot, [alpha, 1 - alpha])
    return float(statistic(values)), float(lower), float(upper)
```

Apply it to the `failed` column of each `runner_os` group (`df.groupby("runner_os")`), alongside
the Wald interval from section 7. Then write `bootstrap_diff_ci(a, b)`, which resamples each group
separately and collects `a_resampled.mean() - b_resampled.mean()`, and use it on Windows vs Ubuntu:

```text
runner_os  runs  fail_rate  boot_lo  boot_hi  wald_lo  wald_hi
    macos  1999      0.241    0.222    0.261    0.222    0.260
   ubuntu 14926      0.197    0.190    0.204    0.191    0.203
  windows  3075      0.328    0.312    0.344    0.312    0.345
windows - ubuntu failure rate: +0.131  95% CI [+0.114, +0.150]  -> excludes 0, so the gap is real
```

**What just happened?** The bootstrap and the formula agree to three decimals here, because a
proportion with thousands of samples is the textbook case. The bootstrap's advantage is that the same
eight lines work for *any* statistic. Notice that Ubuntu's interval is the narrowest: it has five
times as many runs as Windows.

### Step 9 — How sample size changes the interval (5 min)

Pretend you only had $n$ runs. For each $n$ in 50, 100, 200, 500, 1,000, 5,000 and 20,000, draw $n$
labels at random from `y` (without replacement), bootstrap a 95% CI, and record its width and
$\text{width} \times \sqrt{n}$:

```text
    n  estimate    lo    hi  width  width*sqrt(n)
   50     0.300 0.180 0.420  0.240          1.697
  100     0.270 0.190 0.360  0.170          1.700
  200     0.225 0.170 0.285  0.115          1.626
  500     0.240 0.204 0.278  0.074          1.655
 1000     0.239 0.213 0.265  0.052          1.644
 5000     0.220 0.209 0.232  0.023          1.626
20000     0.222 0.216 0.227  0.011          1.620
theory: width ≈ 2·1.96·sqrt(p(1-p)/n), so width·sqrt(n) ≈ 1.63
```

Open `output/day009_ci_width.png` (log–log axes). **What just happened?** $\text{width} \times
\sqrt{n}$ is roughly constant, so the width really does shrink like $1/\sqrt{n}$, a straight line
of slope $-\frac{1}{2}$ on the log–log plot. With 50 samples, the estimate of 0.300 is 8 points off
the truth, and the interval honestly says so: it runs from 0.18 to 0.42. Use this table to size eval
sets: decide how narrow an interval you need, then read off $n$.

### Step 10 — Test it (3 min)

```bash
uv run pytest labs/week_02/test_stats_tools.py -q
```

Expected: `6 passed`. The tests check the Bayes hand calculation (0.296), that the bootstrap is
reproducible with a fixed seed, that it agrees with the Wald interval at large $n$, the $1/\sqrt{n}$
shrinkage, that the difference CI detects a real gap, and that the log-likelihood peaks at $k/n$.

Run the whole reference lab with
`uv run python labs/week_02/day_009_probability_and_statistics.py` (about 10 seconds; the
bootstraps dominate).

## Reflect (15 min)

### Check your understanding

1. A Binomial(200, 0.05) counts failures in 200 runs. What are its mean and standard deviation?
2. 2% of production deploys are bad. A canary check flags 90% of bad deploys and 5% of good ones.
   The canary just flagged a deploy. What's the probability it's bad? Use the 1,000-deploys table
   method.
3. What is the difference between $P(\text{fail} \mid \text{windows})$ and $P(\text{windows} \mid
   \text{fail})$? Give a question each one answers.
4. Your new model scores 0.81 accuracy on 100 test examples; the old one scored 0.78. Roughly how
   wide is a 95% CI for each? Can you claim an improvement?
5. How many eval examples do you need to make your confidence interval three times narrower than
   with 500?
6. In your own words, what does the bootstrap do, and why does sampling *with replacement* matter?

<details>
<summary>Answers</summary>

1. Mean $np = 10$. Variance $np(1-p) = 9.5$, so the standard deviation is $\approx 3.08$.
2. Of 1,000 deploys, 20 are bad and 18 of those are flagged. 980 are good and 49 of those are
   flagged. $18 / (18 + 49) \approx 0.27$. Nearly three in four flags are false alarms.
3. $P(\text{fail} \mid \text{windows})$: "If a run is on Windows, how likely is it to fail?" (useful
   for predicting a run's outcome). $P(\text{windows} \mid \text{fail})$: "What share of failures
   happen on Windows?" (useful for deciding where to spend debugging time).
4. Each is about $\pm 1.96\sqrt{0.8 \times 0.2 / 100} \approx \pm 0.08$, so the intervals overlap
   heavily. The +0.03 gap is well within the noise. You can't claim an improvement; you need a
   bigger test set, or a paired comparison on the same examples (Day 51).
5. Width scales like $1/\sqrt{n}$, so you need $3^2 = 9$ times as many: 4,500.
6. It simulates "collecting another sample of the same size" by resampling the data you have, then
   reads the uncertainty off the spread of the recomputed statistic. With replacement, each
   resample differs from the original (some points repeat, others drop out). Without replacement,
   every resample of size $n$ would be the original sample reshuffled, giving the same statistic
   every time and an interval of zero width.

</details>

### Journal prompt

Recall a dashboard metric, alert or A/B comparison at work where someone drew a conclusion from a
change. How many samples was it based on? Would a confidence interval have changed the
conclusion? Write down one metric you'll now report with an error bar.

### Study with NotebookLM

Add these sources to your Week 2 notebook:

- this session file,
- the [*Seeing Theory*](https://seeing-theory.brown.edu/) chapters on probability distributions and
  frequentist inference,
- 3Blue1Brown's [Bayes' theorem](https://www.3blue1brown.com/lessons/bayes-theorem) lesson,
- [*Adding Error Bars to Evals*](https://arxiv.org/abs/2411.00640),
- your journal entry.

Prompts to run:

1. "Give me three base-rate problems from infrastructure (alerts, scanners, canaries) with numbers.
   Make me compute each posterior with a counts table, then check my work."
2. "Quiz me on the difference between the law of large numbers and the central limit theorem. Ask
   follow-ups until I can state both precisely."
3. "Using my sources, explain how I should report the result of comparing two LLMs on a 300-prompt
   eval, including what interval to compute and how to interpret it."

## Stretch goals (optional)

1. **Coverage check.** Take $p = 0.22$ and $n = 50$. Simulate 1,000 samples; for each, compute a
   Wald interval and a bootstrap interval, and count how often each contains 0.22. Is "95%"
   honest at small $n$? Then look up the Wilson interval and try it.
2. **Bootstrap a median.** Compute a 95% bootstrap CI for the median of `build_duration_sec` on
   Windows vs Ubuntu. Cross-check against
   [`scipy.stats.bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html),
   which also offers the more accurate BCa (bias-corrected and accelerated) method.
3. **Rare events.** Compute the failure rate and its bootstrap CI for each `branch_type` and for
   runs with `dependency_update == 1`. Which groups have intervals too wide to say anything
   useful? How many more runs would each need?

## Further reading

- Brown University, [*Seeing Theory*](https://seeing-theory.brown.edu/). Interactive visual
  introduction to probability and statistics; chapters 1–5.
- 3Blue1Brown, [*Probability*](https://www.3blue1brown.com/topics/probability) topic page, especially
  [Bayes' theorem](https://www.3blue1brown.com/lessons/bayes-theorem) and the
  [central limit theorem](https://www.3blue1brown.com/lessons/clt).
- Allen Downey, [*Think Stats*, 3rd edition](https://allendowney.github.io/ThinkStats/). Free, in
  Python, written for programmers. Chapters on distributions, estimation and the bootstrap.
- Diez, Çetinkaya-Rundel and Barr, [*OpenIntro Statistics*](https://www.openintro.org/book/os/).
  Free textbook if you want a full, gentle course.
- Deisenroth, Faisal and Ong, [*Mathematics for Machine Learning*](https://mml-book.github.io/),
  chapter 6 (probability and distributions). Free PDF.
- Evan Miller, [*Adding Error Bars to Evals*](https://arxiv.org/abs/2411.00640) (arXiv, 2024).
  Statistics for LLM evaluation; you'll return to it in Day 51 and Phase 2.

## New terms

random variable, distribution, Bernoulli distribution, binomial distribution, normal (Gaussian)
distribution, log-normal distribution, log transform, expectation, variance, standard deviation,
conditional probability, independence, i.i.d. (independent and identically distributed), Bayes'
rule, prior, posterior, base rate, sensitivity, false positive rate, likelihood, maximum likelihood
estimation (MLE), sample, statistic, law of large numbers (LLN), central limit theorem (CLT),
standard error (SE), confidence interval (CI), bootstrap, resample
