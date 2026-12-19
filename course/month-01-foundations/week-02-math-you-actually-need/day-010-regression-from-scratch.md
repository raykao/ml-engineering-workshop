# Day 10 — Putting it together: regression from scratch

> **Month 1 · Week 2 · Session 10 of 120** · ~2 hours · **Friday: week project**
> **Prerequisites:** Days 6–9 (vectors, matrices, gradient descent, probability and likelihood)
> **You will leave with:** `LinearRegressionGD` and `LogisticRegressionGD` written in pure NumPy, matching scikit-learn's coefficients on synthetic data and on the CI (continuous integration) runs dataset, with loss curves, tests and a Week 2 self-assessment.

## Learning objectives

- **Explain** mean squared error and binary cross-entropy, and **derive** each one from maximum likelihood.
- **Implement** linear regression with the normal equation and with gradient descent, and logistic regression with gradient descent.
- **Verify** a from-scratch model against scikit-learn by comparing coefficients and test metrics.
- **Demonstrate** how feature scaling changes gradient descent's convergence on real data.
- **Assess** your own Week 2 understanding against a checklist and plan what to revisit.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 6–9 |
| 0:10–0:35 | Learn | Consolidation: losses, maximum likelihood, the sigmoid, two ways to fit, one gradient formula |
| 0:35–1:45 | Build | Week project: regression classes from scratch, checked against scikit-learn |
| 1:45–2:00 | Reflect | Check your understanding, Week 2 self-assessment, journal, NotebookLM |

## Warm-up (10 min)

One question from each day this week:

1. (Day 6) Why did you standardize the CI-run features before computing distances?
2. (Day 7) `X` has shape `(16000, 11)` and `w` has shape `(11,)`. What is the shape of `X @ w + b`
   for a scalar `b`, and what does each entry mean if `w` is a model's weights?
3. (Day 8) Gradient descent on your loss oscillates wildly and then returns `NaN`. What do you
   change?
4. (Day 9) What does maximum likelihood estimation do, in one sentence?

<details>
<summary>Answers</summary>

1. Raw features have wildly different scales (tenure in hundreds of days, flags in 0/1), so the
   large-scale columns dominated every distance. Standardizing puts every feature on a comparable
   scale. Today you'll see that it also makes gradient descent converge.
2. `(16000,)`: one score per run, each the dot product of that run's features with the weights,
   plus the bias. That's a linear model's prediction for every row at once.
3. Lower the learning rate. It's diverging. Also check that the features are standardized.
4. It chooses the parameter values that make the observed data most probable.

</details>

## Learn (25 min)

This week you learned four separate tools. Today you'll snap them together into the two most
important models in classical ML, which are also the last layer of nearly every neural network:

```mermaid
flowchart LR
    D6["Day 6<br/>vectors, scaling"] --> M["Model<br/>ŷ = Xw + b"]
    D7["Day 7<br/>matrix multiply"] --> M
    D9["Day 9<br/>likelihood"] --> L["Loss<br/>MSE or log loss"]
    M --> L
    L --> G["Gradient<br/>Xᵀ(error) / n"]
    D8["Day 8<br/>gradient descent"] --> G
    G -->|"update w, b"| M
```

### 1. Two loss functions

**Mean squared error (MSE)** is for **regression**, predicting a number such as a build's duration:

$$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

*Read it as:* "the average squared gap between the truth $y_i$ and the prediction $\hat{y}_i$." By
hand: truths $[3, 5]$ and predictions $[2, 7]$ give $(1^2 + 2^2)/2 = 2.5$. Squaring makes big
misses count a lot more than small ones.

**Binary cross-entropy**, also called **log loss**, is for **binary classification**, predicting
a probability $p_i$ that $y_i = 1$:

$$\text{BCE} = -\frac{1}{n} \sum_{i=1}^{n} \Big[\, y_i \log p_i + (1 - y_i) \log(1 - p_i) \,\Big]$$

*Read it as:* "for each example, take minus the log of the probability the model gave to what
actually happened, then average." Only one of the two terms is active per example: $-\log p_i$ if
it failed, $-\log(1-p_i)$ if it passed. By hand, for a run that really failed ($y = 1$):

| Model's $p$ | Loss $-\log p$ | Verdict |
| --- | --- | --- |
| 0.9 | 0.105 | Confident and right: tiny loss |
| 0.5 | 0.693 | A shrug |
| 0.1 | 2.303 | Confident and wrong: big loss |
| 0.01 | 4.605 | Very confident and wrong: huge loss |

Log loss punishes confident mistakes without limit. That's what you want from a model whose
probabilities people will act on. A useful reference point is the loss of always predicting the
base rate. For the CI data ($p = 0.222$) it's about 0.53. A model is only learning something if it
beats that.

### 2. Where the losses come from: maximum likelihood

On Day 9, maximum likelihood estimated one failure rate. Now let the probability depend on the
features, and the same principle produces both losses.

**Linear regression with Gaussian noise.** Assume $y = \mathbf{w} \cdot \mathbf{x} + b + \text{noise}$,
with the noise normal with standard deviation $\sigma$. The likelihood of one observation is the
bell curve's height at the miss:

$$P(y_i \mid \mathbf{x}_i) \propto \exp\!\left(-\frac{(y_i - \hat{y}_i)^2}{2\sigma^2}\right) \quad\Rightarrow\quad -\log P(y_i \mid \mathbf{x}_i) = \frac{(y_i - \hat{y}_i)^2}{2\sigma^2} + \text{const}$$

*Read it as:* "under Gaussian noise, the negative log-likelihood of an example is its squared error,
scaled, plus a constant." Summing over examples, **maximizing the likelihood is exactly minimizing
MSE.** That's why squared error is the default for regression, and also why it's fragile with
outliers: a Gaussian says huge misses are almost impossible, so it bends over backwards to avoid
them.

**Logistic regression with Bernoulli labels.** Assume each label is a Bernoulli draw with
probability $p_i$ from the model. One example's likelihood is $p_i^{y_i}(1 - p_i)^{1 - y_i}$, and
its negative log is

$$-\log P(y_i \mid \mathbf{x}_i) = -\big[\, y_i \log p_i + (1 - y_i)\log(1 - p_i) \,\big]$$

which is exactly the log-loss term. **Minimizing log loss is maximizing the Bernoulli likelihood.**

The pattern generalizes: pick a probability model for the label, then minimize its negative
log-likelihood. Multi-class classifiers use the categorical version (*cross-entropy*), and an LLM
(large language model) is trained by minimizing the cross-entropy of the next token over a
vocabulary of tens of thousands of tokens or more. Same idea, bigger vocabulary.

### 3. The sigmoid: from a score to a probability

A linear model produces any real number $z = \mathbf{w} \cdot \mathbf{x} + b$, called the **logit**.
To get a probability, squash it with the **sigmoid** (Day 7):

$$p = \sigma(z) = \frac{1}{1 + e^{-z}}$$

*Read it as:* "large positive scores give probabilities near 1, large negative scores give near 0,
and a score of 0 gives exactly 0.5." By hand: $\sigma(-4) = 0.018$, $\sigma(0) = 0.5$,
$\sigma(4) = 0.982$.

The inverse makes the coefficients readable: $z = \log\frac{p}{1-p}$, the **log-odds**. So a
**logistic regression** is a *linear model of the log-odds*. Each weight is "how much the log-odds
of failure rise per unit of this feature". With standardized features, it's per standard deviation.
Raise $e$ to the power of a weight to get an odds multiplier: a weight of 0.3 multiplies the odds by
$e^{0.3} \approx 1.35$.

### 4. Two ways to fit linear regression

**Closed form: the normal equation.** For MSE, calculus gives an exact answer. Add a column of ones
to $X$ for the intercept, call it $A$, and solve

$$A^\top A\,\boldsymbol{\theta} = A^\top \mathbf{y} \quad\Rightarrow\quad \boldsymbol{\theta} = (A^\top A)^{-1} A^\top \mathbf{y}$$

*Read it as:* "the best weights are the ones where the remaining errors are uncorrelated with every
feature." In code, never invert the matrix yourself. `np.linalg.lstsq` solves the same problem more
accurately. It's what scikit-learn's `LinearRegression` does too.

**Iterative: gradient descent.** Start at zero and follow the gradient (Day 8). It's slower here, but
it works for *any* differentiable loss, including log loss, which has no closed form, and for
models with billions of parameters, where forming $A^\top A$ (which is $d \times d$) is impossible.
Neural networks are only ever trained this way.

### 5. One gradient formula for both models

Push MSE through the chain rule and you get

$$\nabla_{\mathbf{w}} \text{MSE} = \frac{2}{n} X^\top (\hat{\mathbf{y}} - \mathbf{y}), \qquad \frac{\partial\, \text{MSE}}{\partial b} = \frac{2}{n} \sum_i (\hat{y}_i - y_i)$$

Do the same with log loss and the sigmoid, and something lovely happens. For one example, the chain
rule gives

$$\frac{\partial \ell}{\partial z} = \underbrace{\frac{p - y}{p(1 - p)}}_{\partial \ell / \partial p} \cdot \underbrace{p(1 - p)}_{\partial p / \partial z} = p - y$$

so

$$\nabla_{\mathbf{w}} \text{BCE} = \frac{1}{n} X^\top (\mathbf{p} - \mathbf{y}), \qquad \frac{\partial\, \text{BCE}}{\partial b} = \frac{1}{n} \sum_i (p_i - y_i)$$

*Read it as:* "for both models, the gradient is the features weighted by the errors, averaged." In
code it's one line: `X.T @ error / n`, a matrix-vector product from Day 7.

The cancellation is no accident, and it's the reason classifiers use log loss rather than MSE.
Look back at Day 8's chain-rule example (a sigmoid followed by squared error). That gradient
included the factor $p(1-p)$. When the model is confidently wrong, say $p = 0.001$ for a true
failure, that factor is about 0.001 and learning almost stops. With log loss the factor cancels, so
the gradient is $p - y \approx -1$: the more wrong the model is, the harder it's pushed.

Both losses are **convex** for these models (Day 8), so gradient descent with a sensible learning
rate reaches the same unique optimum as scikit-learn. That's what makes today's "match the library"
test possible.

### 6. Scaling, one last time

Day 8's elongated bowl was a toy. Today you'll see it on real data. If one feature is 1,000 times
larger than the others, the loss surface is 1,000,000 times steeper in that direction (curvature
scales with the square of the feature). Any learning rate that's safe for the big feature is
hopelessly slow for the rest. Standardize, and one learning rate fits all.

> **In production.** You'll rarely hand-write these classes again. Next week they become
> `sklearn.linear_model.LogisticRegression` inside a `Pipeline` (Day 15), and in Month 2 they become
> a `torch.nn.Linear` layer plus `BCEWithLogitsLoss` (Day 21). But having built them, you'll know
> what `fit` does, why it fails to converge on unscaled data, and what a coefficient means. You'll
> also have a way to check a framework when its results look wrong: compare against a 30-line
> reference that you trust.

## Build (70 min) — Week project: regression from scratch

You'll implement both models as scikit-learn-style classes, prove they match scikit-learn on
synthetic data where you know the true answer, then train them on the CI-runs dataset.

**Reference solution:**
[`labs/week_02/day_010_regression_from_scratch.py`](../../../labs/week_02/day_010_regression_from_scratch.py),
with the classes in [`labs/week_02/regression.py`](../../../labs/week_02/regression.py) and tests in
[`labs/week_02/test_regression.py`](../../../labs/week_02/test_regression.py). Write your own
version in `src/` or `labs/` in your `ml-lab` repo before you look at the reference.

### Step 1 — Losses and the sigmoid (8 min)

Write `mse`, `binary_cross_entropy` (clip $p$ to $[10^{-12}, 1 - 10^{-12}]$ so $\log 0$ can't
happen) and a numerically stable `sigmoid`:

```python
def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))     # = 1 / (1 + e^-z), no overflow for large |z|

def binary_cross_entropy(y_true, p, eps=1e-12):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    y = np.asarray(y_true, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
```

Check them against the hand calculations:

```text
MSE([3, 5], [2, 7])            = 2.5  -> ((1)^2 + (-2)^2) / 2
log loss, y=1, p=0.9          = 0.105
log loss, y=1, p=0.5          = 0.693
log loss, y=1, p=0.1          = 2.303
log loss, y=1, p=0.01         = 4.605
sigmoid([-4, 0, 4])            = [0.018 0.5   0.982]
```

### Step 2 — `LinearRegressionGD` (15 min)

Use the same interface as scikit-learn: `fit(X, y)` returns `self`, learned values end in an
underscore, and `predict(X)` returns predictions. Record the loss every epoch, and stop early when
it stops changing:

```python
class LinearRegressionGD:
    def __init__(self, lr=0.1, n_epochs=1_000, tol=1e-10):
        self.lr, self.n_epochs, self.tol = lr, n_epochs, tol

    def fit(self, X, y):
        n, d = X.shape
        self.coef_, self.intercept_ = np.zeros(d), 0.0
        self.loss_history_ = []
        for _ in range(self.n_epochs):
            residual = X @ self.coef_ + self.intercept_ - y          # ŷ - y, shape (n,)
            loss = float(np.mean(residual ** 2))
            self.loss_history_.append(loss)
            if not np.isfinite(loss):
                break                                                # diverged
            if len(self.loss_history_) > 1 and \
                    abs(self.loss_history_[-2] - loss) < self.tol * max(1.0, loss):
                break                                                # converged
            self.coef_ -= self.lr * (2 / n) * (X.T @ residual)
            self.intercept_ -= self.lr * 2 * residual.mean()
        self.n_iter_ = len(self.loss_history_)
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_
```

Also write `normal_equation(X, y)`, which stacks a column of ones onto `X` and calls
`np.linalg.lstsq`.

Now generate a problem where you know the answer: 1,000 rows of 3 standard-normal features, with
$y = 4 + 2x_1 - 3x_2 + 0.5x_3 + \text{noise}$ (noise standard deviation 1). Fit it three ways:

```text
           true  normal equation  gradient descent  scikit-learn
intercept   4.0           4.0015            4.0015        4.0015
w1          2.0           2.0125            2.0125        2.0125
w2         -3.0          -3.0066           -3.0066       -3.0066
w3          0.5           0.5800            0.5800        0.5800
GD stopped after 62 epochs; final MSE 0.9457 (noise variance is 1.0)
max |GD - sklearn| coefficient difference: 7.6e-06
```

**What just happened?** All three methods agree to about five decimal places. They're solving the
same convex problem. None of them recovers the *true* weights exactly, because the noise makes
the data slightly ambiguous; $w_3$ is off by 0.08. The final MSE is close to the noise variance of
1.0: the model has explained everything that can be explained, and what's left is irreducible noise.

### Step 3 — Break it with unscaled features (7 min)

Multiply the first feature by 1,000, as if one column were measured in milliseconds and the others
in seconds. Fit with the same learning rate, then with a learning rate small enough not to diverge.
Plot the three loss curves on a log scale (`output/day010_scaling.png`):

```text
scaled, lr=0.1       epochs run    62   final MSE 0.9457
unscaled, lr=0.1     epochs run    30   final MSE inf
unscaled, lr=1e-7    epochs run  2000   final MSE 26.63
```

**What just happened?** At the old learning rate, the giant feature made the steps explode within
30 epochs. At a learning rate safe for that feature, the loss dropped quickly (the big feature got
fitted) and then plateaued at 26.6 for 2,000 epochs, because the other features barely moved. Look
at the plateau in the plot. It's the trap: it *looks* converged, but it's 28 times worse than the
scaled model. Always standardize before gradient descent.

### Step 4 — `LogisticRegressionGD` (15 min)

Copy the linear class and change three things:

1. The loss is log loss, computed from the logits with `np.mean(np.logaddexp(0, z) - y * z)`. That's
   the same value as `binary_cross_entropy(y, sigmoid(z))`, but stable for large $|z|$.
2. The error is `sigmoid(z) - y`, and the gradient is `X.T @ error / n` (no factor of 2).
3. Add `predict_proba(X)`, returning shape `(n, 2)` with columns $P(y=0)$ and $P(y=1)$ like
   scikit-learn, and `predict(X, threshold=0.5)`.

Optionally, add an `l2` parameter that adds $\frac{\lambda}{2}\|\mathbf{w}\|^2$ to the loss
(so `+ l2 * coef_` to the gradient). This is **L2 regularization**, which you'll meet properly on Day 13.

Test it on synthetic data with known weights: 5,000 rows, two features, labels drawn as Bernoulli
with $p = \sigma(-0.5 + 1.5x_1 - 2x_2)$. Compare with scikit-learn's unpenalized logistic
regression:

```python
from sklearn.linear_model import LogisticRegression
sk_lg = LogisticRegression(alpha=0.0).fit(Xc, yc)      # alpha=0.0: no regularization
```

> **Version note.** scikit-learn's `LogisticRegression` applies L2 regularization *by default*, so
> it won't match an unregularized model unless you turn it off. In scikit-learn 1.10 (this course's
> version), the strength is `alpha` (default 1.0) and `alpha=0.0` means none. Older versions used
> `penalty=None` or `C`, where `C = 1/alpha`. `C` still works in 1.10 but is deprecated. If you see
> `penalty=None` in older tutorials, `alpha=0.0` is the modern equivalent.

Expected:

```text
true      : [-0.5  1.5 -2. ]
ours (GD) : [-0.499  1.528 -1.982] after 409 epochs
sklearn   : [-0.498  1.528 -1.982]
```

(The order is intercept, $w_1$, $w_2$.)

### Step 5 — Predict failures on the CI dataset (15 min)

Now real(istic) data. Use the 11 numeric features (`NUMERIC_FEATURES` in
`labs/common/make_ci_dataset.py`) to predict `failed`. Follow this recipe. It's the "no peeking"
discipline you'll formalize on Day 11:

1. **Split first.** Use `train_test_split(df, test_size=0.2, random_state=42, stratify=df["failed"])`
   for 16,000 training and 4,000 test rows. Stratifying keeps the failure rate equal in both.
2. **Fill** missing `cache_hit` values with the *training* mean.
3. **Log-transform** the skewed counts `lines_added`, `lines_deleted` and `author_tenure_days` with
   `np.log1p` (that's $\log(1 + x)$, so zeros are fine). It's Day 9's log-normal insight.
4. **Standardize** with the mean and standard deviation of the *training* rows, using Day 6's
   `fit_standardizer` and `standardize`, and apply the same values to the test rows.

Fit `LogisticRegressionGD(lr=0.5, n_epochs=5000)` and `LogisticRegression(alpha=0.0)`, then compare
the coefficients and the test **ROC-AUC** (the area under the receiver operating characteristic
curve) from `sklearn.metrics.roc_auc_score`. ROC-AUC is the probability that a randomly chosen
failing run gets a higher score than a randomly chosen passing one. 0.5 is a coin flip and 1.0 is
perfect. Day 12 covers it properly.

```text
train (16000, 11) test (4000, 11) train failure rate 0.222
                         ours  sklearn
tests_changed          -0.328   -0.328
author_tenure_days     -0.147   -0.146
hour_of_day            -0.081   -0.081
cache_hit              -0.076   -0.076
day_of_week             0.042    0.042
repo_flaky_tests        0.143    0.143
files_changed           0.196    0.196
lines_deleted           0.202    0.202
author_recent_failures  0.276    0.276
lines_added             0.300    0.300
dependency_update       0.300    0.300
intercept: ours -1.372, sklearn -1.372
max |coef difference| = 2.9e-04  (epochs 200)
test ROC-AUC: ours 0.6674  sklearn 0.6674
test log loss: ours 0.4957  vs always predicting the base rate 0.5288
```

Then, to see scaling matter on real data, fit the *unstandardized* matrix at two learning rates:

```text
unscaled lr=0.5   final train loss 12.2044  test ROC-AUC 0.5685
unscaled lr=1e-3  final train loss 0.5099  test ROC-AUC 0.6179
```

Open `output/day010_logistic_loss.png`, which shows training loss against epochs on a log axis,
with the base-rate loss as a dashed line.

**What just happened?**

- **You matched scikit-learn.** The coefficients agree to about $3 \times 10^{-4}$ and the AUC to
  four decimals. Your 40 lines of NumPy are a real logistic regression.
- **The coefficients are readable.** Because the features are standardized, each weight is the change
  in log-odds of failure per standard deviation. More lines added (+0.30), a dependency update
  (+0.30) and recent author failures (+0.28) raise the risk; touching tests (−0.33) and longer
  tenure (−0.15) lower it. Treat these as associations, not causes (Day 4).
- **The model is useful but limited.** A log loss of 0.496 beats the base rate's 0.529, and an AUC
  of 0.667 is well above a coin flip. But `hour_of_day`'s small negative weight hints at a limit:
  failure risk is higher *at night*, at both ends of the hour range, which a single straight-line
  weight can't express. Next week you'll add the categorical features (`runner_os` alone has a
  13-point failure-rate gap, from Day 9) and, on Day 14, try trees, which can capture shapes like
  this.
- **Scaling matters on real data too.** Unscaled at lr = 0.5, the loss exploded to 12.2, far worse
  than guessing. At a safe lr = 1e-3, 5,000 epochs still left the model well short (AUC 0.618 vs
  0.667), while the standardized model converged in 200.

### Step 6 (optional) — Linear regression on CI data (3 min)

Predict `build_duration_sec` from the same standardized features with `LinearRegressionGD`, and
compare the test **R²** (coefficient of determination: the share of the target's variance the model
explains, where 1.0 is perfect and 0 is no better than predicting the mean) using
`sklearn.metrics.r2_score`:

```text
duration R²: ours 0.0857  sklearn 0.0857  (epochs 94)
```

**What just happened?** Your class matches scikit-learn again, but the R² is low. Duration depends
mostly on whether the run *failed* (failed runs stop early), which you don't know in advance. The
column is fair game as a regression target, but **never** use it as a feature for predicting
failure. It leaks the answer, which is the "suspicious column" from Day 4.

### Step 7 — Test it (7 min)

```bash
uv run pytest labs/week_02/test_regression.py -q
```

Expected: `7 passed`. The tests check:

- the losses and sigmoid against hand calculations, including no overflow at $z = \pm 800$;
- linear GD against the normal equation and scikit-learn;
- that the training loss decreases;
- logistic GD against scikit-learn's coefficients and AUC;
- the shape and row sums of `predict_proba`;
- that the L2 penalty shrinks the weights.

Then run the whole week's suite and the full project script:

```bash
uv run pytest labs/week_02 -q
uv run python labs/week_02/day_010_regression_from_scratch.py
```

Expected: `31 passed`, and the script finishes in about 10 seconds.

## Reflect (15 min)

### Check your understanding

1. Why does logistic regression use log loss rather than MSE? Give two reasons.
2. Your model gives $p = 0.02$ for a run that failed. What's its log loss for that example? What if
   it had said $p = 0.5$?
3. A standardized feature has a logistic regression weight of −0.7. Describe its effect on the odds
   of failure.
4. When would you prefer gradient descent over the normal equation for linear regression?
5. Your from-scratch logistic regression and scikit-learn's disagree noticeably on the coefficients.
   List three things to check.
6. Training a logistic regression on unscaled data, the loss drops quickly, then flattens out at
   0.51 for thousands of epochs. Is it converged? How would you find out?

<details>
<summary>Answers</summary>

1. Log loss is the negative log-likelihood of Bernoulli labels, so it's the statistically principled
   choice. It also gives the clean gradient $p - y$, which stays large when the model is
   confidently wrong, whereas sigmoid plus MSE's gradient vanishes there. Bonus: log loss is convex
   for logistic regression; sigmoid plus MSE is not.
2. $-\ln 0.02 \approx 3.91$. At $p = 0.5$ it's $-\ln 0.5 \approx 0.69$.
3. Each one-standard-deviation increase lowers the log-odds by 0.7, which multiplies the odds of
   failure by $e^{-0.7} \approx 0.50$: it halves them.
4. When there are many features (forming and solving the $d \times d$ system costs roughly $d^3$),
   when the data doesn't fit in memory (mini-batches), or when you want to reuse the same training
   machinery as for models with no closed form.
5. Any three: scikit-learn's default L2 penalty (set `alpha=0.0`); whether you've run enough epochs
   (look at the loss curve and `n_iter_`); whether both models saw the same standardized data; an
   intercept handling mismatch; the learning rate being too large (oscillating loss).
6. Probably not: it's the plateau trap from Steps 3 and 5. Compare against scikit-learn (or the
   standardized model). Check whether the gradient's norm is still large, and whether standardizing
   the features lets it reach a lower loss.

</details>

### Week 2 self-assessment

Tick each item you can do *without notes*. For anything you can't, revisit the session in brackets
before Week 3. Week 3 uses all of it.

**Linear algebra (Days 6–7)**

- [ ] Compute a dot product, an L2 norm and a cosine similarity by hand for 2D vectors. (Day 6)
- [ ] Explain why unscaled features distort distances and gradient descent, and standardize with
      training statistics only. (Days 6, 10)
- [ ] Predict the output shape of `A @ B` from the shapes of `A` and `B`, and fix a mismatch with a
      transpose. (Day 7)
- [ ] Write a dense layer for a batch as `X @ W.T + b` and explain every shape. (Day 7)
- [ ] Explain why an embedding lookup is a matrix row selection, and estimate a matmul's FLOPs as
      $2mnp$. (Day 7)

**Calculus and optimization (Day 8)**

- [ ] Differentiate a simple polynomial and check it with a central difference. (Day 8)
- [ ] Explain the gradient as the direction of steepest ascent, and write the gradient descent
      update. (Day 8)
- [ ] Recognize a learning rate that's too small, about right or too large from a loss curve.
      (Day 8)
- [ ] Apply the chain rule through a three-node computational graph. (Day 8)
- [ ] Explain the difference between full-batch, mini-batch and stochastic gradient descent, and
      what an epoch is. (Day 8)

**Probability and statistics (Day 9)**

- [ ] Give the mean and variance of a Bernoulli and a binomial distribution. (Day 9)
- [ ] Solve a base-rate problem with a 1,000-cases table, and relate it to Bayes' rule. (Day 9)
- [ ] State the law of large numbers and the central limit theorem in your own words. (Day 9)
- [ ] Compute a bootstrap 95% confidence interval for a rate and for a difference between two
      rates. (Day 9)
- [ ] Estimate how many samples you need to halve a confidence interval's width. (Day 9)

**Putting it together (Day 10)**

- [ ] Derive MSE from Gaussian noise and log loss from Bernoulli labels via maximum likelihood.
      (Day 10)
- [ ] Write logistic regression's gradient from memory, and explain why it's $X^\top(\mathbf{p} -
      \mathbf{y})/n$. (Day 10)
- [ ] Interpret a standardized logistic regression coefficient as an odds multiplier. (Day 10)
- [ ] Verify a from-scratch model against a library implementation. (Day 10)

If you ticked 15 or more, you're ready for Week 3. If not, spend 20 minutes per gap with the
session's NotebookLM prompts before Monday. This week's math is load-bearing for everything after it.

### Journal prompt

Write a one-page "Week 2 retrospective" in your learning journal. Which concept surprised you most?
Which one still feels shaky (use your self-assessment), and what's your plan to fix it? Then
explain logistic regression, from features to probability to loss to gradient to update, in under
150 words, as if to a teammate who missed the week. That's the Feynman technique from Day 5.

### Study with NotebookLM

Add these sources to your Week 2 notebook:

- this session file and your journal retrospective,
- Google's Machine Learning Crash Course pages on
  [linear regression](https://developers.google.com/machine-learning/crash-course/linear-regression)
  and [logistic regression](https://developers.google.com/machine-learning/crash-course/logistic-regression),
- Stanford [CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf), part I (linear
  regression, logistic regression, maximum likelihood).

Prompts to run:

1. "Using all my Week 2 sources, generate a 20-question quiz across vectors, matrices, gradients,
   probability and regression, mixing calculation and concept questions. Grade my answers."
2. "Walk me through the derivation that minimizing log loss equals maximizing a Bernoulli
   likelihood, one step at a time, asking me to do each step."
3. "Create a one-page Week 2 cheat sheet of the formulas I'll need in Week 3, each with a
   plain-English reading."

## Stretch goals (optional)

1. **Mini-batch training.** Add `batch_size` and `seed` parameters to both classes, shuffling each
   epoch as on Day 8. Compare loss curves for batch sizes 32, 256 and full on the CI data.
2. **Regularization path.** Fit `LogisticRegressionGD` on the CI data with `l2` in
   $\{0, 0.01, 0.1, 1, 10\}$. Plot each coefficient against `l2` (log x-axis). Which weights shrink
   to zero last? You'll use this idea on Day 13.
3. **Gradient check your classes.** Use Day 8's `numerical_gradient` to verify your logistic
   regression's gradient on 50 random rows. Then deliberately drop the $1/n$ and watch the check fail.
4. **Engineer the night.** Add a feature `is_night = (hour_of_day >= 22) | (hour_of_day <= 5)` and
   refit. How much does the AUC improve? That's a preview of feature engineering on Day 15.

## Further reading

- Google, [*Machine Learning Crash Course*](https://developers.google.com/machine-learning/crash-course/linear-regression):
  the linear regression, logistic regression and
  [numerical data normalization](https://developers.google.com/machine-learning/crash-course/numerical-data/normalization)
  modules. Short and interactive.
- Andrew Ng and Tengyu Ma, [*CS229 Lecture Notes*](https://cs229.stanford.edu/main_notes.pdf),
  chapters 1–2. The classic derivations of least squares, logistic regression and maximum
  likelihood.
- James, Witten, Hastie, Tibshirani and Taylor, [*An Introduction to Statistical Learning*](https://www.statlearning.com/)
  (free PDF, Python edition), chapters 3–4. The best plain-English treatment of linear and logistic
  regression. You'll use it again in Week 3.
- Deisenroth, Faisal and Ong, [*Mathematics for Machine Learning*](https://mml-book.github.io/),
  chapters 8–9 (models meet data; linear regression). Free PDF.
- scikit-learn, [*Linear Models* user guide](https://scikit-learn.org/stable/modules/linear_model.html).
  What the library versions you matched today actually do.

## New terms

regression, binary classification, mean squared error (MSE), binary cross-entropy (BCE), log loss,
logit, log-odds, sigmoid, logistic regression, linear regression, normal equation, convex, L2
regularization, ROC-AUC (area under the receiver operating characteristic curve), R² (coefficient
of determination)
