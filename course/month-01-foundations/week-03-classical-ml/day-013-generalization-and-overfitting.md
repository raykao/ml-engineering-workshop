# Day 13 — Generalization and overfitting

> **Month 1 · Week 3 · Session 13 of 120** · ~2 hours
> **Prerequisites:** Day 11 (train/validation/test splits, `Pipeline`), Day 12 (ROC-AUC, the area under the receiver operating characteristic curve; RMSE, root mean squared error), Day 10 (gradient descent and log loss)
> **You will leave with:** the ability to diagnose underfitting and overfitting from validation and learning curves, and a cross-validation workflow that never touches the test set

## Learning objectives

- **Distinguish** training error, validation error and generalization error, and explain why the gap between them matters.
- **Explain** the bias–variance trade-off and relate it to model capacity.
- **Apply** L2 (ridge) and L1 (lasso) regularization, and translate between scikit-learn's `alpha` and the older `C`.
- **Use** k-fold and stratified cross-validation to estimate performance with an uncertainty band, and know when nested cross-validation is needed.
- **Diagnose** a model from its validation curve and learning curve, and decide whether more data, more capacity or more regularization would help.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 11–12 |
| 0:10–0:50 | Learn | Generalization; bias and variance; capacity; regularization; cross-validation; validation and learning curves; don't tune on test |
| 0:50–1:45 | Build | Polynomial demo; cross-validation (CV) on CI (continuous integration) data; validation curves over `alpha` and tree depth; L1 sparsity; learning curves; nested CV |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. On Day 12, why did accuracy at threshold 0.5 make the logistic regression look as good as "always pass"?
2. What's the Bayes-optimal threshold for costs false positive (FP) = $5, false negative (FN) = $40, true positive (TP) = $25 and true negative (TN) = $0, and what assumption does it rely on?
3. A model's validation ROC-AUC is 0.682 with a 95% CI of 0.664–0.700. A colleague's model scores 0.688. Should you switch?
4. On Day 10 you minimised log loss with gradient descent. What would happen to the weights if one feature perfectly separated the classes in training?

<details>
<summary>Answers</summary>

1. Only 4.4% of runs were flagged, so the model's predictions were nearly the same as "always pass". Accuracy is dominated by the 78% majority class.
2. $t^* = 5/(5 + 15) = 0.25$. It assumes the predicted probabilities are calibrated.
3. Not on that evidence. The difference is well inside the interval. Run a paired comparison on the same rows before deciding, and consider cost, simplicity and stability too.
4. The weights would grow without bound: making $\hat{p}$ ever closer to 0 or 1 keeps lowering the loss. Regularization, today's topic, is what stops that.

</details>

## Learn (40 min)

### 1. What we actually care about: generalization

A model's **training error** is its error on the data it was fitted to. Its **generalization error** is its expected error on *new* data from the same process: next week's CI runs. Only the second matters, and you can never measure it exactly. You estimate it with held-out data (validation, cross-validation, finally test).

The difference between the two is the **generalization gap**. A model that memorises the training set can have zero training error and a huge gap. On Day 11 your logistic regression had a training ROC-AUC of about 0.70 and a validation ROC-AUC of 0.673. That's a small gap. Today you'll build models with enormous ones.

> **Infra analogy.** Training error is "it works on my machine". Generalization error is "it works in production under real traffic". A service tuned against one replayed traffic capture can look perfect, then fall over on Monday's real traffic, because you optimised for the quirks of the capture. **Where it breaks:** with software you can usually reproduce the production failure and fix the code. With a model, the "quirks" it learned are spread across thousands of parameters, so the fix is structural: less capacity, more regularization or more data.

### 2. Bias, variance and noise

Imagine retraining the same kind of model many times, each time on a fresh training sample from the same process. Its error on a new point splits into three parts. For squared error:

$$\mathbb{E}\big[(y - \hat{f}(x))^2\big] = \underbrace{\big(f(x) - \mathbb{E}[\hat{f}(x)]\big)^2}_{\text{bias}^2} + \underbrace{\mathrm{Var}\big[\hat{f}(x)\big]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{noise}}$$

- **Bias**: how far the *average* model is from the truth. A straight line fitted to a sine wave is wrong in the same way every time. High bias means **underfitting**.
- **Variance**: how much the model changes when you change the training sample. A degree-12 polynomial through 15 points wiggles differently for every sample. High variance means **overfitting**.
- **Irreducible error** (noise): randomness no model can predict. For CI runs, it's flaky infrastructure, network blips, and every cause of failure not captured in the features. It sets a floor. On Day 11 you saw that even the true generating process only reaches a ROC-AUC of about 0.71 on this dataset.

The picture to keep in your head:

```text
error   o = validation (≈ generalization) error   * = training error   @ = both
  │   @                                                 o
  │                                                o
  │        o
  │        *                                  o
  │             o                        o
  │             *    o    o    o    o          ← sweet spot in the middle
  │ - - - - - - - - -*- - * - - - - - - - - - - - - - - - -   noise floor
  │                            *    *
  │                                      *    *
  │                                                *    *
  └──────────────────────────────────────────────────────────▶ model capacity
     underfit (high bias)                  overfit (high variance)
```

As **model capacity** (flexibility: polynomial degree, tree depth, number of features, weakness of regularization) grows, training error keeps falling. Validation error falls while you're removing bias, then rises once added flexibility mostly fits noise. In the lab you'll draw this exact curve.

### 3. Diagnosing underfitting vs overfitting

| Symptom | Training score | Validation score | Gap | Diagnosis | Try |
| --- | --- | --- | --- | --- | --- |
| Both poor, close together | Low | Low | Small | Underfitting (high bias) | More capacity, better features, less regularization |
| Train great, validation poor | High | Low | Large | Overfitting (high variance) | More regularization, less capacity, more data |
| Both good, close together | High | High | Small | Healthy | Ship it (after the test set agrees) |
| Both near the known ceiling | ≈ ceiling | ≈ ceiling | Small | Limited by noise | Better *features* (new information), not better models |

The last row is the one people forget. If you're already near the noise floor, no amount of hyperparameter tuning will help. Only new information will. That's where the CI-failure model sits, and it's why Day 15 focuses on features.

### 4. Regularization

**Regularization** adds a penalty on model complexity to the training loss, so the optimiser trades a little training fit for simpler, more stable parameters:

$$\text{loss}_{\text{regularized}} = \text{log loss (or squared error)} + \alpha \cdot \text{penalty}(w)$$

- **L2 regularization**, $\text{penalty} = \sum_j w_j^2$ (called **ridge** for linear regression). It shrinks all weights smoothly towards zero but rarely makes any exactly zero. It handles correlated features gracefully by sharing weight between them.
- **L1 regularization**, $\text{penalty} = \sum_j |w_j|$ (called **lasso** for linear regression). Its sharp corner at zero pushes many weights to *exactly* zero, so it doubles as **feature selection**.
- **Elastic net**: a mix, controlled by `l1_ratio` (0 = pure L2, 1 = pure L1).

The **hyperparameter** $\alpha$ sets the strength. Hyperparameters are settings you choose rather than values the model learns. Larger $\alpha$ means simpler models: more bias, less variance. Because the penalty depends on the size of the weights, features must be on comparable scales. That's one reason the Day 11 pipeline standardises the numeric columns.

> **Version note: `alpha` vs `C`.** In scikit-learn 1.10, `LogisticRegression(alpha=..., l1_ratio=...)` uses the same convention as `Ridge` and `Lasso`: bigger `alpha` means *more* regularization. Most tutorials, books and older code use `C`, the *inverse* strength (`C = 1 / alpha`, so bigger `C` means *less* regularization), and a separate `penalty="l1"`/`"l2"` argument. `C` still works in 1.10 but is deprecated. When you read `C=0.01` in a blog post, translate it to `alpha=100`.

Other models have their own regularization knobs. For trees it's `max_depth`, `min_samples_leaf` and the number of leaves. For boosting it's also the learning rate and early stopping (Day 14). For neural networks it's weight decay and dropout (Month 2). The principle is always the same: limit how closely the model can fit the training sample.

### 5. Cross-validation

A single validation split gives you one noisy number. On Day 11 different random seeds gave honest ROC-AUCs anywhere from 0.67 to 0.71. **k-fold cross-validation (CV)** uses the data more efficiently and tells you how noisy the estimate is:

1. Split the development data (everything except the test set) into $k$ folds, typically 5 or 10.
2. For each fold: train on the other $k - 1$ folds, score on this one.
3. Report the mean *and* the standard deviation of the $k$ scores.

```mermaid
flowchart LR
    subgraph D["Development data (train + validation)"]
      F1[Fold 1] --- F2[Fold 2] --- F3[Fold 3] --- F4[Fold 4] --- F5[Fold 5]
    end
    D --> R1["Round 1: score on fold 1, train on 2–5"]
    D --> R2["Round 2: score on fold 2, train on 1,3–5"]
    D --> R5["… Round 5: score on fold 5, train on 1–4"]
    R1 & R2 & R5 --> M["mean ± std of 5 scores"]
    T[(Test set)] -. untouched .- M
```

**Stratified k-fold** keeps the class ratio the same in every fold. Use it for classification by default. With 22% positives it hardly matters at 16,000 rows, but with small or very imbalanced datasets an unlucky fold can have almost no positives. Other splitters exist for other structures: `GroupKFold` when rows come in groups that must stay together (all runs from one pull request), and `TimeSeriesSplit` when order matters (Day 15).

Every training fold is refitted from scratch, *including the preprocessing*, which is why you pass the whole `Pipeline` to `cross_val_score`. Pass a bare model after scaling the full data and you've reintroduced Day 11's preprocessing leakage.

> **In production.** Cross-validation multiplies training cost by $k$. For a logistic regression on 16,000 rows that's seconds. For a large model it may be days, which is why deep-learning work usually relies on a single fixed validation split (Month 2). The trade-off is the usual one: compute vs confidence.

### 6. Validation curves and learning curves

Two diagnostic plots answer "what should I change?":

- A **validation curve** plots training and CV score against one hyperparameter (for example tree depth). It shows the bias–variance picture from §2 on your real data, and where the sweet spot is.
- A **learning curve** plots training and CV score against the *number of training examples*. It answers: would more data help?
  - If the curves are still converging as $n$ grows, with a big gap, the model has **high variance** and more data will help.
  - If they've already met at a mediocre level, the model has **high bias** or you've hit the noise floor. More data won't help; you need more capacity or better features.

Both come straight from scikit-learn: `validation_curve` and `learning_curve` in `sklearn.model_selection`. Both take a pipeline and a CV splitter.

### 7. The "don't tune on test" rule, and nested CV

Every time you pick something (a hyperparameter, a feature set, a threshold) because it scored best on some data, that score becomes **optimistically biased**. You selected the winner partly for its luck. That's fine for validation data, whose job is to absorb those choices. It's fatal for the test set, which must stay an unbiased estimate of how the final, frozen system performs.

So:

- **Tune with cross-validation on the development data.** Never use the test set for any decision.
- **Open the test set once**, at the end, for the chosen model.
- If the test result disappoints, you may go back and change things. But then that test set has been *used*, and the next number it gives you is optimistic. Be honest about that in your report, or hold out a fresh test set.

How optimistic is "best CV score after tuning"? **Nested cross-validation** measures it. An *inner* CV loop does the tuning (for example `GridSearchCV`), and an *outer* CV loop scores the whole "tune-then-fit" procedure on folds the inner loop never saw. The outer score is an honest estimate of the procedure. It's expensive ($k_{\text{outer}} \times k_{\text{inner}} \times$ grid size fits), so it's mostly used to *check* how much optimism your tuning introduces, especially with small datasets or huge search spaces. Varma and Simon (Further reading) showed how badly non-nested estimates can mislead with small biomedical datasets.

> **In production.** Leaderboard overfitting is the same failure at community scale. When thousands of teams tune against the same public benchmark, the "state of the art" partly reflects adaptation to that one test set. Kaggle limits leaderboard submissions and keeps a private test set for this reason. In your team, the equivalent is a frozen, versioned eval set that only the release process touches (Month 3).

## Build (55 min)

The reference solution is [`labs/week_03/day_013_overfitting.py`](../../../labs/week_03/day_013_overfitting.py). It runs in about 30–40 seconds and saves five plots in `labs/week_03/output/`:

```bash
uv run python labs/week_03/day_013_overfitting.py
```

### Step 1 — Polynomial regression: see under- and overfitting (12 min)

Generate a toy problem where you know the truth: $y = \sin(\pi x) + \varepsilon$, with $x \in [-1, 1]$ and noise standard deviation 0.3. Take only 15 training points, plus 5,000 points as a stand-in for "all future data". Fit `make_pipeline(PolynomialFeatures(degree, include_bias=False), LinearRegression())` for degrees 1 to 12 and record the training and validation RMSE.

```python
rng = np.random.default_rng(0)
def sample(n):
    x = rng.uniform(-1, 1, n)
    return x.reshape(-1, 1), np.sin(np.pi * x) + rng.normal(0, 0.3, n)
X_small, y_small = sample(15)
X_big, y_big = sample(5_000)
```

Expected:

```text
degree  train RMSE  validation RMSE
     1       0.417            0.637
     3       0.210            0.319
     6       0.186            0.329
     9       0.151            1.336
    12       0.067            9.535
noise floor (irreducible error): 0.300
```

Open `day013_polynomial_fits.png` and `day013_capacity_curve.png`.

**What just happened?** Degree 1 can't bend, so it's wrong everywhere in the same way: high bias. Degree 3 is close to the truth, and its validation error of 0.319 is just above the noise floor of 0.300. That's nearly the best possible. Training error keeps falling with degree, and at degree 12 it's far *below* the noise floor (0.067). That's the signature of memorising noise. Validation error explodes to 9.5 because the curve swings wildly between the training points. The capacity curve is the textbook U-shape from §2, drawn with your own data.

### Step 2 — Regularize instead of shrinking the model (6 min)

Keep degree 12 but swap `LinearRegression` for `Ridge(alpha=...)`:

```text
ridge alpha  train RMSE  validation RMSE   (degree 12)
      1e-08       0.094            4.406
     0.0001       0.161            0.826
      0.001       0.172            0.499
       0.01       0.183            0.368
        0.1       0.248            0.375
          1       0.381            0.591
         10       0.493            0.781
```

**What just happened?** The same over-capable model becomes well-behaved once you penalise large weights. Validation RMSE drops from 4.4 to 0.37 at `alpha=0.01`. Push `alpha` too high and the model underfits again (0.78 at `alpha=10`). Regularization strength is just another capacity dial, with its own U-shaped curve. Even a minuscule penalty (`alpha=1e-08`) changes the degree-12 fit noticeably (validation RMSE 4.4 vs 9.5). High-degree polynomial features are nearly collinear, so the unpenalised solution is numerically fragile, and any penalty stabilises it.

### Step 3 — Cross-validate the CI model (6 min)

Back to the Build Failure Predictor. Combine Day 11's train and validation splits into **development data** (16,000 rows) and leave the test split alone. Score the Day 11 pipeline with 5-fold CV:

```python
dev = pd.concat([train, val])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(lr, X_dev, y_dev, cv=cv, scoring="roc_auc")
```

```text
KFold            fold ROC-AUCs=[0.692 0.703 0.696 0.682 0.674]  mean=0.690 ± 0.010
StratifiedKFold  fold ROC-AUCs=[0.692 0.698 0.677 0.694 0.682]  mean=0.689 ± 0.008
```

**What just happened?** Five different held-out folds give ROC-AUCs from 0.674 to 0.703. Day 11's single validation number (0.673) was at the low end of that range. Not wrong, just one draw. From now on, report "0.689 ± 0.008", not just "0.673". Stratification slightly reduced the spread here, as expected.

### Step 4 — Validation curve over regularization strength (8 min)

```python
alphas = np.logspace(-2, 5, 8)
train_scores, cv_scores = validation_curve(
    lr, X_dev, y_dev, param_name="model__alpha", param_range=alphas,
    cv=cv, scoring="roc_auc", n_jobs=-1)
```

The `model__alpha` name means "the `alpha` parameter of the pipeline step called `model`". This double-underscore syntax is how you reach inside any pipeline.

```text
alpha      (C=1/alpha)  train AUC  CV AUC
     0.01          100      0.694   0.689
      0.1           10      0.694   0.689
        1            1      0.694   0.689
       10          0.1      0.694   0.689
      100         0.01      0.694   0.690
     1000        0.001      0.690   0.687
    10000       0.0001      0.680   0.678
   100000        1e-05      0.678   0.676
```

**What just happened?** The curve is *flat* across four orders of magnitude, and the train–CV gap is only 0.005. With 12,800 rows per training fold and 35 coefficients, the logistic regression has nowhere near enough capacity to overfit, so regularization barely matters until it's strong enough to cause underfitting (from `alpha=1000`). Don't spend time tuning `alpha` here. The validation curve just told you this model is bias-limited or noise-limited, not variance-limited.

### Step 5 — L1 regularization as feature selection (5 min)

Rebuild the pipeline with `make_logreg(..., alpha=a, l1_ratio=1.0)` (pure L1) and count non-zero coefficients:

```text
L1 alpha  non-zero coefficients (of 35)  CV AUC
       1                             27  0.689
      30                             18  0.689
     100                             14  0.683
     300                              8  0.644
    1000                              0  0.500
```

**What just happened?** At `alpha=30`, L1 throws away almost half of the 35 coefficients (one per numeric feature plus one per category level) with *no* loss in CV ROC-AUC. At 1,000 it zeroes everything and you're back to a constant model (0.500). Print which coefficients survive (`pre.get_feature_names_out()` gives the names): by `alpha=30`, `random_noise` and every `repo` level are gone, and at `alpha=100` only 11 numeric features and 3 category levels remain. A sparse model is cheaper to serve and easier to explain, and the features it drops are candidates for removal from your feature pipeline.

### Step 6 — Validation curve over tree depth (8 min)

Logistic regression can't overfit this data. A decision tree certainly can, and you'll study trees properly tomorrow. For now, treat `max_depth` as a capacity dial. Trees don't need scaling, so ordinal-encode the categoricals and pass numerics through:

```python
tree_pre = ColumnTransformer([
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
     CATEGORICAL_FEATURES),
], remainder="passthrough")
tree = Pipeline([("pre", tree_pre), ("model", DecisionTreeClassifier(random_state=0))])
```

```text
depth  train AUC  CV AUC
    1      0.549   0.537
    2      0.588   0.577
    3      0.623   0.602
    4      0.649   0.621
    5      0.669   0.635
    6      0.687   0.639
    8      0.734   0.622
   10      0.796   0.598
   15      0.953   0.537
   20      0.996   0.540
best depth by CV: 6
```

Open `day013_validation_curve_depth.png`.

**What just happened?** Here's the U-shape on real data. Shallow trees underfit (both scores low and close). Up to depth 6 the CV score rises with capacity. Beyond it, training ROC-AUC keeps climbing towards 1.0 while CV falls back to 0.54, barely better than chance. At depth 20 the tree has memorised the training folds. Note that even the *best* tree (0.639) is clearly worse than logistic regression (0.689). Tomorrow you'll see why, and how ensembles fix it.

### Step 7 — Learning curves: would more data help? (6 min)

Call `learning_curve(est, X_dev, y_dev, train_sizes=np.linspace(0.05, 1.0, 8), cv=cv, scoring="roc_auc")` for three models:

```text
learning curves (train AUC / CV AUC) at smallest and largest training size
  logistic regression  n=  640: 0.738 / 0.660   n=12800: 0.694 / 0.689
  tree depth=6         n=  640: 0.795 / 0.557   n=12800: 0.687 / 0.639
  tree depth=20        n=  640: 1.000 / 0.543   n=12800: 0.996 / 0.540
```

Open `day013_learning_curves.png` and read each panel using §6.

**What just happened?**

- **Logistic regression**: the curves have converged (0.694 vs 0.689). More data of the same kind won't help much. It's limited by bias or noise, and since the ceiling is about 0.71, mostly noise.
- **Tree, depth 6**: there's still a gap, and the CV curve is still rising. More data *would* help this model.
- **Tree, depth 20**: memorises at every size (training ≈ 1.0) and generalises badly at every size. Classic high variance. Twenty times more data barely changed the CV score.

This is the most useful diagnostic you've learned today. Before asking for more labelled data (often expensive), draw a learning curve.

### Step 8 — Nested CV: how optimistic is tuning? (4 min)

Wrap a depth search in `GridSearchCV` (inner 3-fold CV) and score the *whole search* with the outer 5-fold CV:

```python
search = GridSearchCV(tree, {"model__max_depth": [2, 3, 4, 5, 6, 8]},
                      cv=StratifiedKFold(3, shuffle=True, random_state=1), scoring="roc_auc")
nested = cross_val_score(search, X_dev, y_dev, cv=cv, scoring="roc_auc")
```

```text
best inner-CV score (optimistic): 0.638 with {'model__max_depth': 5}
nested CV estimate (honest):       0.638 ± 0.009
```

**What just happened?** Here the optimism is negligible: tuning one hyperparameter over six values on 16,000 rows has little room to overfit the validation folds. Note that the inner 3-fold search preferred depth 5 while the 5-fold curve preferred depth 6; with scores this close, either is fine. Nested CV earns its cost when the dataset is small or the search is large: hundreds of configurations, or features chosen by peeking. Tomorrow's `RandomizedSearchCV` will be larger, so keep the idea in mind.

Commit your script and plots to `ml-lab`.

## Reflect (15 min)

### Check your understanding

1. A model has a training ROC-AUC of 0.99 and a CV ROC-AUC of 0.62. Name the problem and two things you'd try.
2. A model has training and CV ROC-AUC of 0.69 and 0.689, and you know the oracle ceiling is about 0.71. Would collecting twice as much data help? What would?
3. You read `LogisticRegression(C=0.001)` in a tutorial. What's the equivalent in scikit-learn 1.10, and is that weak or strong regularization?
4. Why must the scaler be inside the pipeline you pass to `cross_val_score`?
5. Why does L1 regularization produce exact zeros when L2 doesn't?
6. You tried 200 hyperparameter configurations and report the best CV score. Why is that number optimistic, and how would you measure by how much?

<details>
<summary>Answers</summary>

1. Overfitting (high variance). Reduce capacity (shallower trees, fewer features), increase regularization, or get more data. An ensemble (Day 14) is another option.
2. No: the curves have converged and it's close to the ceiling. Only new *information* helps: better features (Day 15), or new data sources that capture more causes of failure.
3. `alpha=1000`. That's strong regularization: `C` is the inverse strength, so a small `C` means heavy regularization.
4. So it's refitted on each training fold. Scaling all rows first would let validation-fold statistics leak into training (preprocessing leakage).
5. L1's penalty has a constant gradient magnitude, so it keeps pushing small weights all the way to zero. Geometrically, its constraint region has corners on the axes. L2's push ($2\alpha w$) shrinks to nothing as $w \to 0$, so weights get small but rarely reach zero.
6. You picked the maximum of 200 noisy estimates, so it includes favourable noise ("winner's curse"). Nested CV, or a fresh held-out set, measures the optimism.

</details>

### Journal prompt

Think of a time you over-tuned something in infrastructure: autoscaler thresholds fitted to last month's traffic, or alert rules tuned to silence one noisy week. How did it "overfit", and what would a learning curve or a held-out week have shown you?

### Study with NotebookLM

Add to your **Week 3** notebook: this session file; scikit-learn's [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) and [Validation curves](https://scikit-learn.org/stable/modules/learning_curve.html) pages; MLU-Explain's [Bias–Variance Tradeoff](https://mlu-explain.github.io/bias-variance/).

Prompts:

- "Show me five pairs of training/validation scores and quiz me on whether each model underfits, overfits, is healthy or is noise-limited."
- "Explain the bias–variance trade-off using capacity planning for a web service as the analogy. Where does the analogy fail?"
- "Why is the best score from a hyperparameter search optimistic? Explain nested cross-validation step by step."

## Stretch goals (optional)

1. **Bias and variance, measured.** In the polynomial toy, draw 200 different 15-point training sets, fit degree 1, 3 and 12 to each, and estimate bias² and variance at 100 grid points directly from the formula in §2. Check that bias² + variance + 0.09 ≈ the validation mean squared error (MSE).
2. **More data for the deep tree.** Generate a larger dataset with `make_ci_dataset.py` (for example 200,000 rows) and redraw the depth-6 and depth-20 learning curves. Does the depth-6 tree ever catch logistic regression?
3. **Group-aware CV.** Use `GroupKFold` with `repo` as the group. How much does ROC-AUC drop when the model must predict for repos it has never seen? When would that be the right question to ask?

## Further reading

- *An Introduction to Statistical Learning* (James, Witten, Hastie and Tibshirani, free at [statlearning.com](https://www.statlearning.com/)), chapters 2.2 (bias–variance), 5 (resampling) and 6 (ridge and lasso).
- scikit-learn, [Cross-validation: evaluating estimator performance](https://scikit-learn.org/stable/modules/cross_validation.html) and [Validation curves: plotting scores to evaluate models](https://scikit-learn.org/stable/modules/learning_curve.html).
- scikit-learn example, [Nested versus non-nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).
- Varma and Simon, [Bias in error estimation when using cross-validation for model selection](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-7-91), *BMC Bioinformatics* (2006).
- MLU-Explain, [The Bias–Variance Tradeoff](https://mlu-explain.github.io/bias-variance/) and [Cross-Validation](https://mlu-explain.github.io/cross-validation/): interactive explainers.

## New terms

training error, generalization error, generalization gap, bias, variance, irreducible error, underfitting, overfitting, model capacity, regularization, L2 regularization (ridge), L1 regularization (lasso), elastic net, hyperparameter, feature selection, k-fold cross-validation (CV), stratified k-fold, development data, validation curve, learning curve, optimistic bias, nested cross-validation
