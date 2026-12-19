# Day 14 — Trees and ensembles

> **Month 1 · Week 3 · Session 14 of 120** · ~2 hours
> **Prerequisites:** Day 13 (bias, variance, validation curves, cross-validation), Day 12 (ROC-AUC, the area under the receiver operating characteristic curve; bootstrap intervals), Day 10 (gradient descent)
> **You will leave with:** tree, random-forest and gradient-boosting models of CI (continuous integration) failures, a cross-validated hyperparameter search, trustworthy feature importances, and an honest comparison with logistic regression

## Learning objectives

- **Explain** how a decision tree chooses splits using Gini impurity or entropy, and why a single deep tree overfits.
- **Contrast** bagging (random forests) with boosting (gradient boosting), in terms of what each does to bias and variance.
- **Train** HistGradientBoosting and XGBoost models with early stopping, and tune them with `RandomizedSearchCV`.
- **Compare** impurity-based and permutation feature importance, and recognise the pitfalls of each.
- **Judge** whether a more complex model is really better, using a paired bootstrap rather than a leaderboard.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 12–13 |
| 0:10–0:50 | Learn | Trees and impurity; why trees overfit; bagging and random forests; boosting; XGBoost and HistGradientBoosting; hyperparameters and search; feature importance |
| 0:50–1:45 | Build | Tree → random forest → boosting by hand → HistGradientBoosting (HGB) and XGBoost → random search → importance → honest comparison |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. A decision tree's validation curve rose until depth 6 and fell after. Which side of depth 6 is high bias, and which is high variance?
2. The logistic regression's learning curves met at about 0.69 ROC-AUC. Would a more flexible model necessarily do better?
3. Why did you tune with cross-validation on development data instead of using the test set?
4. What's a paired bootstrap, and why is it tighter than comparing two separate confidence intervals?

<details>
<summary>Answers</summary>

1. Shallower than 6 is high bias (underfitting); deeper is high variance (overfitting).
2. No. If the remaining error is mostly noise, extra flexibility has nothing to learn. A more flexible model only helps if there's structure, such as interactions or non-linear effects, that the linear model can't represent.
3. Any choice made using the test set makes its score optimistic, and you lose your unbiased final estimate.
4. Resample row indices once per iteration and compute both models' metrics on the *same* resample, then take the interval of the difference. Shared hard and easy rows cancel out, so the difference is much less noisy.

</details>

## Learn (40 min)

### 1. Decision trees

A **decision tree** predicts by asking a sequence of yes/no questions about features: "Is this a dependency update? If not, did it add more than 105 lines? If so, did it change any tests?" Each leaf holds a prediction, which for classification is the fraction of training rows in that leaf that failed.

> **Infra analogy.** A tree is a learned routing table, or a nested `if`/`else` runbook: "if disk > 90% and it's a database host, page the database administrator (DBA); else…". The difference is that the tree *writes the runbook from data*, picking whichever question best separates outcomes at each step. **Where it breaks:** a human-written runbook encodes causal knowledge. A tree encodes whatever correlations happened to be in the training data, including spurious ones in tiny leaves.

**How a split is chosen.** At each node, the algorithm tries every feature and every threshold and picks the split that makes the children "purest". Purity is measured with an **impurity** function of the leaf's failure rate $p$:

- **Gini impurity**: $G = 1 - p^2 - (1-p)^2 = 2p(1-p)$. It's 0 for a pure node and 0.5 for a 50/50 node. It's the probability that two random rows from the node disagree.
- **Entropy**: $H = -p\log_2 p - (1-p)\log_2(1-p)$. It's 0 for a pure node and 1 bit for 50/50. The reduction in entropy is called **information gain**.

The split's quality is the impurity of the parent minus the size-weighted impurity of the children. In practice Gini and entropy almost always pick similar splits. Gini is the scikit-learn default because it's slightly cheaper.

Trees have useful properties: they need no feature scaling (only the *order* of values matters), they handle non-linear effects and **interactions** (effects that only appear in combination) naturally, and a shallow tree is readable by a human.

### 2. Why single trees overfit

Left unconstrained, a tree keeps splitting until each leaf is pure, which on noisy data means one or a handful of rows per leaf. It has memorised the training set. You saw this on Day 13: depth 20 gave a training ROC-AUC of 0.996 and a cross-validation (CV) score of 0.540. Trees are also *unstable*: change a few training rows and the root split can change, which changes everything below it. High variance in a nutshell.

You can limit depth (`max_depth`), leaf size (`min_samples_leaf`) or the number of leaves (`max_leaf_nodes`), but a constrained tree underfits: Day 13's best tree reached only 0.639. Single trees are rarely the best model. Ensembles of trees often are.

### 3. Bagging and random forests: average away the variance

**Bagging** (bootstrap aggregating) trains many models, each on a bootstrap resample of the training data, and averages their predictions. Averaging $B$ predictions with variance $\sigma^2$ and correlation $\rho$ gives variance $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$. More trees shrink the second term, but the first stays unless the trees are *decorrelated*.

A **random forest** decorrelates them with a second source of randomness: at each split, only a random subset of features is considered (`max_features`, by default $\sqrt{\text{number of features}}$ in scikit-learn classifiers). Each tree is deep and individually overfit (low bias, high variance), and the average is far more stable. Random forests are famously hard to break: the defaults usually work, more trees never hurt accuracy (only compute), and they parallelise perfectly.

> **Infra analogy.** It's the ensemble version of "don't trust one probe". One synthetic monitor can flap, but the median over twenty probes in different regions is stable, *provided* their failures are independent. Twenty probes in the same rack share failures and don't help much. That's the $\rho$ term.

### 4. Boosting: fix the previous model's mistakes

**Boosting** builds models *sequentially*. Each new, small tree is trained to correct the errors of the ensemble so far, and its prediction is added in with a small weight, the **learning rate** (also called shrinkage). Where bagging reduces variance by averaging strong models, boosting reduces bias by adding up many weak ones.

**Gradient boosting** makes "the errors" precise. Keep a running score $F(x)$ in log-odds. At each round:

1. Compute each training row's **residual**, the negative gradient of the loss with respect to $F$. For log loss that's simply $y - \hat{p}$, the same quantity as in Day 10's gradient.
2. Fit a small regression tree (depth 3 or so) to the residuals.
3. Update $F(x) \leftarrow F(x) + \eta \cdot \text{tree}(x)$, where $\eta$ is the learning rate.

It's gradient descent, but each step is a tree in *function space* rather than a nudge to a weight vector. You'll implement exactly this in 15 lines in the lab.

Because each round keeps fitting the training data a little better, boosting *will* overfit if you run it long enough. The number of rounds is the main capacity dial. The standard defence is **early stopping**: monitor the loss on a held-out slice after each round, and stop when it hasn't improved for a set number of rounds (the "patience").

### 5. XGBoost and HistGradientBoosting

Two production-grade implementations matter for tabular data:

- **XGBoost** (eXtreme Gradient Boosting, Chen and Guestrin, 2016) popularised gradient boosting with explicit L1/L2 regularization of leaf values, clever handling of missing values (each split learns which way missing values go), and fast histogram-based training. LightGBM and CatBoost are close cousins.
- **HistGradientBoostingClassifier** (HGB) is scikit-learn's equivalent, inspired by LightGBM. It bins each feature into at most 255 buckets, supports native categorical features and missing values, and has built-in early stopping (on by default for more than 10,000 rows).

Key hyperparameters, with their XGBoost / HGB names:

| What it controls | XGBoost | HistGradientBoosting | Effect of increasing it |
| --- | --- | --- | --- |
| Number of rounds | `n_estimators` | `max_iter` | More capacity. Use early stopping instead of tuning it blindly |
| Step size | `learning_rate` | `learning_rate` | Faster fitting, more overfitting. Smaller + more rounds is usually better |
| Tree size | `max_depth` | `max_leaf_nodes`, `max_depth` | More interactions captured, more variance |
| Leaf size | `min_child_weight` | `min_samples_leaf` | Smoother, less variance |
| Regularization | `reg_lambda`, `reg_alpha` | `l2_regularization` | Smaller leaf values, less variance |
| Row/column sampling | `subsample`, `colsample_bytree` | (column sampling via `max_features`) | Decorrelates trees, less variance |

On tabular problems with real non-linear structure, gradient-boosted trees are usually the strongest off-the-shelf model, often beating neural networks. That's why they dominate tabular Kaggle competitions. *Usually* is not *always*, as you'll see today.

### 6. Hyperparameter search

**Grid search** (`GridSearchCV`) tries every combination of listed values. It's simple, but its cost multiplies with each dimension, and it wastes trials on unimportant parameters. **Random search** (`RandomizedSearchCV`) samples combinations from distributions you specify (for example log-uniform for learning rates). Bergstra and Bengio (2012) showed it usually finds as-good configurations in far fewer trials, because typically only a couple of hyperparameters matter, and random search tries many distinct values of each.

Either way, every configuration is scored with cross-validation on *training* data only. Remember Day 13: the best of many CV scores is optimistic, so confirm the winner on validation, and open test once.

**Bayesian optimization** (for example with Optuna) goes further, using results so far to pick the next configuration. You'll use it in Month 2. With 25 trials and a dataset near its noise ceiling, random search is plenty.

### 7. Feature importance, and its pitfalls

Stakeholders will ask "what drives failures?" Tree models offer two kinds of answer, and they disagree.

- **Impurity-based importance** (`feature_importances_`, also called mean decrease in impurity (MDI)): the total impurity reduction from splits on each feature, computed on *training* data. It's free, but **biased towards high-cardinality features**: a continuous or many-valued feature offers more split points, so it gets more chances to reduce impurity by chance, including in deep leaves that just memorise noise. Strobl et al. (2007) documented this bias.
- **Permutation importance**: shuffle one feature's column in a *held-out* set and measure how much the score drops. If the model relied on the feature, shuffling breaks it. It's model-agnostic and measured on data the model hasn't seen, so it reflects *generalisable* reliance.

Pitfalls of permutation importance:

- **Correlated features share credit.** Shuffle `lines_added` and the model can still lean on `lines_deleted`, so both look less important than the pair truly is.
- **Shuffling creates impossible rows**, such as 2,000 lines added but only 1 file changed.
- **It explains the model, not the world.** "The model relies on `dependency_update`" is not "dependency updates cause failures". Causal claims need experiments, a Month 3 topic.

> **In production.** Importances get pasted into slide decks and quietly become "facts". Always say which kind you computed, on which data, and attach the variability across repeats. A feature with importance 0.0015 ± 0.002 is indistinguishable from zero.

## Build (55 min)

The reference solution is [`labs/week_03/day_014_trees_ensembles.py`](../../../labs/week_03/day_014_trees_ensembles.py). It runs in about a minute:

```bash
uv run python labs/week_03/day_014_trees_ensembles.py
```

Use the Day 11 split (`three_way_split(df, seed=42)`). Fit on train, compare on validation, and open test once at the end.

### Step 1 — Encode for trees (3 min)

Trees don't need scaling or one-hot encoding. Map each category to an integer and pass numerics through. Missing `cache_hit` values stay as `NaN`, which all of today's tree models handle natively.

```python
encoder = ColumnTransformer(
    [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
      CATEGORICAL_FEATURES)],
    remainder="passthrough", verbose_feature_names_out=False,
).set_output(transform="pandas")
Xtr = encoder.fit_transform(train[X_COLS])
Xva, Xte = encoder.transform(val[X_COLS]), encoder.transform(test[X_COLS])
```

`OrdinalEncoder` sorts categories alphabetically, so for `runner_os`, macOS = 0, ubuntu = 1 and windows = 2.

### Step 2 — One tree, and Gini by hand (8 min)

Fit `DecisionTreeClassifier(max_depth=3)` and print it with `export_text`. Then recompute the root split's Gini reduction yourself:

```python
def gini(y):
    p = np.mean(y)
    return 1 - p**2 - (1 - p) ** 2
```

Expected (abridged; the full tree has eight leaves):

```text
|--- dependency_update <= 0.5
|   |--- lines_added <= 105.5
|   |   |--- runner_os <= 1.5
|   |   |   |--- class: 0
...
|   |--- lines_added >  105.5
|   |   |--- tests_changed <= 0.5
|   |   |   |--- class: 1
|   |   |--- tests_changed >  0.5
|   |   |   |--- class: 0
|--- dependency_update >  0.5
...
|   |   |--- runner_os >  1.5
|   |   |   |--- class: 1

root split: dependency_update <= 0.5
Gini before split 0.3451 -> weighted Gini after 0.3403
unlimited tree: depth=30 leaves=2,297  train AUC=1.000  val AUC=0.547
```

**What just happened?** The best single question is "is this a dependency update?" It only reduces Gini from 0.3451 to 0.3403, because no single question separates noisy CI failures well. Now look at the branch that predicts "fail": *large change* (more than 105 lines added) *and no tests changed*. That's an **interaction**: the tree found that the combination matters, which a linear model with separate `lines_added` and `tests_changed` terms can't express. Remember it for tomorrow. Finally, the unlimited tree grew 2,297 leaves, memorised the training set (1.000) and scores 0.547 on validation.

### Step 3 — Random forest (5 min)

```python
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=0)
```

```text
random forest: train AUC=0.835  val AUC=0.678
```

**What just happened?** Averaging 300 decorrelated trees took you from 0.547 (one deep tree) and 0.632 (one depth-6 tree) to 0.678. That's now *above* the logistic regression's 0.673 on this split. There's still a train–validation gap, but variance no longer dominates.

### Step 4 — Gradient boosting by hand (8 min)

Implement §4 directly. Start every row at the base rate's log-odds, then repeatedly fit a depth-3 `DecisionTreeRegressor` to the residuals $y - \hat{p}$:

```python
raw_tr = np.full(len(Xtr), np.log(y_train.mean() / (1 - y_train.mean())))
raw_va = np.full(len(Xva), raw_tr[0])
for r in range(1, 201):
    p_tr = 1 / (1 + np.exp(-raw_tr))
    step = DecisionTreeRegressor(max_depth=3, random_state=0).fit(Xtr_f, y_train - p_tr)
    raw_tr += 0.1 * step.predict(Xtr_f)
    raw_va += 0.1 * step.predict(Xva_f)
```

(`DecisionTreeRegressor` handles `NaN` too, but the reference fills it with −1 so that the hand-rolled version is easy to reason about.)

```text
round  train AUC  val AUC
    1      0.629    0.598
   10      0.660    0.627
   50      0.694    0.655
  100      0.710    0.664
  200      0.727    0.671
```

**What just happened?** Each round fixes a little more of what the ensemble gets wrong. Training ROC-AUC climbs steadily, and validation follows more slowly. After 200 rounds of 15 lines of code you're at 0.671, level with logistic regression. Simplified, this is the algorithm behind XGBoost. The production libraries add second-order gradients, regularized leaf values, histogram binning, missing-value handling and a lot of engineering.

### Step 5 — HistGradientBoosting and XGBoost with early stopping (8 min)

```python
hgb = HistGradientBoostingClassifier(categorical_features=IS_CAT, random_state=0).fit(Xtr, y_train)
```

HGB carves out its own early-stopping slice internally. For XGBoost, take 15% of the *training* data as the early-stopping set. Never use validation for this, or validation stops being a clean model-selection set.

```python
X_fit, X_stop, y_fit, y_stop = train_test_split(Xtr, y_train, test_size=0.15,
                                                stratify=y_train, random_state=0)
xgb = XGBClassifier(n_estimators=2_000, learning_rate=0.03, max_depth=3, subsample=0.8,
                    colsample_bytree=0.8, eval_metric="logloss", early_stopping_rounds=100,
                    tree_method="hist", random_state=0)
xgb.fit(X_fit, y_fit, eval_set=[(X_fit, y_fit), (X_stop, y_stop)], verbose=False)
```

```text
HGB defaults: iterations used=61  val AUC=0.673
XGBoost: best iteration=331 of 2000  val AUC=0.677
```

Open `day014_xgb_early_stopping.png`: training loss falls forever, the early-stopping loss flattens and then creeps up, and the red line marks where XGBoost kept the model.

**What just happened?** You asked for up to 2,000 rounds and got 331. Early stopping chose the capacity for you, cheaply, using data the model didn't train on. With HGB's default learning rate of 0.1, early stopping kicked in after only 61 rounds.

### Step 6 — Random search (8 min)

Search HGB's main knobs with 25 random draws, scored by 3-fold CV on *training* data only:

```python
space = {
    "learning_rate": loguniform(0.01, 0.3),
    "max_leaf_nodes": randint(4, 64),
    "min_samples_leaf": randint(10, 300),
    "l2_regularization": loguniform(1e-3, 10),
    "max_iter": randint(100, 600),
}
search = RandomizedSearchCV(
    HistGradientBoostingClassifier(categorical_features=IS_CAT, early_stopping=False, random_state=0),
    space, n_iter=25, scoring="roc_auc", n_jobs=-1, random_state=0,
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=0))
```

```text
best params: {'l2_regularization': 0.1093, 'learning_rate': 0.0121, 'max_iter': 505, 'max_leaf_nodes': 13, 'min_samples_leaf': 10}
best CV AUC (on train folds): 0.690
 mean_test_score  std_test_score  param_learning_rate  param_max_leaf_nodes  param_max_iter
           0.690           0.008                0.012                    13             505
           0.690           0.008                0.011                     9             343
           0.686           0.010                0.014                    40             293
           0.680           0.014                0.062                    35             132
           0.680           0.010                0.048                    23             247
```

**What just happened?** The winners all have a *small* learning rate with many rounds and modest tree sizes: slow, heavily regularized boosting. The top two configurations differ by less than their fold-to-fold standard deviation (0.008), so "the best" is really "one of several equally good". Don't over-interpret the exact values. Tuned HGB scores 0.677 on validation.

### Step 7 — Impurity vs permutation importance (8 min)

Add a column of pure random noise, fit a random forest with smaller leaves (`min_samples_leaf=5`), and compare its impurity importances (training data) with permutation importances (validation data, `scoring="roc_auc"`, 5 repeats):

```text
                        impurity  impurity_rank  permutation  perm_rank
lines_added               0.1362            1.0       0.0340        1.0
author_tenure_days        0.1263            2.0       0.0124        7.0
random_noise              0.1150            3.0       0.0015       13.0
lines_deleted             0.1122            4.0       0.0223        2.0
hour_of_day               0.0859            5.0       0.0067       10.0
author_recent_failures    0.0573            6.0       0.0202        4.0
files_changed             0.0561            7.0       0.0074        9.0
repo                      0.0510            8.0       0.0010       14.0
top permutation features (tuned HGB): ['lines_added', 'author_recent_failures', 'dependency_update', 'runner_os', 'tests_changed']
```

Open `day014_permutation_importance.png` for the tuned HGB's permutation importances, with boxes showing the spread over 10 shuffles.

**What just happened?** Impurity importance ranks **pure noise third**. That's the high-cardinality bias: a continuous random column offers thousands of split points, and the deep trees used them to memorise training noise. Permutation importance on validation data sees through it (rank 13, with a drop of 0.0015). `author_tenure_days` (continuous) and `repo` (many levels) are inflated in the same way. Meanwhile, binary features like `dependency_update` can't appear high in an impurity ranking even when they matter, because each offers only one split point. If someone shows you `feature_importances_` from a deep forest, ask for the permutation version.

### Step 8 — The honest comparison (7 min)

Fit the Day 11 logistic regression on the same training rows and rank everything on validation:

```text
validation ROC-AUC, best first
  random forest                      0.678
  XGBoost (early stopping)           0.677
  HistGradientBoosting (tuned)       0.677
  HistGradientBoosting (defaults)    0.673
  logistic regression                0.673
  boosting by hand (200 rounds)      0.671
  tree depth=6                       0.632
  tree depth=3                       0.598
  tree unlimited                     0.547
```

Then open test once, for the two finalists, with a paired bootstrap of the ROC-AUC difference (1,000 resamples of row indices):

```text
TEST  logistic=0.682  tuned HGB=0.691  difference (HGB - LR) 95% CI [-0.002, +0.019]
```

**What just happened?** All of the ensembles beat single trees by a wide margin. But the best ensembles beat a plain logistic regression by about 0.005 on validation, and on test the interval for the difference includes zero. The improvement *might* be real but small. Why so little?

- **The ceiling is low.** The true generating process only reaches about 0.71 ROC-AUC (Day 11). Every model here is within a few hundredths of it. There's very little signal left for any model to find.
- **The signal is mostly additive.** This dataset's failure probability is, by construction, mostly a sum of separate effects in log-odds space: so much for churn, so much for a dependency update, so much for Windows, and so on. That's *exactly* the shape logistic regression assumes. The only structure trees can exploit and a linear model can't is a couple of interactions, like the one your depth-3 tree found. They're real, but they affect a small fraction of runs.

This is common on real tabular data too: a well-featured linear model is often within noise of gradient boosting. Before you deploy an ensemble, ask what it costs: 300 trees vs 35 coefficients, harder explanations and slower inference. On this evidence, a reasonable engineer could ship either. Tomorrow you'll try the other lever, giving the *linear* model the interactions explicitly.

Commit your script and plots to `ml-lab`.

## Reflect (15 min)

### Check your understanding

1. Compute the Gini impurity of a node with 30% failures. What's the size-weighted Gini of a split into two equal halves with 10% and 50% failures? Is it a good split?
2. Random forests average deep trees; gradient boosting adds shallow ones. Which mainly reduces variance, and which mainly reduces bias?
3. For log loss, what is the "residual" each boosting round fits, and where have you seen it before?
4. Why must the early-stopping set come from training data rather than validation data?
5. A colleague's slide says "author tenure is the second most important driver of failures", citing `feature_importances_` from a random forest. What do you ask?
6. Tuned HGB beat logistic regression by 0.009 ROC-AUC on test, with a paired 95% CI of [−0.002, +0.019]. Write the two-sentence recommendation you'd give your team.

<details>
<summary>Answers</summary>

1. $G = 2(0.3)(0.7) = 0.42$. The children give $2(0.1)(0.9) = 0.18$ and $2(0.5)(0.5) = 0.5$, so the weighted value is $0.5 \times 0.18 + 0.5 \times 0.5 = 0.34$. It's a reduction of 0.08, which is a good split by CI standards (the real root split only gained 0.005).
2. Bagging/random forests mainly reduce variance. Boosting mainly reduces bias (and needs early stopping to keep variance in check).
3. $y - \hat{p}$: the negative gradient of log loss with respect to the log-odds. It's the same term as in Day 10's logistic-regression gradient.
4. Early stopping is a model-selection decision. Using validation for it makes the validation score optimistic and leaves you no clean comparison set.
5. Which importance? Impurity importance is biased towards continuous, high-cardinality features like tenure. Ask for permutation importance on held-out data with its spread, plus the caveat that it describes the model, not causes.
6. For example: "Gradient boosting is at best about 0.01 ROC-AUC better than logistic regression, and the difference isn't statistically clear. Given the extra serving and explanation cost, ship logistic regression now and revisit boosting if features with more non-linear structure are added."

</details>

### Journal prompt

Where in your infrastructure work do you average many noisy signals (bagging) and where do you iteratively correct the last mistake (boosting)? Think of retries, canary analysis or alert correlation. Which one fails more gracefully?

### Study with NotebookLM

Add to your **Week 3** notebook: this session file; scikit-learn's [Ensembles](https://scikit-learn.org/stable/modules/ensemble.html) and [Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html) pages; Terence Parr and Jeremy Howard's [How to explain gradient boosting](https://explained.ai/gradient-boosting/).

Prompts:

- "Walk me through three rounds of gradient boosting on a five-row binary dataset with numbers, using log loss residuals."
- "Quiz me on which XGBoost hyperparameters increase capacity and which regularize."
- "Explain why impurity-based feature importance favours high-cardinality features, with a concrete example."

## Stretch goals (optional)

1. **Native interactions in the linear model.** Add a single column, `(lines_added > 105) & (tests_changed == 0)`, to the logistic regression. How much of the gap to gradient boosting does it close? (Tomorrow does this properly.)
2. **Drop-column importance.** For the top five permutation features, retrain HGB without each one and measure the validation drop. Compare with permutation importance for the correlated pair `lines_added`/`lines_deleted`.
3. **SHAP (SHapley Additive exPlanations) preview.** Install `shap` in a scratch environment and plot a summary for the tuned HGB. Does it agree with permutation importance? (Explainability is covered properly in Month 3.)

## Further reading

- scikit-learn, [Decision Trees](https://scikit-learn.org/stable/modules/tree.html) and [Ensembles: gradient boosting, random forests, bagging, voting, stacking](https://scikit-learn.org/stable/modules/ensemble.html).
- XGBoost docs, [Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html) and [XGBoost Parameters](https://xgboost.readthedocs.io/en/stable/parameter.html).
- Chen and Guestrin, [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754) (KDD 2016).
- Parr and Howard, [How to explain gradient boosting](https://explained.ai/gradient-boosting/) and Parr et al., [Beware Default Random Forest Importances](https://explained.ai/rf-importance/).
- Strobl et al., [Bias in random forest variable importance measures](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-8-25), *BMC Bioinformatics* (2007).
- Bergstra and Bengio, [Random Search for Hyper-Parameter Optimization](https://www.jmlr.org/papers/v13/bergstra12a.html), *JMLR* (2012).
- MLU-Explain, [Decision Trees](https://mlu-explain.github.io/decision-tree/) and [Random Forest](https://mlu-explain.github.io/random-forest/).

## New terms

decision tree, impurity, Gini impurity, entropy, information gain, interaction, bagging (bootstrap aggregating), random forest, boosting, learning rate (shrinkage), gradient boosting, residual, early stopping, XGBoost (eXtreme Gradient Boosting), HistGradientBoosting (HGB), grid search, random search, Bayesian optimization, impurity-based importance (mean decrease in impurity, MDI), permutation importance
