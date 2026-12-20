# Day 29 — Hyperparameter optimization with Optuna and MLflow nested runs

> **Month 2 · Week 6 · Session 29 of 120** · ~2 hours
> **Prerequisites:** Day 16 (MLflow tracking), Day 26 (the knobs), Day 27 (overfitting and the validation set), Day 12 (confidence intervals and noise)
> **You will leave with:** a hyperparameter search that logs every trial as an MLflow nested run, an understanding of what samplers and pruners actually do, and, just as important, a clear-eyed view of what tuning *can't* do: on this problem it produced no measurable gain, and you'll see why

## Learning objectives

- **Distinguish** parameters, hyperparameters and the search space, and write a search space with the right scales.
- **Compare** grid, random and Bayesian (TPE) search, and say when each is appropriate.
- **Use** Optuna's study, trial, sampler and pruner abstractions to run a search with early pruning.
- **Log** a search to MLflow as a parent run with one nested child run per trial.
- **Avoid** the selection-bias trap: tune on validation, report once on test, and judge improvements against noise.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 28 |
| 0:10–0:45 | Learn | What HPO is; grid vs random vs TPE; pruning; nested runs; overfitting the validation set |
| 0:45–1:45 | Build | Two 20-trial studies; inspect the nested runs; compare against the untuned baseline |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. What are the four things in GPU memory when training with Adam, and how many bytes per parameter do the first three take in FP32?
2. Why does FP16 need loss scaling?
3. A 7B model needs about 112 GB of model state to train with Adam. Where does that come from?
4. Name two questions you'd ask before renting a GPU node.

<details>
<summary>Answers</summary>

1. Weights, gradients, optimizer state, activations. 4 + 4 + 8 = 16 bytes per parameter.
2. Its smallest normal value is about 6e-5 and its maximum about 65,504, so small gradients underflow; scaling the loss up shifts them into range.
3. 7e9 parameters × 16 bytes.
4. For example: does it fit (with a margin), is there quota, is capacity available in the region, is it spot (and do we checkpoint), what is the interconnect.

</details>

## Learn (35 min)

### 1. What is hyperparameter optimization?

**Parameters** are learned by training (weights). **Hyperparameters** are choices you make before training: learning rate, width, depth, dropout, weight decay, batch size. **Hyperparameter optimization (HPO)** is the search for good values by *training many models and comparing their validation scores*.

Every trial is a full training run, so HPO multiplies your compute bill by the number of trials. That makes it an engineering problem of budgets, parallelism and bookkeeping as much as a statistical one.

The **search space** is the set of values you allow. Write it with care:

- Use a **log scale** for anything that spans orders of magnitude (learning rate, weight decay, widths). Sampling a learning rate uniformly between 1e-4 and 1e-1 would put 90% of the trials above 1e-2.
- Use **categorical** choices for small sets (batch size ∈ {64, 128, 256, 512}).
- Keep the space *small and sensible*. Every added dimension makes the search harder, and ranges that include obviously broken values (a learning rate of 10) waste trials.

### 2. Grid, random and Bayesian search

| Method | How it picks the next trial | Notes |
| --- | --- | --- |
| **Grid** | Every combination of a fixed set of values | The number of trials explodes (5 values × 6 dimensions = 15,625). Spends equal effort on unimportant dimensions |
| **Random** | Independent samples from the space | Bergstra and Bengio (2012): beats grid when only a few hyperparameters really matter, which is almost always, because each trial tests a *new* value of every dimension |
| **Bayesian / model-based** | Builds a model of "score given hyperparameters" from earlier trials and samples where good results are likely | Can be more sample-efficient, especially when trials are expensive. Optuna's default is the **Tree-structured Parzen Estimator (TPE)**: it fits one density to the good trials and one to the bad, and samples where the ratio is high |

Random search is a strong baseline that is embarrassingly parallel; model-based methods are worth it when each trial costs minutes to hours and you can't afford many. They won't rescue a bad search space.

### 3. Optuna's vocabulary

[Optuna](https://optuna.org/) is a Python framework with a "define-by-run" API: the search space is described *inside* the objective function.

- **Study**: the whole optimization. Has a direction (`minimize` a validation loss), a sampler, a pruner and, optionally, a **storage** (a database such as SQLite or PostgreSQL, so you can stop, resume and run workers in parallel).
- **Trial**: one evaluation. `trial.suggest_float("lr", 1e-4, 1e-1, log=True)` both declares and samples a hyperparameter.
- **Sampler**: the algorithm that proposes values (TPE, random, CMA-ES, and others).
- **Pruner**: a policy that *stops* unpromising trials early. The training loop reports an intermediate value each epoch with `trial.report(value, step)` and asks `trial.should_prune()`. The **median pruner** stops a trial whose intermediate value is worse than the median of earlier trials at the same step. Pruning cuts compute dramatically when most trials are clearly bad after a few epochs.

> **Infra analogy.** A study is a job queue, a trial a job, and the pruner is a circuit breaker that kills jobs which are plainly failing. The storage is the shared state (like a Terraform backend) that lets multiple workers cooperate. The analogy breaks at the sampler: the "scheduler" learns from the results as they arrive.

### 4. Logging a search: nested runs in MLflow

A search produces dozens or hundreds of runs. Log them as a tree:

- One **parent run** for the study: the sampler, the budget, and the *summary* (best parameters, best validation loss, final test score).
- One **nested child run** per trial: its hyperparameters, its validation curve and its pruned/complete state.

In code: `mlflow.start_run(run_name="study")` and, inside the objective, `mlflow.start_run(nested=True)`. MLflow records the relationship in the child's `mlflow.parentRunId` tag, and the UI collapses the children under the parent. Without nesting, a 100-trial search would bury everything else in your experiment.

(The `optuna-integration` package also ships an `MLflowCallback`. We write the nesting ourselves because it is ten lines and gives control over what is logged.)

### 5. The trap: overfitting the validation set

Each trial is scored on the validation set, and you keep the best. With many trials and noisy scores, the winner is partly *lucky*: its validation score is optimistic. This is the **winner's curse** or selection bias, and it is Day 11's data-splitting rule applied to hyperparameters:

- Tune on **validation**.
- Evaluate the selected configuration on **test**, once.
- Compare any improvement with the noise floor (Day 12's bootstrap intervals, Day 24's seed-to-seed spread of about ±0.01 AUC). An improvement smaller than the noise is not an improvement.

> **In production.** Treat the search *configuration* (space, budget, sampler, seed, data version) as an artifact. A model whose hyperparameters came from a search nobody can reproduce is as unauditable as one trained on an unknown dataset. Log it on the parent run and tag the winner so the registry (Day 38) can point back to it.

## Build (55 min)

Reference: [day_029_optuna_mlflow.py](../../../labs/week_06/day_029_optuna_mlflow.py) and [hpo.py](../../../labs/week_06/hpo.py).

```bash
uv run python labs/week_06/day_029_optuna_mlflow.py
```

The script runs two 20-trial studies on the CI-runs data (engineered features, time split), one with TPE and one with random search: about 70 and 130 seconds in the reference run. Each trial trains up to 12 epochs of an MLP with AdamW. The search space has six dimensions: number of hidden layers (1–3), width (16–256, log), learning rate (1e-4 to 1e-1, log), weight decay (1e-6 to 1e-1, log), dropout (0–0.5) and batch size (64–512). A median pruner starts judging after 5 trials and 3 epochs.

### Step 1 — Two searches (15 min)

```text
tpe     best val loss 0.4837  complete 13  pruned 7  val AUC 0.6941  test AUC 0.7208  (70s)
        best params: {'n_layers': 1, 'width': 108, 'lr': 0.00092, 'weight_decay': 2e-05, 'dropout': 0.371, 'batch_size': 128}
random  best val loss 0.4837  complete 10  pruned 10  val AUC 0.6954  test AUC 0.7197  (130s)
        best params: {'n_layers': 1, 'width': 27, 'lr': 0.00128, 'weight_decay': 0.0127, 'dropout': 0.0486, 'batch_size': 256}
```

**What just happened?** Both samplers reached the *same* best validation loss, 0.4837, with very different hyperparameters: a 108-wide net with 37% dropout, and a 27-wide net with almost none. Two lessons:

1. **The loss surface is flat near the optimum.** Many configurations are equivalent, as expected for a problem where a logistic regression is nearly as good as the network (Day 24). One hidden layer won both searches; extra depth only added ways to overfit.
2. **The importance of a hyperparameter depends on the problem.** Here, it's width, depth and learning rate rather than the fine detail of regularization, and the search can't tell you which, unless you analyse it.

TPE had 13 completed and 7 pruned trials, random 10 and 10. Sampler differences at 20 trials are mostly luck, so don't over-read them: a 20-trial budget is far too small for a six-dimensional space to show the advantage of TPE.

### Step 2 — Inspect the runs (10 min)

```text
experiment 'day-29-hpo': 2 parent runs, 40 nested trial runs
  study-tpe    test_auc=0.7208  children=20 {'COMPLETE': 13, 'PRUNED': 7}
  study-random test_auc=0.7197  children=20 {'COMPLETE': 10, 'PRUNED': 10}
best single trial run: trial-017 val loss 0.4837
```

(Trial run names restart at `trial-000` in each study, so the name `trial-017` alone doesn't say which study it belongs to. Look at its parent.)

Open the MLflow UI against the lab's SQLite store:

```bash
uv run mlflow ui --backend-store-uri sqlite:///labs/week_06/output/mlflow.db --port 18200
```

(any free port works; the course's Month 2 range is 18200–18299). In the experiment table, expand a parent run (`study-tpe`) to see its children. Click a trial, and its `val_loss` metric is a curve over epochs; the `optuna.state` tag says `COMPLETE` or `PRUNED`, and pruned trials have short curves. Use the *chart view* with the parent's children selected, to overlay all validation curves: you'll see the pruned trials stop early and the bad ones sit well above the rest.

### Step 3 — The honest test (15 min)

For each study the script retrains the winner once and measures validation and test AUC:

| Study | Best val loss | Val AUC | Test AUC |
| --- | --- | --- | --- |
| TPE | 0.4837 | 0.6941 | 0.7208 |
| Random | 0.4837 | 0.6954 | 0.7197 |
| Untuned Day 24 baseline | n/a | n/a | 0.7214 |

**Tuning gave no gain.** The tuned models score 0.7208 and 0.7197 on test; the untuned model from Day 24 scored 0.7214. The differences (about 0.001) are an order of magnitude smaller than the ±0.01 seed noise. The 40 minutes of compute a bigger search would cost would buy you nothing.

Is that a failure? No: it's the correct finding, and the one most tutorials omit. The reasons stack up:

1. The problem has a **low ceiling**. The labels are mostly additive in the features, and the ceiling is set by the data (about 0.72 AUC), not by the network's configuration.
2. The default configuration was already **near the flat part** of the surface.
3. Tuning on 20 trials, you select partly on noise (the winner's curse), so some of the "tuned" optimum is luck.

The case where HPO pays is when the default is far from the optimum: a learning rate off by 10×, a model too wide for the data, a missing regularizer. A cheap range test (Day 26) and a few random trials catch that. A 200-trial Bayesian search on a problem whose ceiling is set by the data is mostly an expensive way to feel diligent.

> **Checkpoint.** Before you launch any search, write down (1) the untuned baseline's score with a seed-noise interval, (2) the improvement that would be worth the compute. If the best trial doesn't clear both, ship the baseline.

### Step 4 — Make it scale (15 min, reading)

The lab runs trials sequentially. For real searches:

- **Parallel workers.** Give each worker the same `storage="postgresql://..."` (or an SQLite file for a few workers) and `study_name`, and Optuna coordinates through the database. With MLflow, point every worker at a shared tracking server (Day 38 on Databricks gives you one).
- **Budget in time, not trials.** `study.optimize(objective, timeout=3600)`.
- **Reproducibility.** Seed the sampler (`TPESampler(seed=...)`) and the training (`seed + trial.number`, as the lab does) so that a given trial can be re-run.
- **Importance analysis.** `optuna.importance.get_param_importances(study)` estimates which hyperparameters mattered, which tells you where to focus next time.
- **Multi-objective studies.** Optimise accuracy *and* latency or model size together and get a Pareto front.

> **Not executed in the reference run:** distributed workers with a shared database, and a hosted MLflow tracking server. Expected behaviour per the [Optuna distributed optimization tutorial](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/004_distributed.html).

## Reflect (15 min)

### Check your understanding

1. Why sample the learning rate on a log scale?
2. Why does random search often beat grid search at the same budget?
3. What does a median pruner do, and what does the training loop have to provide for it to work?
4. What do the parent and nested child runs each record in this lab?
5. Both studies reached a validation loss of 0.4837 with different hyperparameters. What does that tell you?
6. Tuned test AUC was 0.7208 and the untuned baseline's was 0.7214. Should you ship the tuned model?
7. Where does the "winner's curse" come from, and how do you guard against it?

<details>
<summary>Answers</summary>

1. The sensible values span orders of magnitude; a log scale gives each decade equal probability. A uniform scale from 1e-4 to 1e-1 would put about 90% of the samples above 1e-2.
2. With a grid, trials share values for each dimension, so an unimportant dimension wastes most of the budget re-testing the same values of the important ones. Random trials test a *new* value in every dimension each time.
3. It stops a trial whose intermediate score is worse than the median of earlier trials at the same step. The loop must report intermediate values (`trial.report`) and check `trial.should_prune()` each epoch.
4. The parent: the sampler, budget and seed, the best parameters, best validation loss and the final validation/test AUC. Each child: one trial's hyperparameters, its validation-loss curve, a trial number and a COMPLETE/PRUNED tag.
5. The surface is flat around the optimum: many configurations are equivalent, and the problem's ceiling is set by the data. You shouldn't read much into the specific "best" hyperparameters.
6. Not on test-AUC grounds: the difference is far below the seed noise. Ship whichever is simpler and cheaper to maintain (arguably the baseline), or make a decision on other criteria (size, latency).
7. The best of many noisy validation scores is optimistically biased. Guard by keeping a separate test set used once, comparing against the noise floor, and not running more trials than the data can support.

</details>

### Journal prompt

In `ml-lab/journal/day-029.md`: *"Write the 'HPO decision rule' you'll use from now on: when do you search, with which sampler and budget, and what evidence would make you stop and ship the baseline? Use today's result as the example."*

### Study with NotebookLM

Add to your Week 6 notebook: this session file, the Bergstra and Bengio paper, the Optuna paper (arXiv 1907.10902) and the MLflow tracking documentation on nested runs.

Prompts to run:

1. "Explain the Tree-structured Parzen Estimator in plain English with a one-dimensional example."
2. "Why can the best of N noisy validation scores be biased, and how large is the bias as N grows? Give a small simulation I can run."
3. "Compare grid, random, TPE and Hyperband for a budget of 50 trials of an expensive deep-learning model."

## Stretch goals (optional)

- Add `optuna.importance.get_param_importances` and plot the result. Which hyperparameter dominates?
- Add a **second objective** (parameter count) and look at the Pareto front with `study.best_trials`.
- Run the study three times with different sampler seeds. How much does the *best validation loss* vary, versus the test AUC of the winner?
- Replace the median pruner with `SuccessiveHalvingPruner` or `HyperbandPruner` and compare the compute used.
- Write a small simulation of the winner's curse: 50 "trials" with true score 0.72 and noise ±0.01, and record the best. How optimistic is it?

## Further reading

- J. Bergstra and Y. Bengio, [Random Search for Hyper-Parameter Optimization](https://www.jmlr.org/papers/v13/bergstra12a.html) (JMLR, 2012).
- T. Akiba et al., [Optuna: A Next-generation Hyperparameter Optimization Framework](https://arxiv.org/abs/1907.10902) (KDD, 2019).
- Optuna docs, [Tutorial](https://optuna.readthedocs.io/en/stable/tutorial/index.html) and [pruners](https://optuna.readthedocs.io/en/stable/reference/pruners.html).
- MLflow docs, [Tracking](https://mlflow.org/docs/latest/ml/tracking/) (parent and child runs).
- Google Research, [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook): the practitioner's guide to tuning.

## New terms

hyperparameter, search space, log-uniform sampling, grid search, random search, Bayesian optimization, Tree-structured Parzen Estimator (TPE), Optuna study / trial / sampler / pruner, median pruner, storage backend, nested run (parent / child), winner's curse, selection bias, Pareto front
