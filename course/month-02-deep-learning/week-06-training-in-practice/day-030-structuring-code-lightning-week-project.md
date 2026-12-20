# Day 30 — Structuring training code: configs, seeds, PyTorch Lightning + week project

> **Month 2 · Week 6 · Session 30 of 120** · ~2 hours · *Friday: consolidation and project day*
> **Prerequisites:** Days 24–29 (the training loop, optimization, regularization, checkpoints, HPO), Day 16 (MLflow), Day 15 (pipelines)
> **You will leave with:** a training codebase organised so that a run is fully described by a config file and a seed, a PyTorch Lightning version of the Day 24 trainer logged to MLflow, and a verified reproducibility test, plus a consolidated picture of Week 6

## Learning objectives

- **Separate** a training project into data, model, trainer and configuration, and say what belongs in each.
- **Write** a validated, typed configuration with defaults, a YAML file and command-line overrides.
- **Seed** a run properly and state what determinism does and doesn't guarantee.
- **Refactor** a hand-written PyTorch loop into a Lightning `LightningModule`, `LightningDataModule` and `Trainer`, with callbacks and MLflow logging.
- **Test** reproducibility: the same config gives the same result; a different seed gives a different one.
- **Consolidate** Week 6.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 29 |
| 0:10–0:40 | Learn | Structure of a training project; configs; seeds and determinism; what Lightning gives you |
| 0:40–1:05 | Build | Read and run the Lightning trainer; override the config; check reproducibility |
| 1:05–1:45 | Week project | Build (or extend) a config-driven trainer to a spec |
| 1:45–2:00 | Reflect | Week review quiz + journal + NotebookLM |

## Warm-up (10 min)

1. Why is a search's winning validation score optimistically biased?
2. Both TPE and random search reached 0.4837 validation loss with different hyperparameters. What does that suggest?
3. What do the parent and the child runs hold in a nested-run search?
4. Name two things beyond the model weights that you must save to resume exactly.

<details>
<summary>Answers</summary>

1. You keep the best of many noisy scores (the winner's curse), so part of its advantage is luck.
2. A flat loss surface near the optimum (many equivalent configurations), and a ceiling set by the data.
3. Parent: the study's setup and its summary (best parameters, final test score). Child: one trial's hyperparameters, its validation curve and its COMPLETE/PRUNED state.
4. Any two of: optimizer state, scheduler state, epoch/step and history, RNG state, gradient scaler.

</details>

## Learn (30 min)

### 1. From a script to a project

A notebook that trains a model is an experiment. A training *project* is something a colleague (or you, six months from now) can run, change and trust. The shape that works at every scale separates four concerns:

| Concern | Holds | Changes when |
| --- | --- | --- |
| **Data** | Loading, splitting, transforms, the dataloaders | The dataset or its features change |
| **Model** | The architecture and its loss | You try a new network |
| **Trainer** | The loop, the optimizer, checkpoints, logging, devices | Rarely: it should be generic |
| **Config** | Every number and choice that differs between runs | Every experiment |

The golden rule: **nothing that affects the result is hard-coded in the script**. If a learning rate lives on line 87, then "which learning rate did run 14 use?" has no answer except reading the code at the commit, if you're lucky enough that it was committed.

> **Infra analogy.** This is the twelve-factor app and infrastructure-as-code applied to training. Config separated from code, config checked into version control, every run launched from `config + commit SHA + data version`, nothing configured by clicking. A training run is a deployment, and the config is its manifest.

### 2. Configuration

What makes a good training configuration?

- **Typed and validated.** A `dataclass` (or Pydantic model) with defaults. A typo like `learning_rate: 0.1` should be an *error*, not a silently ignored key. Out-of-range values (a dropout of 1.5) fail at load time, not after an hour of training.
- **Layered.** Defaults in code, then a YAML file for the experiment, then command-line overrides for one-off tweaks: `--set lr=0.003`.
- **Fully recorded.** The *resolved* config (after all layers) is logged with the run, as parameters and as an artifact. This is the thing you'll want in a year.
- **Frozen.** Don't mutate it during the run. Pass it down; derive values in the code that uses them.

Libraries do this for you at different levels of ceremony: plain `dataclasses` + YAML (what we use: zero dependencies beyond PyYAML), **Hydra**/OmegaConf (composition and sweeps), Pydantic Settings (validation and environment variables), and Lightning's `LightningCLI` (command-line and YAML generated from your class signatures). Pick the lightest that works; the principle is the same.

### 3. Seeds and determinism

A **seed** initialises a random number generator so that "random" choices (weight init, shuffling, dropout masks) repeat. In a PyTorch project several sources of randomness exist: Python's `random`, NumPy, PyTorch (CPU and each GPU) and the `DataLoader` worker processes. `lightning.seed_everything(seed, workers=True)` seeds all of them.

Seeding gives you **repeatability on the same machine and software versions**. It doesn't guarantee:

- **Cross-hardware identity.** A different CPU or GPU, different library versions or a different number of threads can change floating-point summation order, so results differ in the last digits and then diverge.
- **Determinism of every operation.** Some GPU kernels (atomics in scatter operations, some convolution algorithms) are non-deterministic by default. `torch.use_deterministic_algorithms(True)` (Lightning: `Trainer(deterministic=True)`) makes PyTorch use deterministic implementations or raise an error when it can't, at some cost in speed.

The practical policy:

1. Seed everything, and *log the seed*.
2. Use `deterministic=True` for debugging and for tests that assert identical results.
3. For *claims about model quality*, run several seeds and report the spread (Day 24), because a single seed's win is a coin flip.

### 4. What PyTorch Lightning gives you

**PyTorch Lightning** is a library that removes the boilerplate of the training loop while leaving you in charge of the science. You organise code into:

- A **`LightningModule`**: the model *plus its training logic*: `training_step`, `validation_step`, `test_step`, `configure_optimizers`. It holds what changes between experiments.
- A **`LightningDataModule`**: `setup()`, `train_dataloader()`, `val_dataloader()`, `test_dataloader()`. It makes the data pipeline a reusable, testable object.
- A **`Trainer`**: the loop, written once and tested by millions: epochs, gradient accumulation, mixed precision (`precision="bf16-mixed"`), checkpointing, early stopping, multi-GPU (`devices=..., strategy="ddp"`, Day 39), logging, and resuming (`trainer.fit(..., ckpt_path=...)`).
- **Callbacks**: pluggable behaviours such as `EarlyStopping`, `ModelCheckpoint` and `LearningRateMonitor`.
- **Loggers**: `MLFlowLogger`, TensorBoard, Weights & Biases, and others.

What you stop writing: `.to(device)` everywhere, the epoch loop, `model.train()`/`model.eval()` toggling, `optimizer.zero_grad()`, AMP boilerplate, checkpoint code (Day 27's, done for you, including optimizer and scheduler state), and the DDP setup.

What Lightning *doesn't* do: decide your architecture, find your bugs (Day 25's overfit-one-batch test still applies: `Trainer(overfit_batches=1)` does it), or make a bad experiment good. And the abstraction has a cost: when something goes wrong, you debug through the framework. That's why we first wrote the raw loop (Day 24): you know what the Trainer is doing for you.

> **In production.** Whether to use Lightning is a team decision, not a law. Large organisations often wrap their own trainer; research labs often write raw PyTorch. The things that must *not* be optional are the config object, the seed, the logged run and the checkpoint. If your team uses a different framework (Hugging Face `Trainer`, Accelerate, Composer), the same four concerns apply.

## Build (25 min)

Reference: [lightning_train.py](../../../labs/week_06/lightning_train.py), with the configs [base.yaml](../../../labs/week_06/configs/base.yaml) and [smoke.yaml](../../../labs/week_06/configs/smoke.yaml).

### Step 1 — Read the structure (10 min)

Open `lightning_train.py`. In order:

1. **`TrainConfig`**: a frozen dataclass with defaults, a `__post_init__` validator, `load()` (defaults, then YAML, then `--set key=value` overrides; unknown keys are an error) and `to_yaml()`.
2. **`CIDataModule`**: wraps the Week 5 `make_tabular_data` (the same CI-runs time split) and provides the three dataloaders. The loaders get a seeded generator so shuffling is repeatable.
3. **`LitClassifier`**: the Day 24 MLP, with `BCEWithLogitsLoss`, AdamW and cosine annealing in `configure_optimizers`, and validation loss and AUC logged each epoch.
4. **`run()`**: seeds, builds the trainer with `EarlyStopping`, `ModelCheckpoint(save_top_k=1)` and `LearningRateMonitor`, an `MLFlowLogger` and `deterministic=True`; fits; tests *once* with the best checkpoint; attaches the resolved config YAML and the best checkpoint as artifacts of the MLflow run.

Compare with Day 24: the model, loss and optimizer are the same. The epoch loop, the early-stopping logic, the best-weights restore and the metric bookkeeping have vanished into the Trainer and the callbacks.

### Step 2 — Run it (5 min)

```bash
uv run python -m labs.week_06.lightning_train --config labs/week_06/configs/base.yaml
```

It prints the resolved config and a JSON summary. In the reference run (about 50 seconds, mostly building the dataset):

```text
"best_val_loss": 0.4859994351863861,
"test_auc": 0.7213530540466309,
"epochs_run": 11,
```

Early stopping (patience 4) ended the run after 11 epochs, and the best checkpoint's test AUC is 0.7214. That's within noise of the Day 24 baseline and of every tuned model from Day 29, which is the same finding for the fourth time: the ceiling is set by the data.

Override the config from the command line, with no code changes:

```bash
uv run python -m labs.week_06.lightning_train --config labs/week_06/configs/base.yaml \
    --set lr=0.003 --set "hidden=[128,64]"
```

This one completed with a best validation loss of 0.4862 and a test AUC of 0.7190. The overrides are in the logged config, and a typo fails fast:

```bash
uv run python -m labs.week_06.lightning_train --set learning_rate=0.1
# ValueError: unknown config keys ['learning_rate']; valid keys: ['batch_size', 'dropout', ...]
```

### Step 3 — Check reproducibility (10 min)

Run the smoke configuration (a 16-unit network for at most three epochs) twice, then with another seed:

| Run | Best val loss | Test AUC |
| --- | --- | --- |
| `smoke.yaml` | 0.48873120 | 0.7147 |
| `smoke.yaml` again | 0.48873120 | 0.7147 |
| `smoke.yaml`, `seed=1` | 0.49116555 | 0.7086 |

Identical to all digits for the same config, different for a different seed. That's the property you test automatically: `test_lightning_runs_are_reproducible_per_seed` in `labs/week_06/test_day_026_030.py` asserts the first two are equal and the third differs. Run it:

```bash
uv run pytest labs/week_06 -q
```

Finally look at the run in MLflow: the parameters (`hidden`, `lr`, ...), the per-epoch `train_loss`, `val_loss`, `val_auc` and learning-rate curves, the artifacts `config/config-<run>.yaml` and `checkpoint/best.ckpt`. That artifact plus the git commit and the data version is a complete recipe.

## Week project (40 min): a config-driven, tracked training CLI

**Scenario.** Your team will train many variants of the CI-failure model. You will deliver the trainer they will all use, and the standard it has to meet is what the rest of the course (and the Month 2 capstone) builds on.

**Specification.** Build `ml-lab/week06/train.py` (or extend the reference) so that:

1. `python train.py --config configs/base.yaml --set key=value ...` runs a training job.
2. Configuration is a typed, validated object; unknown keys and out-of-range values fail before any training happens.
3. The run is seeded; with `deterministic=True`, running twice gives identical results.
4. The model, data and trainer are separate classes or modules that can be imported and tested individually.
5. Every run logs to MLflow: all parameters, per-epoch curves, the best checkpoint, the resolved config as an artifact and the final test metric (computed *once*, with the best checkpoint).
6. A `--config configs/smoke.yaml` run completes in under a minute and is used by a CI job.

**Acceptance criteria**

- Two runs with the same config produce identical validation loss (a test proves it).
- A run with a different seed differs.
- `--set learning_rate=0.1` is rejected with a message listing the valid keys.
- The MLflow run contains the config artifact and the checkpoint, and you can reproduce the run from *only* those plus the commit.
- A GitHub Actions workflow runs `ruff`, `pytest` and the smoke config on pull requests (reuse your Day 19 workflow).

**Rubric** (self-assessed, 2 points each, 10 total)

| Points | Criterion |
| --- | --- |
| 2 | Config is typed, layered (defaults, file, CLI) and validated |
| 2 | Reproducibility is *tested*, not assumed |
| 2 | Data, model and trainer are separable (you can instantiate the model without the data) |
| 2 | MLflow run is complete enough to reproduce the result |
| 2 | CI runs the smoke config and fails on a regression |

**Stretch.** Combine this trainer with Day 29's search: make `run()` the objective of an Optuna study, with every trial a nested run that logs its resolved config. Then add `precision` and `accelerator` to the config so that the same file runs on a laptop CPU and, with `bf16-mixed`, on a GPU.

## Reflect (15 min)

### Week 6 review

| Day | The one-line takeaway | Evidence you produced |
| --- | --- | --- |
| 26 | Initialization keeps signals alive; the LR range test finds the stable rate; schedules matter for the endpoint; normalization matters at depth; AdamW ≠ Adam with L2 | 30-layer activation stds; AdamW vs Adam decay (0.9512/0.6050 vs 0.5368) |
| 27 | A smaller model beats most regularizers on 1,000 rows; a checkpoint must hold *all* state, written atomically | Six regularizers compared; a bit-exact resume |
| 28 | Training memory ≈ 16 bytes per parameter for Adam, plus activations; low precision needs hardware support | Measured 16 B/param; a memory calculator; autocast on CPU |
| 29 | HPO needs a budget, pruning and nested-run logging; tuning is only worth it if it beats the noise | 40 nested MLflow runs; tuned test AUC 0.7208 vs untuned 0.7214 |
| 30 | A run is a config + seed + commit + data version; Lightning removes the loop, not the thinking | A config-driven trainer with a reproducibility test |

### Check your understanding

1. Why does `TrainConfig.load` reject unknown keys instead of ignoring them?
2. List four sources of randomness in a PyTorch training job.
3. The same config gives identical results on your laptop but slightly different ones on a CI runner. Is that a bug?
4. What belongs in a `LightningDataModule` and not in a `LightningModule`?
5. You want to compare two configurations that differ in the learning rate. Why is a single run of each not enough?
6. What does Lightning handle that you wrote by hand on Day 24, and what's still your job?
7. You can say "run 14 used lr=0.003" in three places: the code, the YAML file and the MLflow run. Which one is authoritative?

<details>
<summary>Answers</summary>

1. A typo (`learning_rate` for `lr`) would silently run with the default and give a plausible but wrong experiment. Failing fast is far cheaper.
2. Python's `random`, NumPy, PyTorch CPU (init, dropout) and CUDA generators, and the DataLoader's shuffling and worker processes.
3. Not necessarily. Different hardware or library versions change floating-point operation order, so determinism is only promised on the same environment. Record the environment (lock file, hardware) with the run, and compare on metrics with a tolerance.
4. Data preparation, splits and the dataloaders: everything about *what* is fed to the model, so that it can be tested and reused without the model.
5. Seed-to-seed spread is about ±0.01 AUC; a single run can't distinguish a real improvement from noise. Run several seeds each and compare the spread.
6. Handled: the device placement, loop, train/eval modes, zero_grad/backward/step, early stopping and checkpointing (via callbacks), and the logging plumbing. Still yours: the architecture, loss, data, the split, the config, the evaluation protocol and the debugging.
7. The MLflow run: it records what actually ran. The YAML is the intent, and the code is subject to later change. (The config artifact on the run *is* the resolved config.)

</details>

### Journal prompt

In `ml-lab/journal/day-030.md`: *"Write a one-page 'training project standard' for your team: the four concerns, the config rules, the seed policy, and the three things a run must log. Then write a 3-sentence retrospective on Week 6: what surprised you most (my vote: how little tuning helped), and what you want to use in your work on Monday."*

### Study with NotebookLM

Add to your Week 6 notebook: this session file, Days 26–29, the [Lightning documentation](https://lightning.ai/docs/pytorch/stable/) (LightningModule, DataModule, Trainer, callbacks) and the Hydra documentation intro.

Prompts to run:

1. "Create a spaced-repetition deck of 20 question-answer cards covering Week 6, mixing numbers (bytes per parameter, weight decay per step) and concepts."
2. "Compare hand-written PyTorch loops, PyTorch Lightning, and the Hugging Face Trainer: what does each hide, and when would you choose each?"
3. "Explain what `deterministic=True` guarantees and what it doesn't, with three examples of things that can still differ between two machines."

## Stretch goals (optional)

- Use `Trainer(overfit_batches=1)` or `fast_dev_run=True` as Day 25's smoke test inside the CI workflow.
- Replace the dataclass config with Pydantic and add cross-field validation (for example, `patience < max_epochs`).
- Add `precision="bf16-mixed"` as a config option and confirm it still runs on CPU (note the Day 28 result about speed).
- Add `LightningCLI` to a copy of the module and compare how much config code it removes.

## Further reading

- Lightning docs, [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/): start with "Lightning in 15 minutes" and the Trainer and callbacks pages.
- PyTorch docs, [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html).
- [The Twelve-Factor App](https://12factor.net/), factor III (Config): the infra principle behind today.
- Hydra, [Getting started](https://hydra.cc/docs/intro/) and MLflow, [`mlflow.pytorch.autolog` and Lightning](https://mlflow.org/docs/latest/ml/deep-learning/pytorch/).
- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml): rule 4 ("keep the first model simple, get the infrastructure right") is today's theme.

## New terms

config (typed, layered, frozen), override, resolved config, seed, determinism, repeatability vs reproducibility, `LightningModule`, `LightningDataModule`, `Trainer`, callback, logger, `ModelCheckpoint`, `EarlyStopping`, `LearningRateMonitor`, `seed_everything`, smoke config
