# Day 25 — Debugging training (overfit one batch, loss curves, gradient checks) + week review

> **Month 2 · Week 5 · Session 25 of 120** · ~2 hours · *Friday: consolidation and project day*
> **Prerequisites:** Days 21–24 (neurons, autograd, PyTorch, the training loop)
> **You will leave with:** a debugging routine for neural networks that finds the bug before you burn compute, hands-on experience of seven classic training bugs, a way to check any gradient numerically, and a consolidated picture of Week 5

## Learning objectives

- **Apply** the "overfit one batch" smoke test and interpret its result.
- **Read** a loss curve and name the likely cause: flat, diverging, NaN (not a number), noisy, or train/validation gap.
- **Inspect** per-layer gradient norms and activation statistics to localise a bug.
- **Verify** a gradient numerically with `torch.autograd.gradcheck`.
- **Recognise** silent shape bugs (broadcasting) and pipeline bugs (misaligned labels) that no loss curve reveals directly.
- **Consolidate** Week 5 by diagnosing a set of unknown buggy runs.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 24 |
| 0:10–0:45 | Learn | Why training bugs are silent; the debugging ladder; loss-curve reading; gradient and activation checks; `gradcheck` |
| 0:45–1:15 | Build | Overfit one batch; seven bugs; gradient and activation statistics; `gradcheck`; silent broadcasting |
| 1:15–1:50 | Week project | The bug-hunt challenge: seven unknown runs |
| 1:50–2:00 | Reflect | Week review quiz + journal + NotebookLM |

## Warm-up (10 min)

1. On the CI-runs data, what did the MLP, XGBoost and logistic regression score, roughly, and what's the takeaway?
2. What is the loss of an untrained binary classifier, and what's the loss of the base-rate predictor on this data?
3. What should you do after early stopping triggers?
4. Why does `BCEWithLogitsLoss` want logits?

<details>
<summary>Answers</summary>

1. All within about 0.015 test ROC-AUC (0.71–0.724); logistic regression on engineered features was slightly best. On tabular data with mostly additive structure, deep learning gives no edge.
2. About `log 2 ≈ 0.693`, and about 0.528.
3. Restore the best-epoch weights, and measure on the held-out test set.
4. For numerical stability, it fuses sigmoid and log with the log-sum-exp trick.

</details>

## Learn (35 min)

### 1. Why neural network bugs are different

In ordinary software a bug usually announces itself: an exception, a failed assertion, a wrong output you can see. In a neural network, a bug usually does *nothing visible*. The code runs, the loss prints a number, and the model is simply a bit worse than it should be, or no better than chance. There's no stack trace for "the labels were shuffled relative to the features".

Andrej Karpathy's [recipe for training neural networks](https://karpathy.github.io/2019/04/25/recipe/) puts it as "a 'fast and furious' approach to training neural networks does not work and only leads to suffering", and opens with the point that training failures are *silent*. His antidote, which we adopt, is to build up complexity gradually and verify each layer of the system with a test whose outcome you know in advance.

> **Infra analogy.** It's the difference between a service that crashes and one that returns 200 with subtly wrong data. You'd never ship the latter without synthetic checks, golden files and canaries. The techniques today are the ML equivalents: *synthetic checks* (overfit one batch), *golden values* (the untrained loss is `log 2`), *invariants* (gradients match finite differences), and *dashboards* (loss curves and gradient norms).

### 2. The debugging ladder

Work from the cheapest, most decisive check to the most expensive:

1. **Check the data first.** Print shapes, dtypes, a few rows, class balance, value ranges. Check that labels align with features *after* every join, sort and split. Most training bugs are data bugs. Plot or print one decoded example.
2. **Check the initial loss.** For a balanced binary problem it should be about `log 2 = 0.693`; for `K` classes, `log K`. A much higher value means the output layer is badly scaled or the loss is wrong.
3. **Overfit one batch.** Take 16 to 64 examples and train on just those for a few hundred steps. A correct model, loop and loss will drive the loss to nearly zero: the model has more than enough capacity to memorise 64 examples. If it cannot, *the problem is not the data distribution or the hyperparameters; it's a bug in the model, the loss, the optimizer wiring or the gradients.* It's the single most useful smoke test in deep learning, and it takes seconds.
4. **Train on everything and read the curves** (below).
5. **Inspect internals**: gradient norms, activation statistics, parameter updates.
6. **Check gradients numerically** if you wrote any custom backward code.

Only after these do hyperparameter tuning and architecture changes make sense.

### 3. Reading loss curves

Always plot training loss *and* validation loss against epochs (or steps). Some patterns:

| Pattern | Likely cause | What to try |
| --- | --- | --- |
| Loss flat near `log 2` from step 0 | Learning rate far too low; no gradient reaching the weights; loss/model mismatch (double sigmoid); dead network | Overfit-one-batch; check `requires_grad`, `detach()`, gradient norms; check the loss input is a logit |
| Loss explodes, then NaN | Learning rate too high; bad inputs (inf/NaN in data); missing normalisation; `log(0)` | Lower the LR by 10×; check data for NaN; gradient clipping |
| Loss goes *up* steadily on a tiny batch | Gradients accumulating because of a missing `zero_grad()`, or a wrong sign (maximising the loss) | Check the training-loop order |
| Training loss falls, validation loss rises | Overfitting | Early stopping, regularisation, more data, a smaller model (Day 27) |
| Both fall but stay high | Underfitting; model too small; LR too low; features uninformative | A bigger model; train longer; check the baseline (are the features useful at all?) |
| Very noisy, jagged | Batch too small or LR too high | Larger batch; lower LR; smooth the plot to read the trend |
| Training looks fine, validation AUC ≈ 0.5 | A data pipeline bug (misaligned labels, leakage in reverse, train/serve skew) | Check alignment *after* joins; compare with the base rate; test with a trivially predictive feature |
| Training loss lower than validation from epoch 1 | Dropout/augmentation active only in training (often benign); or a distribution shift between splits | Evaluate training data in `eval()` mode to compare fairly |

Two warnings. First, **a falling loss is not proof the model works**: a model can fit shuffled labels given enough capacity and epochs. Second, **a flat loss is not always a bug**: 0.693 is what an untrained model scores, but the *base-rate* score (0.528 here) is the threshold you must beat to have learned anything.

### 4. Gradient norms and activation statistics

If the curve says "not learning", look inside:

- **Per-layer gradient norms** after a backward pass. Healthy networks have gradients of broadly similar magnitude across layers (within about 10–100×). A layer whose gradient is exactly **zero** (or `None`) is disconnected from the loss: a `detach()`, a `no_grad()` block, an operation like `argmax` or integer casting that kills the graph, or a parameter that isn't registered. Gradients that shrink a thousandfold from the last layer to the first are **vanishing gradients** (Day 21; fixes on Day 26). Gradients that grow are **exploding**.
- **Activation statistics**: the mean, standard deviation and fraction of zeros at each layer. For ReLU networks a healthy fraction of zeros is somewhere around 30–60%. Near 100% zeros means "dead ReLUs" (the units never fire and never receive gradient). Standard deviations collapsing towards zero or growing layer on layer mean the initial scale is wrong (Day 26).
- **Update-to-weight ratio**: the size of one update relative to the weight. A rule of thumb from Karpathy's course: about `1e-3`. Much smaller, and the layer isn't learning; much larger, and it's unstable.

### 5. Gradient checking

Day 8 defined the derivative as a limit. We can turn that definition into a test. The **finite-difference** (numerical) gradient of `f` at `x` is `(f(x + ε) − f(x − ε)) / 2ε` for a small `ε`. It's slow (two forward passes per parameter) but it needs no calculus, so it's an *independent* check of the analytic gradient from backward code.

`torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-5)` automates it: it computes the Jacobian both ways and compares. Important details:

- Use **float64** inputs. In float32, finite differences are swamped by rounding error and `gradcheck` reports false failures.
- It only returns `True` or raises (with the mismatching entries printed), so wrap it if you want a boolean.
- Use it on **small** inputs and small networks. It's a unit test, not a training tool.
- You need it when you write a custom `torch.autograd.Function` (with your own `backward`), a custom layer using unusual operations, or when you port code from NumPy. For standard `nn` layers, PyTorch's own test suite already did it.
- Dropout, random augmentations and anything non-deterministic will fail the check; put the module in `eval()` mode and fix the seed.

### 6. Silent shape bugs

Broadcasting (Day 23) is a gift and a trap. `nn.MSELoss()(pred, target)` with `pred` of shape `(8, 1)` and `target` of shape `(8,)` *broadcasts* both into an `(8, 8)` matrix and computes the mean over 64 pairs. No exception, a plausible number, and a model that learns to predict the *average* target. (Recent PyTorch versions emit a `UserWarning`. In a log full of other warnings, it is easy to miss.) Habits that prevent this: assert shapes at module boundaries, test with batch sizes that differ from every other dimension, and treat warnings as errors in tests (`-W error`). `BCEWithLogitsLoss` is stricter and raises on a size mismatch, which is one more reason to prefer it.

> **In production.** Put the smoke tests in CI. A GitHub Actions job that overfits one batch in 10 seconds on a CPU runner, asserts the initial loss is close to `log K`, asserts every parameter receives a non-zero gradient, and runs `gradcheck` on any custom op, catches most of the bugs on this page before any expensive GPU job starts. That's Day 19's workflow applied to the training code.

## Build (30 min)

Reference: [day_025_debugging_training.py](../../../labs/week_05/day_025_debugging_training.py) and [debug_tools.py](../../../labs/week_05/debug_tools.py).

```bash
uv run python labs/week_05/day_025_debugging_training.py
```

### Step 1 — Overfit one batch (5 min)

```text
loss: step 0 = 0.695, step 100 = 0.0001, step 299 = 0.000017
healthy model + loop overfits one batch: True
```

**What just happened?** A 64-example batch, a two-hidden-layer network with about 4,500 parameters, and 300 Adam steps. The loss starts at `log 2` and reaches 1e-5. The network has *memorised* the 64 rows (including the label noise), which tells you nothing about generalisation, and everything about whether the machinery is wired correctly. Keep this check: you'll use it on every new model in the course.

### Step 2 — Seven bugs, seven loss curves (10 min)

The lab injects each bug into the same overfit-one-batch loop (SGD with momentum 0.9) and prints the result:

```text
bug                first loss  last loss  overfits? reading    val AUC
none                    0.695   0.001421  True      learning   
no_zero_grad            0.695      9.443  False     diverging  
lr_too_high             0.695      14.18  False     diverging  
lr_too_low              0.695     0.6954  False     flat       
detached_hidden         0.649     0.1808  False     learning   
double_sigmoid          0.897     0.6934  False     flat       
misaligned_labels       0.459     0.5356  False     flat       0.493
```

**What just happened?** Look at the table as a diagnostician.

- **`none`** is the control: it overfits (0.0014).
- **`no_zero_grad`** (the `zero_grad()` call is missing): gradients accumulate, so each step is the sum of all previous gradients, and with momentum the effective step explodes. The loss ends at 9.4 and rising: *diverging* on a task the control solves.
- **`lr_too_high`** (learning rate 50): diverging, as expected. The loss reaches 14.
- **`lr_too_low`** (1e-7): flat at 0.6954, still about `log 2`. Indistinguishable, from the curve alone, from several other bugs in this list: that's why you inspect gradients next.
- **`detached_hidden`** (a stray `.detach()` after the hidden layer): the one to study. The loss *does* fall (0.649 → 0.18) because the output layer can still train, on random fixed features of the input. So a naive reading says "learning". But it fails the overfit-one-batch test (it doesn't get near zero): the first layer received no gradient, so the model has a fraction of its intended capacity. The gradient report shows it: `hidden.weight` has no gradient at all (`.grad` is `None`, which the lab's `gradient_report` shows as `nan`).
- **`double_sigmoid`** (the model returns probabilities and the loss applies a sigmoid again): flat at 0.6934. The loss sees values squeezed into (0.5, 0.73), so the gradient is tiny and the maximum achievable signal is tiny. Training "works" but never gets anywhere. The first loss (0.897) is another clue: it's not `log 2`.
- **`misaligned_labels`** (labels shuffled relative to features, a classic join or sort bug): this is a full training run, not a one-batch test. Training loss looks fine (0.5356, around the base-rate level), but **validation AUC is 0.493**, i.e. chance. The loss alone can't tell you; the *validation metric* and the comparison against a baseline do.

Open `output/day_025_bug_curves.png` for the eight curves. Notice how several of them look alike. A curve narrows the possibilities; it rarely identifies the culprit alone.

### Step 3 — Gradients and activations (5 min)

```text
gradient norms of a healthy network after one backward pass:
  net.0.weight  0.0564
  net.0.bias    0.0313
  net.2.weight  0.1639
  net.2.bias    0.1102
  net.4.weight  0.1719
  net.4.bias    0.3451

activation statistics per layer (PyTorch default init; Day 26 digs into this):
  0:Linear       mean +0.003  std 0.437  zeros 0%
  1:ReLU         mean +0.164  std 0.264  zeros 49%
  2:Linear       mean -0.023  std 0.197  zeros 0%
  3:ReLU         mean +0.062  std 0.107  zeros 54%
  4:Linear       mean +0.006  std 0.037  zeros 0%
```

**What just happened?** The gradients are of similar size across layers (0.03 to 0.35): healthy. About half the ReLU outputs are zero (49% and 54%), as you'd expect from roughly symmetric pre-activations. Look at the *standard deviation* column: 0.437, 0.197, then 0.037 at the output. The signal shrinks layer by layer with PyTorch's default initialisation, which is mild here and is the thread Day 26 pulls on.

Exercise: add `print(gradient_report(model))` to the `detached_hidden` model and find the layers that have no gradient.

### Step 4 — `gradcheck` (5 min)

```text
gradcheck of a whole small network (float64): True
gradcheck of a correct hand-written backward: True
gradcheck of a buggy hand-written backward:   False
```

**What just happened?** The first check proves PyTorch's own gradients through a small tanh network match finite differences, which they should. The second and third are the point: `Cube` implements `x³` with the correct backward `3x²`, and `BuggyCube` uses `3x` (forgot to square: a plausible slip). Both run, but only `gradcheck` knows which is wrong. Without it, `BuggyCube` would produce a model that trains badly, with no error message.

### Step 5 — Silent broadcasting (5 min)

```text
MSELoss on (8,1) vs (8,) silently broadcasts to (8,8): 1.521
warning raised: True - Using a target size (torch
BCEWithLogitsLoss refuses instead: Target size (torch.Size([8])) must be the same as input size (torch.Si
```

**What just happened?** `MSELoss` returned a number (the exact value depends on the random draw) with only a warning; `BCEWithLogitsLoss` raised. Fix: `logits.squeeze(-1)`, or `logits.view(-1)`, at the model boundary, plus a shape assertion in the training loop.

## Week project (35 min): the bug-hunt

Reference: [day_025_week_project.py](../../../labs/week_05/day_025_week_project.py)

**Scenario.** You inherit seven training runs from a colleague. Each has the same architecture and data, but a bug (or, in one case, no bug). Using only today's tools, diagnose each run.

**Specification.** For each case, run:

```bash
uv run python labs/week_05/day_025_week_project.py --case 1      # ... through 7
```

This prints the loss at eight selected steps, the validation AUC if relevant, and an automatic reading. For each case write down in your journal: (1) your hypothesis, (2) the check you'd run to confirm it (gradient norms, a different learning rate, an overfit test), (3) your confidence. Only then run `--case N --reveal`.

**Acceptance criteria**

- All seven cases diagnosed *before* revealing.
- For at least three cases you wrote down a second check that would distinguish your hypothesis from a look-alike (for example, "flat curve: lr too low *or* double sigmoid; tell apart by printing the initial loss and the output range").
- You can state the order of the debugging ladder from memory.

**Rubric** (self-assessed, 1 point each, 7 total): correct diagnosis for each case. Scoring 5+ without hints is good. If you got fewer, the lesson is in the ones you missed: add each missed pattern to a personal "training bug checklist" in `ml-lab/notes/`.

**Stretch.** Add a new bug to `debug_tools.py` (for example, `model.eval()` left on during training, or unnormalised inputs), register it in `BUGS`, and check whether the automatic reading catches it. Then swap with a friend (or the next day's you) and diagnose each other's bugs.

## Reflect (10 min)

### Week 5 review

| Day | The one-line takeaway | Evidence you produced |
| --- | --- | --- |
| 21 | A neuron is logistic regression; layers with nonlinear activations compose to model non-linear functions | XOR by hand; moons accuracy 0.895 vs 0.975 |
| 22 | Backpropagation is the chain rule applied in reverse over a computation graph, accumulating gradients | A scalar autograd engine matching torch to ~1e-17 |
| 23 | PyTorch = tensors + autograd + `nn.Module` + optimizers; mind views, devices, accumulation, train/eval | Logistic regression as a module, AUC 0.678 equal to scikit-learn |
| 24 | The training loop is forward, zero_grad, backward, step; on this tabular data MLP ≈ logistic regression ≈ XGBoost | A three-seed comparison within about 0.015 AUC |
| 25 | Training bugs are silent; overfit one batch, read curves, inspect gradients, `gradcheck` | Seven bugs diagnosed |

### Check your understanding

1. You train a new model, the loss starts at 2.4 on a binary problem. List two things to check and the order you check them in.
2. A model passes the overfit-one-batch test, but validation AUC is 0.50. Which kinds of bug are still possible, and which are ruled out?
3. Why must `gradcheck` use float64?
4. `detached_hidden` shows a *falling* loss. Why is "the loss is falling" not enough to conclude the network is learning properly, and what check exposes it?
5. Why is `misaligned_labels` invisible in the training loss but obvious in the validation AUC?
6. Name three checks you could put in a CI job that cost seconds and catch most of today's bugs.

<details>
<summary>Answers</summary>

1. First the labels and loss (are the labels 0/1? is the model returning logits to a logit-expecting loss? is the output layer sized for the right number of classes?), then the input scale (unnormalised inputs inflate the logits). Binary classification should start near 0.69.
2. Ruled out: broken gradients, wiring, loss/optimizer mistakes (the machinery works). Still possible: data bugs (misaligned labels, leakage handled wrongly, train/validation distribution mismatch), a metric bug, or the evaluation code using train mode, plus the case that the features carry no signal.
3. Finite differences compute `f(x+ε) − f(x−ε)` for tiny ε. In float32 the rounding error (about 1e-7 relative) is comparable to the difference, so correct gradients get flagged as wrong. Float64 gives about 9 more digits.
4. The output layer can still learn using the random fixed features of the first layer, so the loss falls to a mediocre value. The overfit-one-batch test (it should reach about zero) and the per-layer gradient report (a layer with no gradient) expose it.
5. A network with enough capacity can memorise noise, so training loss decreases whether or not labels align with features. Only a held-out set, where memorised noise doesn't generalise, shows no real learning (AUC around 0.5).
6. Examples: initial loss close to `log K`; overfit one batch to near zero in N steps; every parameter has a non-zero, finite gradient after one backward; `gradcheck` on custom ops; shape assertions; output shape/dtype checks; training on a shuffled-label copy must *not* beat chance on validation.

</details>

### Journal prompt

In `ml-lab/journal/day-025.md`: *"Write your personal 'training bug checklist' (10 items max) in debugging-ladder order. Mark which items you'd automate in CI. Then write a 3-sentence retrospective on Week 5: what finally made backpropagation click, what's still fuzzy, and what you want to revisit on Day 26."*

### Study with NotebookLM

Add to your Week 5 notebook: this session file, the sessions for Days 21–24, Karpathy's "A Recipe for Training Neural Networks", and the PyTorch [`gradcheck` documentation](https://docs.pytorch.org/docs/stable/autograd.html#numerical-gradient-checking).

Prompts to run:

1. "Create a spaced-repetition deck of 20 question-answer cards covering Week 5, with a mix of conceptual and numeric questions."
2. "Give me five loss-curve descriptions in words (no pictures) and ask me to name the most likely bug and the first check for each."
3. "Explain, step by step, how finite differences verify a gradient and why the step size ε cannot be made arbitrarily small."

## Stretch goals (optional)

- Write a `pytest` file with the four CI smoke tests from the "In production" note for the Day 24 model. Run them against each bug in `BUGS` and confirm each failing bug trips at least one test.
- Implement the update-to-weight ratio monitor (`lr * grad.norm() / weight.norm()` per layer per step) and plot it for the healthy run and for `lr_too_high`.
- Read the **Karpathy recipe** in full and mark which of its recommendations Week 5 already covered.

## Further reading

- A. Karpathy, [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/): the best single page on the practice of debugging training.
- PyTorch docs, [`torch.autograd.gradcheck`](https://docs.pytorch.org/docs/stable/autograd.html#numerical-gradient-checking) and [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html).
- E. Breck et al., [The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) (Google, 2017): tests for ML systems, including training.
- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml): practical checklist of ML engineering pitfalls.

## New terms

silent failure, overfit one batch, smoke test, initial-loss check, loss curve, diverging / flat loss, NaN, gradient norm, dead ReLU, activation statistics, update-to-weight ratio, finite-difference gradient, `gradcheck`, `torch.autograd.Function`, silent broadcasting, misaligned labels, golden value
