# Day 24 — The training loop: `Dataset`/`DataLoader`, loss, optimizers (SGD, Adam); a multilayer perceptron (MLP) vs XGBoost on CI runs

> **Month 2 · Week 5 · Session 24 of 120** · ~2 hours
> **Prerequisites:** Day 23 (tensors, `nn.Module`, autograd), Day 14 (trees and ensembles, XGBoost), Day 11 (time-based splits), Day 21 (MLP anatomy)
> **You will leave with:** a complete mini-batch training loop you wrote yourself, a feel for SGD vs momentum vs Adam, and an honest, multi-seed comparison showing that on this tabular problem a neural network *ties* simpler models, and why that's the expected result

## Learning objectives

- **Write** a PyTorch `Dataset` and `DataLoader` pipeline and explain what a mini-batch, an epoch and a step are.
- **Explain** the loss function for binary classification (`BCEWithLogitsLoss`) and why it takes logits, not probabilities.
- **Compare** SGD, SGD with momentum and Adam, and say what each changes in the update rule.
- **Train** an MLP on the CI-runs data with early stopping, and evaluate it with the same time split and metric as Month 1.
- **Judge honestly** when a deep network is the wrong tool for tabular data, using multiple seeds and a fair baseline.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 23 |
| 0:10–0:50 | Learn | Mini-batches; the loss; optimizers; early stopping; fair comparisons |
| 0:50–1:45 | Build | Step through one training step; compare optimizers; run the MLP vs XGBoost bake-off |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. What are the four lines of the PyTorch training idiom, in order?
2. A model in `train()` mode contains dropout. What's the symptom if you forget `model.eval()` at inference?
3. Why does the Day 23 L-BFGS logistic regression match scikit-learn but have different one-hot coefficients?
4. In Month 1, why did we split the CI-runs data by *time* rather than randomly?

<details>
<summary>Answers</summary>

1. Forward pass and loss, `zero_grad()`, `backward()`, `optimizer.step()`.
2. Predictions are noisy and slightly wrong: the same input yields different outputs on repeated calls.
3. The predictions depend only on combinations of weights that are identifiable. One-hot columns are collinear with the bias, so many weight vectors are equally good.
4. Because production predicts the future from the past. A random split leaks future information (and the same flaky patterns) into training, and overstates the score.

</details>

## Learn (40 min)

### 1. From "fit on everything" to mini-batches

Day 10's logistic regression used all the data to compute each gradient (full-batch). That's fine for 13,000 rows and impossible for 13 billion. Neural network training instead repeats a cheap, noisy step:

1. Take a small random subset of the training data: a **mini-batch** (commonly 32 to 512 examples).
2. Compute the loss and gradient on just that batch.
3. Nudge the parameters.

One pass through the whole training set is an **epoch**; each batch update is a **step** (or iteration). With 13,443 training rows and a batch size of 256, an epoch is 53 steps (the last batch is smaller). This is **stochastic gradient descent** (SGD): "stochastic" because each gradient is estimated from a random sample. The estimate is noisy but unbiased, and that noise turns out to be *useful*: it helps escape poor spots and acts as a mild regulariser. Batch size is a real hyperparameter, covered on Day 26.

> **Infra analogy.** Mini-batch training is sampling-based telemetry. You estimate a fleet's error rate from a random sample of requests rather than scanning every log line. The estimate's variance shrinks with sample size (roughly with 1/√n), and so each extra doubling of the batch buys less accuracy per unit of compute.

### 2. `Dataset` and `DataLoader`

PyTorch separates *what one example is* from *how examples are batched*:

- A **`Dataset`** implements `__len__` and `__getitem__(i)`, returning one example. Ours wraps two pre-built tensors: `(x[i], y[i])`.
- A **`DataLoader`** wraps a dataset, shuffles each epoch, groups examples into batches (with `collate_fn`), and can prepare batches in worker processes (`num_workers`) so the model never waits for data.

For in-memory tabular data you don't strictly need a custom `Dataset`; `TensorDataset` or even manual slicing is simpler and faster. We write one anyway because *every* real pipeline (images, text, a Delta table on Day 37) has the same shape: an object that knows how to fetch example `i`, and a loader that parallelises and batches. Remember **shuffling** only the training loader. Validation order doesn't matter, and fixed order makes runs comparable. For reproducibility, give the loader a seeded `torch.Generator`. The lab's `make_loader` does that.

> **In production.** Data loading is the first bottleneck people hit once the model is on a GPU: the accelerator idles while Python decodes images. Symptoms: low GPU utilisation with high CPU use. Fixes: more `num_workers`, `pin_memory=True`, prefetching, and storing data in a format built for streaming. Day 28 returns to this.

### 3. The loss for binary classification

The network's last layer outputs one raw number per example, a **logit** (the log-odds from Day 10). We need a loss that is small when the predicted probability matches the label. That's **binary cross-entropy** (BCE), the same log loss you used in Month 1:

`loss = −[ y · log p + (1 − y) · log(1 − p) ]`, with `p = sigmoid(logit)`.

PyTorch offers `nn.BCELoss` (takes probabilities) and **`nn.BCEWithLogitsLoss`** (takes logits). Use the second, always. It computes the sigmoid and the log together using the log-sum-exp trick, which stays numerically stable when logits are large (`sigmoid(40)` rounds to exactly 1.0 in float32 and then `log(1 − p)` is `−inf`). It also means your model's `forward` should return logits, and you apply `sigmoid` only when you want a probability to report. (Day 25 shows what happens if you apply sigmoid twice: training silently stalls.)

Two sanity numbers to know before training a classifier:

- **An untrained network scores about `log 2 ≈ 0.693`**: it predicts about 0.5 for everything. If your first-step loss is wildly different, something is off.
- **The base-rate predictor** (always output the failure rate of 0.25, say) scores about 0.528 here. Any model worth keeping must beat *this*, not 0.693.

### 4. Optimizers: what `step()` does

The gradient says which direction reduces the loss. The optimizer decides how far and how to move.

- **SGD**: `w ← w − lr · g`. One hyperparameter, the **learning rate**. Simple, and with careful tuning excellent (many vision models are still trained with it).
- **SGD with momentum**: keep a running average of gradients, `v ← β v + g`, `w ← w − lr · v`, with β ≈ 0.9. Like a ball rolling downhill, it keeps going in consistent directions and damps zig-zag in narrow valleys. Roughly, it acts as if your learning rate were `lr / (1 − β)` along consistent gradients.
- **Adam** (adaptive moment estimation): keeps running averages of both the gradient (first moment) and the squared gradient (second moment), and divides one by the root of the other. Each parameter gets its own effective step size: rarely-updated parameters take bigger steps, noisy ones smaller. It's far less sensitive to the learning rate. The defaults (`lr=1e-3`, `betas=(0.9, 0.999)`) work remarkably often, so Adam is the sensible first choice. Day 26 adds **AdamW**, the version with correct weight decay.

The cost: Adam stores two extra tensors per parameter. That's optimizer state, and Day 28's memory math depends on it. For our 1,217-parameter model, who cares. For a 7-billion-parameter model it is 56 GB.

### 5. The training and evaluation loops, and early stopping

A well-formed loop does these every epoch: train on batches (`model.train()`, gradients on), then evaluate on the validation set (`model.eval()`, `torch.no_grad()`), record both losses, and decide whether to stop.

Why validate each epoch? A network with enough capacity will eventually *memorise* the training set. The training loss keeps falling while the validation loss turns around and rises. **Early stopping** exploits this: stop when the validation loss hasn't improved for `patience` epochs, and **restore the weights from the best epoch**. Easy to forget the restoring step, and without it you keep the over-trained final weights. Our `fit` function does both. Early stopping also means the number of epochs is chosen *from the validation set*, so the validation score is mildly optimistic. That's why the final number comes from the untouched test period.

### 6. Fair comparisons: the part people skip

Comparing a neural network with a gradient-boosted tree sounds simple, and is routinely done badly. The things that make it fair:

- **Same split, same metric.** Both models see the identical time-based train, validation and test rows, and are scored by ROC-AUC.
- **Same features.** Give the MLP the preprocessing from Month 1 (one-hot categories and scaled numerics). Neural networks need scaled inputs; trees don't care.
- **A strong simple baseline.** Logistic regression is the control. If a 75,000-parameter network can't beat a 37-parameter one, it hasn't earned its keep.
- **Multiple seeds.** A network's result depends on the random initialisation and batch order. One seed can differ from another by more than the effect you're measuring. We run three seeds per MLP and report the mean and spread.
- **Equal tuning effort.** We're deliberately *not* heavily tuning anything today. Day 29 adds proper search.

### 7. What to expect, and why

The CI-runs data was generated in Month 1 so that failure probability depends on the features **additively in log-odds space**: each feature shifts the logit by a fixed amount, plus noise. That's *exactly* the function class that logistic regression represents. The one exception is the interaction you found on Day 15 (big changes that touch no tests), and the engineered feature `big_change_no_tests` already hands that to the linear model. A network can represent all of this too, but once the interaction is engineered there's little left for it to find. So the honest prediction is **all the models land within a hair of each other**, with the extra capacity of the larger networks buying nothing and possibly costing a little through overfitting.

This is a general lesson. Gradient-boosted trees and linear models remain the strongest default on **tabular data** (rows and columns of mixed types), and for good reasons: trees handle mixed scales, thresholds, interactions and missing values natively, and tabular signal is rarely smooth. Deep learning shines when there's structure a network can *exploit by design*: pixels (CNNs, Day 31), sequences (Day 32), text (Month 4), or very large datasets. If someone proposes a deep network for a table of 13,000 rows, the senior-engineer response is "show me the baseline first".

## Build (55 min)

Reference: [day_024_training_loop.py](../../../labs/week_05/day_024_training_loop.py), [train.py](../../../labs/week_05/train.py), [compare.py](../../../labs/week_05/compare.py). The full run takes about 70 seconds on a 16-core CPU (the script limits PyTorch to 4 threads).

```bash
uv run python labs/week_05/day_024_training_loop.py
```

### Step 1 — Dataset and DataLoader (10 min)

Read `TabularDataset` and `make_loader` in `train.py`. Expected:

```text
train rows: 13,443  batches per epoch: 53
one batch: (256, 36) torch.float32 labels (256,) failure rate 0.25
```

**What just happened?** One batch is a `(256, 36)` float32 matrix and 256 labels. 13,443 ÷ 256 rounds up to 53 steps per epoch. The 0.25 is the failure rate of this particular batch. Try `shuffle=False` and notice that the first batches come in the data's stored order (oldest runs first if the file is time-sorted), so each batch is no longer a random sample.

### Step 2 — One training step, written out (10 min)

```text
step 0: loss 0.6909
step 1: loss 0.6862
step 2: loss 0.6817
an untrained net starts near log(2) = 0.693; always predicting the base rate scores 0.528
```

**What just happened?** The same batch is used three times, so the loss falls a little every step: that's gradient descent working. The starting loss is close to `log 2 = 0.693`, as predicted for an untrained classifier. Then compare the 0.528 base-rate score: a model has to get *below* that on validation to have learned anything about the features. Change the order of `zero_grad()` and `backward()` and predict what happens before you try it (Day 25 does this properly).

### Step 3 — SGD vs momentum vs Adam (10 min)

```text
SGD lr=0.05            val loss after 12 epochs 0.4976  (best epoch 12)
SGD+momentum lr=0.05   val loss after 12 epochs 0.4929  (best epoch 9)
Adam lr=1e-3           val loss after 12 epochs 0.4924  (best epoch 12)
```

**What just happened?** All three get below the 0.528 base-rate score, and the differences between them are small: 0.4976 versus 0.4924. Plain SGD is still improving at epoch 12; momentum and Adam got there faster, and momentum's best epoch was 9 (it had started to creep up). Don't read too much into a 0.005 difference from one seed. The lesson is about *speed to converge* and *sensitivity to the learning rate*: re-run Adam with `lr=1e-1` and SGD with `lr=1.0` and see which one survives. Look at `output/day_024_optimizers.png` for the curves.

### Step 4 — The bake-off: MLP vs logistic regression vs XGBoost (20 min)

The script runs the three MLP sizes with three seeds each, early stopping with patience 3, batch 256, and Adam. Expected (test-period ROC-AUC; `MLP` rows are means over three seeds):

```text
=== raw features (36 input columns) ===
              model  params  val_auc  test_auc  test_auc_std
logistic regression    37.0   0.6779    0.7109           NaN
            XGBoost     NaN   0.6937    0.7222           NaN
             MLP 32  1217.0   0.6866    0.7135        0.0018
          MLP 64-32  4481.0   0.6890    0.7110        0.0015
        MLP 256-256 75521.0   0.6863    0.7078        0.0021

=== engineered features (43 input columns) ===
              model  params  val_auc  test_auc  test_auc_std
logistic regression    44.0   0.6994    0.7241           NaN
            XGBoost     NaN   0.6959    0.7225           NaN
             MLP 32  1441.0   0.6965    0.7214        0.0007
          MLP 64-32  4929.0   0.6958    0.7205        0.0004
        MLP 256-256 77313.0   0.6968    0.7196        0.0017
```

**What just happened?** Read this table slowly, because it's the point of the day.

- **Everything is within about 0.015 AUC.** Across 10 rows and two feature sets, the best result is 0.7241 and the worst is 0.7078. In practical terms: these are the same model.
- **On the engineered features the logistic regression (just 44 parameters) is the best, slightly ahead of XGBoost and every MLP.** The Month 1 feature engineering already put the signal where a linear model can use it, and the networks can't improve on that.
- **On raw features, XGBoost leads** (0.7222 versus 0.7109 for logistic regression): it can carve out some of the structure that the engineered features provide explicitly (thresholds and interactions) by itself. The best MLP (0.7135) recovers only a fraction of that gap: the interaction is hard for a small network to find from 13,000 noisy rows, which is exactly why the hand-engineered feature helped so much.
- **Bigger is slightly worse.** MLP 32 → 64-32 → 256-256 goes 0.7135 → 0.7110 → 0.7078 (raw). Seventy-five thousand parameters on 13,000 rows is a lot of capacity to memorise noise with, and early stopping only partly compensates.
- **The seed-to-seed spread** (0.0004–0.0021) is much smaller than the gaps between models of different *type*, so the ordering is real. But the gaps between, say, MLP 32 and MLP 64-32 on engineered features (0.0009) are the same size as the spread. Treat those as ties.
- **Validation AUC (about 0.69) is lower than test AUC (about 0.72)** for every model. That's not a bug: the periods differ, and some periods are inherently harder to predict. A reminder that single numbers from one split are only comparable *within* the same split.

The plot is in `output/day_024_comparison.png`. For the full picture, the cost: the MLPs take seconds to tens of seconds to train; logistic regression takes milliseconds. Same quality, orders of magnitude more compute and many more things to get wrong. That's the trade you're making.

> **Not an argument against deep learning.** It's an argument for matching the tool to the data. On Days 31–34 the same training loop will do things no tree model can do: recognise images, model sequences, and reuse pretrained knowledge. The loop you wrote today is the same.

### Step 5 — Extend (5 min, then continue as homework)

Pick one and write down your prediction first: (a) raise `patience` to 10 and see whether the big network gets better or worse; (b) train the MLP with `batch_size=32` and with `batch_size=2048`, and compare wall-clock time and validation loss; (c) add `weight_decay=1e-2` to Adam. Don't tune further than that today; Day 29 does it properly.

## Reflect (15 min)

### Check your understanding

1. Why does `BCEWithLogitsLoss` take logits rather than probabilities?
2. What does a first-step loss of 2.3 on a binary classifier tell you? What about a final training loss of 0.528?
3. A teammate reports "the MLP scored 0.7215 and XGBoost 0.7225, so XGBoost wins". Give two reasons that conclusion is not supported.
4. Why would we expect the MLP to roughly tie logistic regression on this data, and what kind of data would you expect to change that?
5. What does early stopping do *and* what must you do after training stops?
6. Adam stores two extra values per parameter. For a 1-billion-parameter model in float32, how many bytes is that, and where is it counted?

<details>
<summary>Answers</summary>

1. Combining sigmoid and log in one numerically stable operation avoids overflow and `log(0)`. Logits can be large in magnitude, and the probabilities round to exactly 0 or 1.
2. 2.3 is far from `log 2 ≈ 0.69`, which suggests a bug: wrong loss (perhaps a 10-class loss), unscaled inputs, bad initialisation, or labels that aren't 0/1. A final training loss of 0.528 equals the base-rate predictor, i.e. the model has learned nothing beyond the class balance.
3. (a) One seed, and the 0.001 difference is within seed-to-seed spread (about 0.001–0.002). (b) One split, so the difference can't be separated from sampling noise. A bootstrap confidence interval on the test set (Day 12) would quantify it. Also the logistic regression baseline beats both.
4. The data's log-odds are (almost entirely) additive in the features, which is exactly what logistic regression models, and the one interaction is handed over by the engineered feature, so there's little extra structure for the network to find. Data with strong interactions, sharp thresholds, very large volume, or raw perceptual inputs (images, audio, text) would change that.
5. It stops training when validation loss hasn't improved for `patience` epochs. You must then restore the best-epoch weights; the weights at the moment of stopping are already worse. (And report the final score on a held-out test set, since early stopping used the validation set.)
6. Two extra float32 values per parameter is 8 bytes each, so 8 GB for 1 billion parameters. It's optimizer state, counted in Day 28's VRAM (video memory) budget alongside the weights and gradients.

</details>

### Journal prompt

In `ml-lab/journal/day-024.md`: *"Write the paragraph you would send to a manager who asks, 'why aren't we using a neural network for our CI failure predictor?' Use the numbers from today's table. Then write one sentence on what would make you change your mind."*

### Study with NotebookLM

Add to your Week 5 notebook:

- this session file,
- [Dive into Deep Learning: Linear neural networks and Optimization chapters](https://d2l.ai/chapter_optimization/index.html),
- the Grinsztajn et al. paper below.

Prompts to run:

1. "Explain SGD, momentum and Adam with one worked numeric example of each step on a 1-D quadratic, then summarise when each is the right choice."
2. "Summarise Grinsztajn et al. 2022: what are the three reasons they give that tree-based models beat deep learning on tabular data?"
3. "Quiz me on `Dataset`, `DataLoader`, epoch, step and mini-batch with ten questions that require computing numbers."

## Stretch goals (optional)

- Implement SGD with momentum and Adam by hand in NumPy for a 1-D quadratic, and plot the trajectories.
- Add a small bootstrap to the comparison: resample the test set 1,000 times and report a 95% interval for each model's AUC. Which differences survive?
- Check the data-generating process yourself: look at the generator in Month 1's `labs/common/data.py` and list which terms are additive in the logit and which are not.

## Further reading

- L. Grinsztajn, E. Oyallon, G. Varoquaux, [Why do tree-based models still outperform deep learning on typical tabular data?](https://arxiv.org/abs/2207.08815) (NeurIPS 2022).
- D. Kingma and J. Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).
- S. Ruder, [An overview of gradient descent optimization algorithms](https://arxiv.org/abs/1609.04747).
- PyTorch tutorials, [Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) and [Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html).
- R. Shwartz-Ziv and A. Armon, [Tabular Data: Deep Learning is Not All You Need](https://arxiv.org/abs/2106.03253).

## New terms

mini-batch, epoch, step (iteration), stochastic gradient descent (SGD), `Dataset`, `DataLoader`, shuffling, binary cross-entropy (BCE), logit, `BCEWithLogitsLoss`, base-rate predictor, learning rate, momentum, Adam, first and second moment, optimizer state, early stopping, patience, tabular data
