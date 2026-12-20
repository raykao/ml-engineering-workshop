# Day 26 — Optimization deep dive: learning-rate schedules, weight decay, batch size, initialization, normalization

> **Month 2 · Week 6 · Session 26 of 120** · ~2 hours
> **Prerequisites:** Day 24 (the training loop, Adam), Day 25 (reading loss curves and gradient norms), Day 8 (gradient descent)
> **You will leave with:** a mental model for the five knobs that decide whether a network trains at all (initialization, learning rate, schedule, batch size, normalization), a learning-rate range test you can run on any model, and the one-line difference between Adam's weight decay and AdamW's that most tutorials get wrong

## Learning objectives

- **Explain** why initialization scale decides whether signals and gradients vanish or explode in a deep network, and choose Xavier or He initialization correctly.
- **Run** a learning-rate range test and pick a starting learning rate from it.
- **Compare** constant, step, cosine, warmup-plus-cosine and one-cycle schedules, and state honestly how much they matter on a small problem.
- **Describe** the batch-size trade-off (gradient noise vs hardware efficiency) and the linear scaling rule.
- **Distinguish** L2 regularization from decoupled weight decay (Adam vs AdamW) with a measurement.
- **Decide** when BatchNorm or LayerNorm helps, using depth as the test.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 25 |
| 0:10–0:50 | Learn | Initialization; the learning rate and its range test; schedules; batch size; weight decay; normalization |
| 0:50–1:45 | Build | Run the experiments on a 30-layer stack and on the CI-runs data; read each result |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. A new binary classifier's loss starts at 2.4 instead of about 0.69. Name the first two checks.
2. What does `gradcheck` compare, and why does it need float64?
3. Your training loss is flat from step 1. List two causes that are visible in per-layer gradient norms.
4. In your own words: what does Adam do that SGD with momentum does not?

<details>
<summary>Answers</summary>

1. Check the labels and the loss/output wiring first (0/1 labels, logits into `BCEWithLogitsLoss`), then the input scale.
2. The analytic gradient from backprop against a finite-difference estimate. Float32 rounding (about 1e-7) is comparable to the tiny differences being measured; float64 gives about nine more digits.
3. Vanishing gradients (norms near zero in early layers, for example from a tiny initialization or saturated activations) or a layer that receives no gradient at all (a detached tensor or dead ReLUs).
4. It keeps a running estimate of each parameter's gradient *scale* (the second moment) and divides the step by it, so every parameter moves at a similar rate regardless of its raw gradient magnitude.

</details>

## Learn (40 min)

### 1. The shape of the problem

Training a network is minimising a loss surface with millions of dimensions using noisy gradient estimates. Five engineering decisions determine whether this works, and they interact:

| Knob | Decides | Typical failure |
| --- | --- | --- |
| **Initialization** | The scale of signals and gradients at step 0 | Nothing learns (vanishing) or loss is `inf` (exploding) |
| **Learning rate** | The step size | Diverges (too high) or crawls (too low) |
| **Schedule** | How the learning rate changes over training | Noisy final model, or stalled early training |
| **Batch size** | Gradient noise and hardware efficiency | Poor generalization (very large) or slow wall-clock (very small) |
| **Normalization** | The conditioning of each layer's inputs | Deep stacks that won't train at a sane learning rate |

> **Infra analogy.** Think of capacity planning with feedback control. Initialization is the initial state of the controller, the learning rate is the loop gain, the schedule is gain scheduling, and batch size is the sampling window of your metrics. Too much gain oscillates, too little never converges. The analogy breaks in one place: nobody gives you a transfer function. You find the stable region empirically, which is why the *range test* below exists.

### 2. Initialization: keep the signal alive

Each layer multiplies its input by a weight matrix. If each weight has variance `σ²` and a layer has `n` inputs, the output variance is roughly `n · σ² ·` (input variance). Repeat this 30 times:

- If `n · σ² < 1`, the signal shrinks geometrically: **vanishing** activations, and so vanishing gradients.
- If `n · σ² > 1`, the signal grows geometrically: **exploding** activations.

The fix is to pick `σ²` so that `n · σ²` is about 1 for the activation you use:

- **Xavier / Glorot** initialization (Glorot and Bengio, 2010): `σ² = 2 / (n_in + n_out)`. Designed for symmetric activations such as `tanh`.
- **He / Kaiming** initialization (He et al., 2015): `σ² = 2 / n_in`. The factor of 2 compensates for ReLU zeroing half of its inputs. PyTorch's `nn.Linear` default is a variant of the uniform Kaiming scheme (with a gain that makes it mild), so for very deep networks it is worth setting explicitly.

Biases start at zero. Never initialise all weights to the same value, or every neuron in a layer computes the same thing and receives the same gradient (they never differentiate: the *symmetry breaking* problem).

### 3. The learning rate and the range test

The learning rate is the single most important hyperparameter. Too high and the loss oscillates or explodes; too low and training takes forever and can stall in poor regions.

The **learning-rate range test** (Smith, 2015, popularised by fast.ai) finds the stable range cheaply. Start at a tiny learning rate (1e-6), increase it exponentially every step to a large value (10), and record the loss. Plot loss against learning rate on a log axis:

1. At small rates the loss barely moves.
2. Then it falls. The region where it falls *fastest* is a good learning rate.
3. Past some point it flattens, then shoots up. That is the divergence edge.

The rule of thumb: pick a value about an order of magnitude *below* the divergence edge, or the steepest-descent point. It's a 200-step experiment instead of a 20-run sweep.

### 4. Schedules

A constant learning rate is a compromise: big steps early are useful, but big steps late make the weights jitter around the minimum. A **schedule** changes the rate over time:

- **Step decay.** Multiply by 0.1 at fixed epochs. Classic, fiddly.
- **Cosine annealing.** Decay smoothly from the peak to near zero along a cosine curve. A strong, simple default and the one we use for the rest of the month.
- **Warmup.** Start at about 1% of the peak and ramp linearly over the first few percent of steps, *then* decay. Adaptive optimizers have poor second-moment estimates in the first steps, and a deep network can be unstable at step 0. Warmup is essentially mandatory for transformers (Month 4).
- **One-cycle** (Smith and Topin, 2018): warm up to a high peak, then anneal to far below the start. Often reaches good accuracy in fewer epochs.

### 5. Batch size

The gradient on a mini-batch is an unbiased but noisy estimate of the full gradient; the noise shrinks like `1/√B`.

- **Small batches** give noisy updates (sometimes helpful as implicit regularization), many steps per epoch, and poor hardware utilisation.
- **Large batches** give precise gradients, few steps per epoch, and excellent GPU utilisation, but each step costs more and (without adjustment) generalization can degrade.

The **linear scaling rule** (Goyal et al., 2017): when you multiply the batch size by `k`, multiply the learning rate by `k` (with warmup). It works up to a point (the critical batch size) and then breaks. In practice: *pick the largest batch that fits in memory and keeps the GPU busy, scale the learning rate, add warmup, and verify with a run*.

### 6. Weight decay: Adam vs AdamW

**Weight decay** shrinks the weights toward zero each step, penalising large weights.

- **L2 regularization** adds `λ · w` to the *gradient*. With plain SGD that equals weight decay.
- With **Adam**, that extra term flows through the adaptive scaling: the optimizer divides the step by the running RMS of the gradient, which now contains the `λ · w` term. For a weight whose loss gradient is small, the decay term dominates the gradient and gets normalised away, so the actual shrink rate hardly depends on `λ`.
- **AdamW** (Loshchilov and Hutter, 2017) *decouples* the decay: the weight is multiplied by `(1 − lr · λ)` directly, outside the adaptive step. Now `λ` means what you think it means.

This is the reason AdamW is the default for transformers and why `torch.optim.Adam(weight_decay=...)` is a trap.

### 7. Normalization

**Batch normalization** (Ioffe and Szegedy, 2015) normalises each feature to zero mean and unit variance *across the batch*, then applies a learned scale and shift. **Layer normalization** (Ba et al., 2016) normalises across the *features* of each example, independent of the batch, which is why transformers use it (batch statistics are awkward for variable-length sequences and tiny batches).

Both make deep stacks far more tolerant of the learning rate. BatchNorm behaves differently in train and eval mode (batch statistics vs running averages, Day 23's `model.eval()` lesson), and at inference with batch size 1 the running statistics are used.

> **In production.** BatchNorm's running statistics are *state that ships with the model*. A model trained with BatchNorm and evaluated in train mode, or exported without its buffers, silently gives different predictions. When you log a model to MLflow, you log `state_dict()` including the buffers, and your serving smoke test must run in `eval()`.

## Build (55 min)

Reference: [day_026_optimization.py](../../../labs/week_06/day_026_optimization.py) and [optim_tools.py](../../../labs/week_06/optim_tools.py).

```bash
uv run python labs/week_06/day_026_optimization.py
```

The script takes about 2.5 minutes on a laptop CPU, and writes plots to `labs/week_06/output/`. All numbers below are from the reference run; exact times will vary.

### Step 1 — Signals through 30 layers (10 min)

A 30-layer stack with width 256 and unit-variance input. The table shows the standard deviation of the activations after layers 1, 10 and 30.

| Init | Activation | Layer 1 | Layer 10 | Layer 30 | Verdict |
| --- | --- | --- | --- | --- | --- |
| tiny (σ = 0.01) | tanh | 0.157 | 1.05e-8 | 1.25e-24 | vanishes |
| large (σ = 1) | tanh | 0.975 | 0.974 | 0.974 | saturated at ±1 |
| Xavier | tanh | 0.628 | 0.227 | 0.126 | slow decay |
| He | tanh | 0.721 | 0.557 | 0.555 | stable |
| tiny | ReLU | 0.094 | 3.2e-10 | 2.8e-29 | vanishes |
| large | ReLU | 9.39 | 3.2e10 | 2.8e31 | explodes |
| Xavier | ReLU | 0.587 | 0.029 | 2.1e-5 | vanishes (slowly) |
| He | ReLU | 0.83 | 0.926 | 0.678 | stable |

**What just happened?** Only the combination of He initialization with ReLU (and, as it happens, He with tanh) keeps the signal at a usable scale. Xavier is *derived* for symmetric activations, so with ReLU it loses about half the variance per layer and the signal dies by depth 30. Large-σ tanh doesn't vanish or explode (tanh clamps to ±1) but every unit is saturated, where the derivative is about zero: the signal survives but the gradient does not.

Now the gradients. The script back-propagates from the last layer and prints the gradient norm of the weights at layer 1 and layer 30:

- Tiny init with tanh: **0.0** at both layers. The gradient underflowed past float32's smallest value. Nothing in a loss curve would tell you this beyond "it's flat".
- He init with ReLU: **0.784** at layer 1 and **2.63** at layer 30: healthy and the same order of magnitude across the stack.

> **Checkpoint.** If you see a gradient exactly `0.0` rather than merely small, suspect underflow or a dead path, and check with Day 25's `gradient_report`.

### Step 2 — The learning-rate range test (10 min)

On the CI-runs MLP (engineered features), SGD with momentum 0.9, 200 steps from 1e-6 to 10:

- The loss is *lowest* at lr ≈ 0.392, which is already at the edge of instability.
- The loss *falls fastest* at lr ≈ 0.0841, which `suggest_lr` returns as the steepest-descent point.

The recipe is to take the steepest-descent value (or a bit below) as the peak learning rate for SGD. For Adam the equivalent range is about 1e-4 to 1e-2 (Adam's per-parameter scaling makes the useful range smaller and flatter), which is why Day 24's `1e-3` default works.

### Step 3 — Schedules, honestly (10 min)

A six-layer, 64-wide MLP, Adam, 15 epochs, mean over three seeds:

| Schedule | Final val loss | Final val AUC |
| --- | --- | --- |
| constant | 0.5167 | 0.657 |
| cosine | 0.5116 | 0.6719 |
| one-cycle | 0.5136 | 0.6731 |

The **best** validation loss over the run is about 0.486–0.487 for all three. Two things are going on, and both are worth internalising:

1. The schedules differ mostly in the *final* number: a constant rate jitters at the end, whereas cosine and one-cycle settle (the final validation loss is lower, and the final AUC higher, by about 0.015).
2. The best-epoch result is identical. If you already use early stopping with checkpoint restore (Day 24), a schedule buys you a smoother, more robust endpoint, not a better optimum, on a problem this small.

**Takeaway:** a schedule is cheap insurance, not a source of accuracy on small tabular data. It matters a great deal more at scale, where you train once, for a fixed budget, and cannot early-stop your way out.

### Step 4 — Batch size (5 min)

One seed, learning rate scaled linearly with batch size, 10 epochs:

| Batch | Best val loss | Final val AUC | Wall time |
| --- | --- | --- | --- |
| 32 | 0.4863 | 0.6891 | 9.9 s |
| 256 | 0.4867 | 0.6723 | 3.2 s |
| 2048 | 0.4917 | 0.6844 | 1.8 s |

The quality barely moves (the AUC differences are within seed noise, which Day 24 showed is about ±0.01), while wall time falls 5×. Batch 2048 is slightly worse on loss, a hint of the large-batch effect. This is a CPU run on 13,000 rows. On a GPU the same logic produces a much larger time difference, because small batches leave the hardware idle.

### Step 5 — Adam vs AdamW (5 min)

The cleanest experiment: set the loss gradient to zero, so *only* weight decay acts. One weight, starting at 1.0, 50 steps, lr 0.01:

| Optimizer | wd = 0.1 | wd = 1.0 |
| --- | --- | --- |
| Adam (L2) | 0.5368 | 0.5368 |
| AdamW | 0.9512 | 0.6050 |

With Adam, a tenfold change in `weight_decay` changes *nothing*. With AdamW, it does what the name says. That is the L2-versus-decoupled distinction made measurable: the gradient-normalised step removes the magnitude of the penalty.

### Step 6 — Normalization (15 min)

A 20-layer, 64-wide MLP, 10 epochs, one seed. At lr 1e-3:

| Norm | Best val loss | Final val AUC |
| --- | --- | --- |
| none | 0.4880 | 0.687 |
| batch | 0.5040 | 0.650 |
| layer | 0.5081 | 0.575 |

At lr 1e-2 (ten times higher):

| Norm | Best val loss | Final val AUC |
| --- | --- | --- |
| none | collapses | 0.5000 |
| batch | 0.4906 | 0.673 |
| layer | collapses | 0.5039 |

**What just happened?**

- At a *gentle* learning rate the un-normalised network is fine (a 20-layer ReLU MLP with the default init trains on this easy problem) and normalization costs a bit of accuracy and time. BatchNorm ran about 2–3× slower here.
- At a *high* learning rate, the un-normalised net collapses to predicting a constant (AUC exactly 0.5), and only BatchNorm survives. Normalization widens the stable learning-rate range. That, not accuracy, is its benefit.
- LayerNorm did *not* rescue this run at lr 1e-2, a reminder that the effect is architecture- and optimizer-dependent. This is a single seed, so treat the ranking of the two normalizers as an observation, not a law.
- At six layers (the Day 24 depth), normalization gave no benefit at all. **Depth is the test**: reach for normalization when the stack is deep or you need an aggressive learning rate.

> **In production.** Record the optimizer, schedule, peak learning rate, warmup steps, batch size and seed in your MLflow run (Day 16) and in a config file (Day 30). "We changed the learning rate" is the most common unrecorded difference between two training runs that disagree.

## Reflect (15 min)

### Check your understanding

1. A 30-layer ReLU network with Xavier initialization has activation std 2e-5 at the last layer. Why, and what's the fix?
2. In the range test, why pick a learning rate *below* the one that gave the lowest loss?
3. All three schedules reach the same best validation loss, yet cosine is "better". In what sense?
4. You double the batch size from 256 to 512. What do you change, and what do you verify?
5. What does it mean that Adam's shrink rate was 0.5368 for both `wd = 0.1` and `wd = 1.0`?
6. Why do transformers use LayerNorm rather than BatchNorm?
7. A model works in your notebook and gives different predictions from the served model. Name one BatchNorm-related cause.

<details>
<summary>Answers</summary>

1. Xavier assumes a symmetric activation; ReLU zeroes half its inputs, losing about half the variance per layer (the standard deviation shrinks by about √2 per layer, roughly 2^-15 ≈ 3e-5 after 30 layers, which matches the 2e-5 you measured). Use He initialization (`σ² = 2 / n_in`).
2. The lowest-loss point is already on the edge of instability (after the optimum, the loss rises sharply). Training for many steps at that rate is fragile; the steepest-descent point is a safer peak.
3. It gives a lower *final* loss because it anneals, so you don't depend on early stopping to pick a good epoch. The best epoch is the same, so the benefit is robustness, not a higher ceiling.
4. Scale the learning rate by 2 (linear rule), keep or extend the warmup, and verify against a baseline run, since the rule has limits.
5. Adam's step divides by the running RMS of the gradient, which here consists only of the decay term; the penalty's magnitude cancels. L2 regularization inside Adam is nearly independent of its coefficient; use AdamW.
6. BatchNorm depends on the batch statistics, which are unreliable for tiny or variable-length batches and awkward in autoregressive use. LayerNorm normalises each example on its own.
7. The served model ran in train mode (using batch statistics and updating running statistics), or the exported artifact lacked the running mean/variance buffers.

</details>

### Journal prompt

In `ml-lab/journal/day-026.md`: *"Of the five knobs, which would you have guessed matters most before today, and which did the experiments show matters most for a *small tabular* problem versus a *deep* one? Write the three-line 'default recipe' you'll start every new model with (optimizer, learning rate and how you'll find it, schedule)."*

### Study with NotebookLM

Add to your Week 6 notebook: this session file, Karpathy's "A Recipe for Training Neural Networks", the AdamW paper (arXiv 1711.05101), and the He initialization paper (arXiv 1502.01852).

Prompts to run:

1. "Derive, step by step, why the variance of activations in a deep linear network is multiplied by `n · σ²` per layer, and where the factor 2 in He initialization comes from."
2. "Explain the difference between L2 regularization and decoupled weight decay with a three-step numeric example using Adam."
3. "Give me five training symptoms (for example, loss explodes at step 2, loss plateaus at 0.69) and for each the most likely knob and the first experiment to run."

## Stretch goals (optional)

- Add **gradient clipping** (`torch.nn.utils.clip_grad_norm_`) to the 20-layer run at lr 1e-2 and see whether it rescues the un-normalised net.
- Re-run the normalization comparison with three seeds and report the spread. Does the LayerNorm result at lr 1e-2 hold?
- Implement a **warmup + linear decay** schedule with `LambdaLR` and compare it to cosine.
- Measure the **critical batch size** on this dataset: at what batch size does the best-epoch loss start to degrade even with learning-rate scaling?

## Further reading

- X. Glorot and Y. Bengio, [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html) (2010).
- K. He et al., [Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852) (2015): He initialization.
- I. Loshchilov and F. Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (2017): AdamW.
- S. Ioffe and C. Szegedy, [Batch Normalization](https://arxiv.org/abs/1502.03167) (2015) and J. Ba et al., [Layer Normalization](https://arxiv.org/abs/1607.06450) (2016).
- L. Smith, [Cyclical Learning Rates for Training Neural Networks](https://arxiv.org/abs/1506.01186) (2015): the range test.
- P. Goyal et al., [Accurate, Large Minibatch SGD](https://arxiv.org/abs/1706.02677) (2017): the linear scaling rule and warmup.
- PyTorch docs, [`torch.optim`](https://docs.pytorch.org/docs/stable/optim.html) (includes all the schedulers used today).

## New terms

symmetry breaking, vanishing / exploding activations, Xavier (Glorot) initialization, He (Kaiming) initialization, learning-rate range test, learning-rate schedule, cosine annealing, warmup, one-cycle schedule, critical batch size, linear scaling rule, L2 regularization, decoupled weight decay (AdamW), batch normalization, layer normalization, running statistics, gradient clipping
