# Day 27 — Regularization for deep nets: dropout, early stopping, augmentation; checkpointing and resuming

> **Month 2 · Week 6 · Session 27 of 120** · ~2 hours
> **Prerequisites:** Day 13 (generalization and overfitting), Day 24 (early stopping), Day 26 (weight decay, AdamW)
> **You will leave with:** a controlled overfitting experiment comparing six regularizers, the instinct that *model size is a regularizer too*, and a checkpoint/resume implementation you've proven restores training bit-for-bit

## Learning objectives

- **Create** a deliberate overfitting situation and measure it with the train/validation gap.
- **Compare** dropout, weight decay, input-noise augmentation, early stopping and a smaller network on equal terms.
- **Explain** why a weight-decay coefficient has to be sized against the learning rate.
- **Write** a checkpoint that contains everything needed to resume exactly, and write it atomically.
- **Demonstrate** that a resumed run is identical to an uninterrupted one, and that a weights-only resume is not.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 26 |
| 0:10–0:45 | Learn | Why networks overfit; the regularizer menu; what is in a checkpoint; atomic writes; preemption |
| 0:45–1:45 | Build | The 1,000-row overfitting lab; six regularizers; kill and resume a run; prove bit-exactness |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Why does `Adam(weight_decay=0.1)` shrink weights at roughly the same rate as `weight_decay=1.0`?
2. When is normalization worth adding?
3. You scale the batch size 8×. What do you do to the learning rate, and what do you add?
4. What did the six-layer schedule comparison show about the *best* validation loss across schedules?

<details>
<summary>Answers</summary>

1. The L2 term is folded into the gradient and then divided out by Adam's adaptive scaling. Use AdamW, which decays the weights directly.
2. When the network is deep, or you need a high learning rate. At six layers it gave no benefit here.
3. Scale it roughly 8× (linear scaling rule) and add warmup, then verify.
4. It was the same (about 0.486–0.487): schedules changed the endpoint, not the optimum.

</details>

## Learn (35 min)

### 1. Why big networks overfit

A network with more parameters than training examples can memorise: Day 25 showed a network driving the loss on 64 rows to 1e-5, including the label noise. Memorisation is perfectly fine for the training loss and catastrophic for generalization. In Day 13 you met the bias-variance trade-off. Neural networks are the extreme case: they are over-parameterised by design, and *regularization* is how you stop that capacity being used to fit noise.

The signature of overfitting is a **widening gap**: training loss keeps falling while validation loss reaches a minimum and rises. Today you create that on purpose, then try six remedies.

### 2. The regularizer menu

| Regularizer | What it does | Knob |
| --- | --- | --- |
| **Early stopping** | Stop at the validation minimum and keep that epoch's weights | patience |
| **Dropout** | Randomly zero a fraction of activations each step (only in train mode), preventing co-adaptation; at eval the full network is used | `p` |
| **Weight decay** (AdamW) | Shrink the weights toward zero, preferring simpler functions | `lr × wd` per step |
| **Data augmentation** | Create new training examples by label-preserving transformations (flip or crop an image; jitter a feature) | transformation strength |
| **Smaller model** | Less capacity to memorise | width and depth |
| **More data** | The only regulariser that never hurts | — |

Dropout is implemented with an *inverted* scaling: during training the surviving activations are multiplied by `1/(1−p)`, so the expected activation is unchanged and nothing needs rescaling at inference. That is also why forgetting `model.eval()` (Day 23) changes predictions: dropout stays on.

**Augmentation** deserves a note because the best examples live in images (Day 31): flips, crops and colour jitter encode an *invariance* you know is true. For tabular data like ours, there's no natural invariance. Today we use **input noise** (Gaussian noise on the standardised features during training only) as the tabular analogue. It acts as a smoothness prior: nearby inputs should give similar outputs.

### 3. Size the weight decay against the learning rate

With AdamW each step multiplies the weights by `(1 − lr · wd)`. At `lr = 1e-3` and `wd = 0.1` that is `1 − 1e-4`: over 1,000 steps the weights shrink by about 10%. The *product* matters, not `wd` alone. A decay of 0.1 sounds large and is in fact tiny at this learning rate. That is why transformer recipes use 0.01–0.1 with learning rates around 1e-4 to 1e-3 over *hundreds of thousands* of steps, and why on a small run you may need a decay that looks absurd (we use 5).

### 4. Checkpointing: what must be in the file

A **checkpoint** is a snapshot from which training can continue. Weights alone are not enough. To resume *exactly* you need:

1. **Model weights** (including buffers such as BatchNorm running statistics).
2. **Optimizer state.** Adam keeps two moment estimates for every parameter (Day 28's "8 bytes per parameter"). Without them the first steps after resuming behave like a cold start.
3. **Scheduler state**, so the learning rate is where it was.
4. **The epoch/step counter and the history** (loss curves).
5. **Random number generator (RNG) state**, so dropout masks and shuffling continue the same sequence.
6. For mixed precision (Day 28): the **gradient scaler** state.

Two operational rules:

- **Write atomically.** Write to `ckpt.pt.tmp`, then `os.replace()` it onto `ckpt.pt`. A process killed halfway through a write must never leave a truncated file under the real name. Your infra instincts for log rotation and config deploys apply directly.
- **Load safely.** `torch.load` unpickles arbitrary Python objects, and loading an untrusted file can execute code (Day 17). Use `torch.load(path, weights_only=True)`, and keep the checkpoint made only of tensors, numbers and dicts so it loads that way. For *sharing* weights, prefer `safetensors` (Day 41).

> **Infra analogy.** A checkpoint is a VM snapshot or database backup. A snapshot of the disk without the memory (weights without optimizer state) boots, but it's not the same machine. Like any backup, an untested restore is a hope, not a recovery plan, so today we test the restore.

> **In production.** Cloud GPUs get **preempted**: spot/low-priority capacity is 60–90% cheaper because the provider can take it back with a minute's notice. A training job that checkpoints every N minutes and resumes automatically turns that discount into a safe default. A job that can't resume can only run on full-price capacity. Checkpoint frequency is a cost/risk trade-off: the interval is the maximum work you can lose.

## Build (60 min)

Reference: [day_027_regularization_checkpointing.py](../../../labs/week_06/day_027_regularization_checkpointing.py) and [reg_tools.py](../../../labs/week_06/reg_tools.py).

```bash
uv run python labs/week_06/day_027_regularization_checkpointing.py
```

The script trains seven 60-epoch runs plus the resume demo and takes a few minutes on a laptop CPU (about 4.5 minutes in the reference run).

### Step 1 — Create the overfitting problem (10 min)

We keep only **1,000** of the training rows, build a wide network (256-256 hidden units), and train for 60 epochs with a cosine schedule and no regularization.

```text
no regularization: train loss 0.598 -> 0.093; val loss best 0.4954 at epoch 4, final 0.9012
early stopping (patience 5) would have kept the epoch-4 weights
```

**What just happened?** The training loss fell from 0.598 to 0.093: the network memorised 1,000 rows. Validation loss was best at epoch 4 and then roughly *doubled* by epoch 60 (0.4954 to 0.9012), and the final AUC is 0.609, against 0.72 for models trained on all the data. Early stopping with patience 5 would have kept epoch 4: that alone is "regularization" worth about 0.4 nats of validation loss.

### Step 2 — Six regularizers (20 min)

Same data, network and 60 epochs (except the smaller net). The table reports the final train loss, the best validation loss over the run, the *final* validation loss and the final validation AUC.

| Variant | Final train | Best val | Final val | Final AUC |
| --- | --- | --- | --- | --- |
| none | 0.093 | 0.4954 | 0.9012 | 0.6094 |
| dropout 0.3 | 0.2806 | 0.4935 | 0.6517 | 0.6307 |
| AdamW wd 0.1 | 0.0943 | 0.4953 | 0.8920 | 0.6095 |
| AdamW wd 5 | 0.2108 | 0.4941 | 0.6190 | 0.6281 |
| input noise 0.3 | 0.3100 | 0.4940 | 0.6050 | 0.6271 |
| smaller net (16 units) | 0.4550 | 0.4929 | 0.4951 | 0.6745 |
| dropout + noise + wd 0.1 | 0.3947 | 0.4929 | 0.5365 | 0.6502 |

Read it column by column:

- **Best val** is the same, about 0.493–0.495, in *every* row. No regularizer lets this network find a better optimum than early stopping would. All they do is slow the overfitting *after* that optimum.
- **Final val** is where they differ: none is 0.90, dropout 0.65, weight decay (5) 0.62, noise 0.61, the combination 0.54, and the **smaller network 0.495**, essentially no overfitting at all, with the best final AUC (0.6745).
- **wd 0.1 did almost nothing** (final val 0.8920 vs 0.9012). The per-step decay is `lr × wd = 1e-3 × 0.1 = 1e-4`, as computed above. It takes `wd = 5` before decay matters.
- The final train loss tells you how hard each variant constrains the network: 0.09 (free) to 0.46 (small network).

**Takeaway:** for 1,000 rows the best "regularizer" is a model that is the right size. Regularization recipes are for when you need the capacity (large data, hard problem) and want to control how it's used. When early stopping and a smaller network are available, try them first: they're free.

### Step 3 — Checkpoint, kill, resume (20 min)

The script trains a configuration (dropout 0.3, noise 0.1, weight decay 0.01, 20 epochs) three ways:

1. **Uninterrupted**, as the reference.
2. **Killed** after epoch 8: training stops and the checkpoint is left on disk (920 KiB).
3. **Resumed** from that checkpoint, continuing to epoch 20.

```text
killed after epoch 8; checkpoint is 920 KiB
resumed run reached epoch 20
identical weights to the uninterrupted run: True
identical loss history: True
checkpoint keys: ['model', 'optimizer', 'result', 'scheduler', 'torch_rng']
```

The resumed run is **bit-exact**: not "close", the same floating-point numbers, because the checkpoint holds the optimizer moments, the scheduler position and the RNG state, and because epoch `e`'s shuffle order is derived from `seed + e` (so it doesn't depend on history). The test AUC of the final model is 0.706.

> **Checkpoint.** `torch.equal(a, b)` on every parameter, plus identical loss histories, is the acceptance test for any resume implementation you write. It is run in `labs/week_06/test_day_026_030.py`.

Bit-exactness holds on the *same machine and library versions*. Across hardware, or if you change the number of data-loader workers or GPUs, expect "statistically the same", not identical.

### Step 4 — The classic mistake: resume weights only (10 min)

Many scripts save `model.state_dict()` only. The script resumes from the same epoch-8 checkpoint but restores only the weights, with fresh Adam moments and a fresh RNG (it even fast-forwards the scheduler by hand, the best a weights-only resume can do):

```text
resume from weights only (fresh optimizer moments and RNG):
  final val loss 0.50698 vs 0.50741 uninterrupted; largest weight difference 2.02e-02
```

Look closely: the weights-only run is not *worse* here (0.50698 vs 0.50741), and that's the trap. The run completes, the loss looks fine and nothing alerts you. But it is **no longer reproducible**: the weights differ by up to 0.02, Adam's moments were cold, and the dropout and noise masks follow a different random sequence. On a large run a cold optimizer restart can cause a visible loss spike. And if you forgot to fast-forward the scheduler, the learning rate would silently restart from its peak. Treat "model-only" checkpoints as *inference artifacts*, and "full-state" checkpoints as *training artifacts*, and name them differently.

## Reflect (15 min)

### Check your understanding

1. Best validation loss was nearly identical for all six regularizers. What did the regularizers change, then?
2. Why did `wd = 0.1` do almost nothing while `wd = 5` worked? What number would you compute to predict that?
3. Dropout is on during training and off during evaluation. What bug does forgetting `model.eval()` produce, and how would you notice?
4. List the six things in a full-state checkpoint and say which one you'd forget first.
5. Why `os.replace` from a temp file instead of writing straight to `ckpt.pt`?
6. Your spot GPU job is preempted every ~3 hours on average and a checkpoint takes 40 seconds to write. How would you choose the checkpoint interval?
7. The weights-only resume produced a *lower* final validation loss than the uninterrupted run. Is that evidence that it's better?

<details>
<summary>Answers</summary>

1. How fast and how far validation loss *deteriorates* after the optimum; the final model's quality. They make the endpoint robust, so you don't depend on stopping at exactly the right epoch.
2. `lr × wd`, the fraction of the weights removed per step (1e-4 at `wd = 0.1`, 5e-3 at `wd = 5`), multiplied by the number of steps.
3. Predictions are noisy and vary run to run on identical inputs (the dropout masks are random), and usually slightly worse. You'd notice non-deterministic outputs from a "deterministic" model, or an eval metric below the training-time validation figure.
4. Weights, optimizer state, scheduler state, step/epoch counter and history, RNG state, and (for mixed precision) the gradient scaler. The RNG state and scheduler state are the usual ones forgotten.
5. A crash during the write would leave a truncated checkpoint under the real name and destroy the last good one. The rename is atomic on POSIX filesystems.
6. The expected loss on preemption is about half the interval, and the overhead is 40 s per checkpoint. An interval of 10–15 minutes loses about 5–7 minutes of work per preemption on average, with 4–7% overhead. The optimum is a square-root-style compromise: shorter if work is expensive, longer if checkpoints are slow.
7. No. A 0.0004 difference on one run is well inside seed noise (Day 24). The point is that the run is no longer the same experiment: it can't be reproduced or audited.

</details>

### Journal prompt

In `ml-lab/journal/day-027.md`: *"Which of your own past systems had the equivalent of an untested restore? Write the three-line acceptance test you'd require of any checkpoint/resume feature, and say which regularizer you'd reach for first on a new model and why."*

### Study with NotebookLM

Add to your Week 6 notebook: this session file, the original dropout paper (Srivastava et al., 2014), the PyTorch [serialization semantics note](https://docs.pytorch.org/docs/stable/notes/serialization.html), and Day 13's session.

Prompts to run:

1. "Explain why inverted dropout scales by 1/(1−p) during training, and what happens at inference."
2. "Give me a checklist of everything I need to save to resume a mixed-precision training job exactly, and what could silently differ if I leave each item out."
3. "Quiz me with five scenarios where the validation curve looks a certain way, and I have to choose the first regularizer to try."

## Stretch goals (optional)

- Add **label smoothing** or **mixup** to the lab and see whether it beats input noise.
- Make `train_resumable` save every `k` epochs and keep the last 3 checkpoints (rotation). Test a kill *during* the write by raising an exception between `torch.save` and `os.replace`.
- Write the checkpoint with `safetensors` for weights plus a JSON file for the rest. What do you lose?
- Run the 1,000-row experiment with five seeds and report the spread of each variant's final AUC. Which differences survive?

## Further reading

- N. Srivastava et al., [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html) (JMLR, 2014).
- PyTorch docs, [Serialization semantics](https://docs.pytorch.org/docs/stable/notes/serialization.html) and [Saving and loading a general checkpoint](https://docs.pytorch.org/tutorials/recipes/recipes/saving_and_loading_a_general_checkpoint.html).
- PyTorch docs, [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html): what is and isn't deterministic.
- C. Zhang et al., [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530) (2017): networks memorise even random labels.

## New terms

overfitting, generalization gap, regularization, dropout (inverted), data augmentation, input noise, early stopping, patience, model capacity, checkpoint, full-state checkpoint, atomic write, bit-exact resume, preemption, RNG state, `weights_only`
