# Day 67 — Train it on a small corpus; read the loss curve; sample from it

> **Month 4 · Week 14 · Session 67 of 120** · ~2 hours
> **Prerequisites:** Day 66 (your GPT and its pre-flight checks), Day 62 (tiny Shakespeare, perplexity, the bigram baseline), Day 25 (debugging training and reading loss curves), Day 26 (learning-rate schedules and weight decay)
> **You will leave with:** a 0.8M-parameter character-level GPT trained on CPU that beats the bigram baseline by a wide margin (validation loss about 1.68 vs 2.48 nats per character), a loss curve you can read phase by phase, Shakespeare-flavoured samples, and a saved checkpoint that Days 68, 70, 73 and 80 reuse.

## Learning objectives

- **Configure** a language-model training run: batch size, context length, steps, tokens seen and epochs.
- **Implement** a learning-rate warm-up with cosine decay, and gradient clipping, and explain what each protects against.
- **Estimate** train and validation loss properly (eval mode, no gradients, averaged over batches) and convert between nats, perplexity and bits per character.
- **Read** a language-model loss curve: name the phases, compare it against baselines, and diagnose common failure shapes.
- **Sample** from the model before and after training and describe what it has and hasn't learned.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 62 and 66 |
| 0:10–0:50 | Learn | The training recipe; schedules and clipping; measuring loss; reading curves; sampling |
| 0:50–1:45 | Build | Train the tiny GPT (5–10 minutes of CPU), read its curve, sample, save; experiments while it runs |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. What is perplexity, in terms of the mean negative log-likelihood (NLL)? What's the perplexity of a uniform model over 65 characters?
2. What did `get_batch` return on Day 62, and why are the targets shifted by one?
3. Which three pre-flight checks did you run on Day 66?
4. What do `model.eval()` and `torch.no_grad()` each do, and why do you need both when you measure validation loss?

<details>
<summary>Answers</summary>

1. Perplexity = exp(mean NLL). It's the effective number of equally likely choices the model is hedging between. Uniform over 65 characters: NLL = ln 65 = 4.174, perplexity = 65.
2. A batch of random contiguous windows `x` (B × T) and the same windows shifted one character to the right, `y`. Position t of `x` must predict position t of `y`, which is the next character.
3. Initial loss ≈ ln(V); causality (changing token 40 only changes positions ≥ 40); overfitting one batch.
4. `eval()` switches layers like dropout to inference behaviour. `no_grad()` stops autograd recording the computation, which saves memory and time. They're independent: `eval()` doesn't turn off gradient tracking, and `no_grad()` doesn't turn off dropout.

</details>

## Learn (40 min)

### 1. The recipe, and the vocabulary of a training run

Our model and data:

- **Model:** Day 66's GPT. 4 layers, 4 heads, width 128, context (`block_size`) 64: 809,856 parameters. This is the same size nanoGPT's README recommends for training on a laptop CPU.
- **Data:** tiny Shakespeare, 1,115,394 characters, 65 distinct characters. The first 90% (1,003,854 characters) is training data; the last 10% (111,540) is validation. The split is *contiguous*, not random. A random split of overlapping windows would put near-duplicates of training text into validation and flatter the model. The last 10% is also the end of the file, which means different plays and characters, so validation is slightly harder than training even for a model that doesn't overfit.

LLM people describe training in **steps** and **tokens**, not epochs. One **step** is one optimiser update on one batch. Each batch here is 32 windows × 64 characters = 2,048 **tokens** (characters, for us), and every one of those positions is a prediction with a loss. 1,500 steps × 2,048 = **3,072,000 tokens seen**, which is 3.1 **epochs** (passes) over the training split. Because `get_batch` samples random windows, an "epoch" isn't a clean pass: some characters are seen more often than others. For large models the data is usually seen about once, so "tokens seen" is the natural unit, and Day 69's scaling laws are written in it.

The step itself is the Day 24 loop, with two additions:

```python
for step in range(max_steps):
    lr = lr_at(step, cfg)                          # 1. schedule
    for g in opt.param_groups:
        g["lr"] = lr
    x, y = get_batch(train_data, batch_size, block_size, generator=gen)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 2. clipping
    opt.step()
```

### 2. Warm-up and cosine decay

The learning rate isn't constant. Ours follows nanoGPT's schedule:

- **Linear warm-up** for the first 100 steps, from almost 0 to the peak (3e-3).
- **Cosine decay** from the peak down to a floor of 3e-4 (a tenth of the peak) at the last step: `lr = min_lr + 0.5·(peak − min_lr)·(1 + cos(π·progress))`, with progress going from 0 to 1.

Why warm up? At step 0, Adam's estimate of each parameter's gradient variance comes from a handful of samples and is unreliable, while the randomly initialised network produces large, inconsistent gradients. Full-size steps here can push the model into a bad region it never recovers from, or produce a loss spike. Starting small lets the statistics settle. Transformers are especially sensitive to this; the original paper used a 4,000-step warm-up (Day 65).

Why decay? Early in training, large steps make fast progress across the loss surface. Later, the remaining improvements are fine adjustments, and large steps just bounce around the minimum. That bouncing is visible as noise in the batch loss. Lowering the learning rate lets the model settle into the bottom of the valley, and the final stretch of a decaying schedule often produces a noticeable drop in loss. Cosine is a popular smooth shape. Many recent runs use **warmup-stable-decay (WSD)** instead: a constant rate for most of training and a short decay at the end. WSD lets you branch a decayed checkpoint off at any point without committing to a total length up front.

### 3. Gradient clipping

`clip_grad_norm_(params, 1.0)` computes the norm of *all* gradients concatenated into one vector. If it's above 1.0, it scales every gradient down by the same factor so the total norm is 1.0. The direction is unchanged; only the step length is capped.

It's a safety valve. Occasionally a batch produces a gradient many times larger than usual: an odd batch, or a sharp region of the loss surface. Without clipping, one such step can undo hours of training and show up as a **loss spike**. With clipping, the worst a single batch can do is bounded. Nearly every LLM training run clips at 1.0.

> **Infra analogy.** Clipping is a rate limiter on change: like `maxSurge` and `maxUnavailable` on a Kubernetes rollout, it doesn't change *where* you're going, it caps how far one step can move you. **Where it breaks:** a rollout limit is a fixed policy you tune once. How often clipping kicks in is a *signal*: if it fires on most steps, your learning rate is probably too high. Large-scale runs log the gradient norm every step for this reason.

### 4. Measuring the loss honestly

The loss printed by a training step is the **batch loss**: one batch, measured *before* the update, with dropout on if you use it. It's noisy and slightly optimistic. To compare models you need an **estimate**: switch to `eval()`, turn off gradients, average the loss over several batches, then switch back. `estimate_loss` in `train.py` does this with 10 batches of 32 windows for each split, every 250 steps. Ten batches is 20,480 predictions, enough to make differences of about 0.02 meaningful at this scale.

Three units describe the same number:

| Unit | Formula | Uniform (65) | Our bigram (Day 62) |
| --- | --- | --- | --- |
| Cross-entropy (nats per character) | mean NLL with natural log | 4.174 | 2.482 |
| Perplexity | exp(nats) | 65.0 | 11.96 |
| Bits per character (bpc) | nats / ln 2 | 6.02 | 3.58 |

**Bits per character** is common in the compression and character-level modelling literature. It's literally the number of bits an ideal compressor would need per character if it used the model's probabilities (arithmetic coding). A language model *is* a compressor, and lower loss means better compression. Losses in different units, or over different tokenizations, aren't comparable: a loss of 3.0 per BPE token isn't worse than 1.7 per character, because a token covers about four characters. Day 61's tokenizers make this concrete. Normalise to bits per byte or per character before comparing models with different tokenizers.

### 5. Reading the loss curve

A healthy character-level run goes through recognisable phases, and each has a reference line you can compute without training anything:

1. **Uniform → unigram (first tens of steps).** The loss falls from ln 65 = 4.17 to about 3.35, the loss of a model that knows only *how often* each character occurs (spaces and `e` are common, `Z` is rare). Learning frequencies needs only the output biases, so it happens fast.
2. **Unigram → bigram (first ~200 steps).** The loss passes 2.48, the bigram baseline: the model has learned which character tends to follow which. It's now as good as Day 62's whole model.
3. **The long tail.** Slower, steady improvement as the model uses more context: common words, then capitalised speaker names followed by a colon and a newline, then line lengths and word order. Most of the training time is spent here, buying fractions of a nat.
4. **The generalisation gap.** Train and validation loss separate as the model starts memorising specifics of the training text. A small, stable gap is normal. A gap that grows while validation loss rises is **overfitting**: stop earlier, add data, or regularise (dropout, weight decay).

And some unhealthy shapes:

| What you see | Likely cause |
| --- | --- |
| Loss flat from step 0 | Learning rate 0 or tiny; parameters not passed to the optimiser; gradients not flowing (Day 66's check 3 should have caught it) |
| Loss falls, then rises steadily | Learning rate too high; or (validation only) overfitting |
| Occasional sharp spikes, then recovery | Bad batches or too high a learning rate; clipping limits the damage |
| `nan` | Overflow: learning rate far too high, a log of 0, a division by 0; with fp16, a loss-scaling problem |
| Validation far below train | Data leakage between splits, or dropout on during training but off during evaluation (expected, but only by a little) |

> **In production.** Large-scale pretraining runs are watched like production services: loss, gradient norm, learning rate, throughput (tokens/s) and hardware utilisation stream to a dashboard, with alerts on spikes and stalls. When a spike doesn't recover, the standard response is to roll back to an earlier checkpoint, skip the offending data and continue. The OPT-175B logbook documents this operational work day by day, and the PaLM paper describes restarting from a checkpoint about 100 steps before a spike and skipping 200–500 batches of data. Day 70 sets up MLflow, a small version of this tracking.

### 6. Sampling: what the model learns

**Autoregressive generation** turns the model into a text generator: feed a prompt, take the probability distribution at the last position, sample a character, append it, repeat. Day 68 covers the choice of sampling rule. Today we use **temperature** 0.8, which divides the logits by 0.8 before the softmax and makes the distribution slightly sharper than the model's own.

Samples are the qualitative half of evaluation. The loss tells you *how much* the model has learned; samples show *what*. Expect this progression as the loss falls: random characters (around 4.2), plausible character frequencies but no words (3.3), pronounceable fragments (2.5), real short words and the play format of capitalised names, colons and line breaks (2.0), longer real words and some phrases (1.7), and, much later and with much larger models, grammatical sentences. Our model will reach roughly the 1.7 stage. It's learning *the surface statistics of the text*. It has no idea who Romeo is.

## Build (55 min)

The training code is [`labs/week_14/train.py`](../../../labs/week_14/train.py) (`TrainConfig`, `lr_at`, `estimate_loss`, `train`, `save_trained`), and the script is [`labs/week_14/day_067_train.py`](../../../labs/week_14/day_067_train.py).

```bash
uv run python labs/week_14/day_067_train.py
```

**This is the longest-running lab of the month.** In the reference run it took 556 seconds (about 9 minutes) on a 16-core machine that was also running several other heavy jobs. On an idle modern laptop CPU, expect it to be faster; budget 5–10 minutes either way. Start it first, then read Steps 1–2 and do Step 5's exercises while it runs. Days 68, 70, 73 and 80 load the checkpoint it saves, and if the checkpoint is missing they train it first (`train_or_load`).

### Step 1 — Write the training loop (15 min, while you wait)

If you're writing your own `train.py` rather than reading the reference, you need:

1. `TrainConfig`, a dataclass: `max_steps=1500, batch_size=32, lr=3e-3, min_lr=3e-4, warmup_steps=100, weight_decay=0.1, grad_clip=1.0, eval_interval=250, eval_batches=10, seed=1337`.
2. `lr_at(step, cfg)` implementing Learn §2. Test it: step 0 should give `lr/warmup_steps`, step `warmup_steps − 1` the peak, the midpoint of the decay `(lr + min_lr)/2`, and the last step `min_lr`. The reference test is `test_lr_schedule_warms_up_then_decays_to_min`.
3. `estimate_loss(model, data, batches, batch_size, generator)` from Learn §4. Remember to restore training mode afterwards.
4. `train(model, data, cfg)`: the loop from Learn §1, calling `estimate_loss` on both splits every `eval_interval` steps and at the end, and recording everything in a `History` (per-step batch loss and learning rate; per-evaluation train and validation loss).

Use two separate `torch.Generator`s, one for training batches and one for evaluation batches. Then evaluation doesn't change which training batches you get, and the run is reproducible.

### Step 2 — Before training (5 min)

The script prints the setup and a sample from the untrained model:

```text
model: GPTConfig(vocab_size=65, block_size=64, n_layer=4, n_head=4, d_model=128, dropout=0.0, bias=True)
parameters: 809,856 total, 793,344 non-embedding
training budget: 1500 steps x 32 x 64 = 3,072,000 tokens (3.1 epochs of 1,003,854 training chars)
expected initial loss ln(65) = 4.174
Day 62 count-bigram val loss to beat: 2.482
sample BEFORE training: 'ROMEO:\nt3ZrjmhPPdkARxLsXltUWRoHKu  eThjyU&&NdkIgAlsvSBUMycccD$BygX-fntw\nkVrM z&?j D?RbsOEHelC!BTg3pUhPRCslMa--3KyporWiXkMwRJIRc'
```

**What just happened?** The untrained model samples close to uniformly: rare symbols like `$`, `&` and `3` appear as often as `e`. That's what a loss of 4.17 looks like.

### Step 3 — The training log (10 min)

```text
step     0  train 4.172  val 4.169  (  3.4s)
step   250  train 2.191  val 2.216  (102.6s)
step   500  train 1.885  val 1.999  (184.5s)
step   750  train 1.736  val 1.876  (285.4s)
step  1000  train 1.596  val 1.806  (398.0s)
step  1250  train 1.553  val 1.734  (491.6s)
step  1500  train 1.514  val 1.679  (555.6s)
trained in 556s (370 ms/step)
final: train 1.514  val 1.679  (val perplexity 5.36, 2.42 bits/char)
```

Your times will differ. With the fixed seeds, your losses should be within a few hundredths of these.

**What just happened?**

- By step 250 the model is at 2.22, already below the bigram's 2.48. Everything after that is the model using more than one character of context.
- Validation perplexity fell from 65 to 5.36: at each character, the model is effectively choosing between about five options instead of 65. The bigram hedged between about 12.
- The train/validation gap grew from 0.03 at step 250 to 0.17 at the end. Part of that is memorisation (3.1 epochs over the same text). Part is the split: validation is the end of the file, different plays. Validation is still falling at step 1,500, so we aren't overfitting yet; more steps would still help.
- Throughput: 3,072,000 tokens in 556 s is about 5,500 tokens per second. By Day 69's rule (training FLOPs ≈ 6 × parameters × tokens), that's 1.49 × 10¹³ FLOPs in 556 s, about 27 GFLOP/s (billion floating-point operations per second). A single modern GPU sustains several hundred times that on a model this size, and far more on large models that keep it busy.

### Step 4 — Read the curve (10 min)

Open `labs/week_14/output/day067_loss_curve.png`. The left panel shows the per-step batch loss (faint), a 25-step moving average, the validation estimates (dots), the uniform line at 4.17 and the bigram line at 2.48. The right panel shows the learning-rate schedule.

Find each phase from Learn §5:

- The plunge from 4.17 happens during warm-up: the moving average crosses the unigram level (about 3.35) at step 28.
- The moving average crosses the bigram line at step 120 (single batches first dip below it at step 75).
- After step 400 the curve flattens into the long tail. The faint batch-loss band is about ±0.1 around the moving average: batch-to-batch noise, which is why single-batch losses can't be used to compare models.
- The band is just as wide at steps 1,200–1,500 as at 400–700 (a standard deviation of 0.039 around the moving average in both), even though the learning rate has fallen below 1e-3 from step 1,024. At this scale the noise comes mostly from *which* 32 windows land in each batch, not from the step size. The falling learning rate shows up instead as the curve continuing to drift down rather than levelling off.

Now compare with published numbers. nanoGPT's README trains the same architecture on CPU (batch 12, 2,000 iterations) and reports a validation loss of about 1.88; we got 1.68 with twice as many tokens (3.07M vs 1.54M) and a higher peak learning rate. On one A100 GPU, its 10.7M-parameter configuration (6 layers, width 384, context 256, with dropout) reaches 1.47 in about 3 minutes. The lesson for Day 69: more parameters *and* more tokens both buy loss, and hardware decides how many of each you can afford.

### Step 5 — Samples after training, and the checkpoint (10 min)

```text
sample AFTER training (temperature 0.8):
ROMEO:
Thou makes thou not made a meanst was with stree
Though you for me rechest this being some one
Bosome so your wake a man: my friend, none hands
How speak one a man in his gall to him,
Curselves his vantal be plaint.

HASWICK:
Have feits of me fleom with the medge to my point
Spater of this stand mar
saved: ['config.json', 'model.safetensors', 'training.json', 'vocab.json']
checkpoint dir: labs/week_14/output/tiny_gpt
```

**What just happened?** Compare this with the "before" sample. The model has learned:

- the play format: verse lines of roughly the right length, a blank line, a capitalised speaker name and a colon (`HASWICK:` is invented but shaped like `WARWICK:`);
- many real words (`Thou`, `made`, `with`, `this`, `being`, `friend`, `speak`, `him`) and Shakespearean texture (`Thou`, `his gall`);
- punctuation that mostly makes sense: commas and colons mid-line, full stops at line ends.

It has *not* learned grammar beyond a few words, meaning, or consistency. Pseudo-words like `rechest` and `fleom` are what a character model does when the probabilities favour plausible letter sequences that happen not to be words. With a 64-character context it can't carry anything across more than a line or so.

The checkpoint folder holds `config.json` and `model.safetensors` (Day 66), plus `vocab.json` (the 65 characters, our "tokenizer") and `training.json` (the training config, final losses, time and tokens seen). Day 70 turns that metadata into a model card.

Experiments to try in a copy of the script (each with `TrainConfig(max_steps=300)` to keep them short; compare the step-300 validation loss with the reference run's curve):

1. Set `lr=3e-2`. Does training diverge, spike or just do worse? Look at the batch loss in the first 100 steps.
2. Set `warmup_steps=0` at the default learning rate. Is the early curve any different at this small size?
3. Set `block_size=16` in the model config. How much worse is the loss with a quarter of the context?
4. Set `grad_clip=1e9` (effectively no clipping), and add a line that records the gradient norm `clip_grad_norm_` returns. How often would clipping at 1.0 have fired?

Write down what you predicted *before* running each one, and what happened.

## Reflect (15 min)

### Check your understanding

1. A run uses batch 64, context 256 and 5,000 steps on a 1M-token dataset. How many tokens does it see, and how many epochs is that?
2. What problem does learning-rate warm-up address, and what problem does decay address?
3. Gradient clipping fired on 90% of steps in your run. What does that suggest, and what would you change?
4. Your final validation loss is 1.679 nats per character. Convert it to perplexity and bits per character.
5. Why is the validation split taken from the end of the file rather than sampled at random?
6. Model A reports 1.9 nats per token with a 50k-token BPE vocabulary; model B reports 1.7 nats per character. Which is better? What would you need to know to decide?
7. Your train loss keeps falling, but validation loss has risen for the last 500 steps. What's happening, and name two remedies.

<details>
<summary>Answers</summary>

1. 64 × 256 × 5,000 = 81,920,000 tokens, about 82 epochs. That's heavy repetition, so expect overfitting unless the model is small or regularised.
2. Warm-up: early on, Adam's statistics are unreliable and the gradients of a random network are large and inconsistent, so full-size steps can destabilise training. Decay: late in training, large steps bounce around the minimum, and smaller steps let the model settle into it.
3. The gradients are routinely larger than the threshold, so clipping is acting as a hidden learning-rate cut and probably masking a learning rate that's too high. Lower the learning rate (or lengthen warm-up) until clipping fires only occasionally.
4. Perplexity = e^1.679 ≈ 5.36. Bits per character = 1.679 / ln 2 ≈ 2.42.
5. Random windows overlap, so a random split would put near-copies of training text in validation and understate the true error. A contiguous held-out block is cleaner, and closer to "new text".
6. You can't tell from these numbers. A BPE token covers several characters (about four for English), so 1.9 nats per token is about 0.5 nats per character, which would be much better than B. To compare properly, convert both to bits per character or bits per byte on the same validation text.
7. Overfitting: the model is memorising the training text. Remedies: stop at the best validation checkpoint (early stopping), get more data, use a smaller model, or add regularisation (dropout, more weight decay).

</details>

### Journal prompt

Paste your loss curve into your journal. Annotate it with the four phases from Learn §5 and the two baseline lines. Then write three sentences: what surprised you about the samples, what you would change first to get a lower validation loss in the same 10 minutes of CPU, and what you'd want to log if this run took ten days instead of ten minutes.

### Study with NotebookLM

Add to your **Week 14** notebook: this session file; the [nanoGPT README](https://github.com/karpathy/nanoGPT); Karpathy, [The Unreasonable Effectiveness of Recurrent Neural Networks](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) (the original tiny Shakespeare post); and the [OPT-175B logbook](https://github.com/facebookresearch/metaseq/blob/main/projects/OPT/chronicles/OPT175B_Logbook.pdf).

Prompts:

- "Using the RNN effectiveness post, describe how the samples changed as training progressed, and compare that with my samples before and after training."
- "From the OPT-175B logbook, list three training incidents (loss spikes, hardware failures, restarts) and what the team did about each."
- "Quiz me: give me five loss curves described in words, and ask me to diagnose each one."

## Stretch goals (optional)

1. **Train longer.** Run 4,000 steps (about 2.7× the time). Plot both runs on one figure. Does validation keep improving, or does the gap start to grow? Where would you stop?
2. **Gradient-norm logging.** Record the pre-clipping gradient norm at every step and plot it alongside the loss. Find the steps where it spikes, and look at whether the loss responds.
3. **Warmup-stable-decay.** Implement a WSD schedule (warm-up, constant, then a linear decay over the last 20% of steps) and compare the final validation loss with cosine at the same number of steps.

## Further reading

- Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT), the "I only have a macbook" section of the README.
- Karpathy, [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) (2019).
- Loshchilov and Hutter, [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983) (2017), the origin of cosine schedules.
- Hu et al., [MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies](https://arxiv.org/abs/2404.06395) (2024), which introduced the warmup-stable-decay schedule.
- Zhang et al., [OPT: Open Pre-trained Transformer Language Models](https://arxiv.org/abs/2205.01068) (2022), on training instabilities and restarts.
- Chowdhery et al., [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311) (2022), Section 5.1 on loss spikes.
- Delétang et al., [Language Modeling Is Compression](https://arxiv.org/abs/2309.10668) (2023).

## New terms

step, tokens seen, epoch, contiguous validation split, learning-rate warm-up, cosine decay, warmup-stable-decay (WSD), gradient clipping, gradient norm, loss spike, batch loss, loss estimate, bits per character (bpc), bits per byte, unigram baseline, generalisation gap, early stopping, autoregressive generation, temperature, throughput (tokens per second)
