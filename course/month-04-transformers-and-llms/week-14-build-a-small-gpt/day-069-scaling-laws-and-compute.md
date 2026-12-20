# Day 69 — Scaling laws and compute budgets (FLOPs ≈ 6·N·D), data quality and mixture

> **Month 4 · Week 14 · Session 69 of 120** · ~2 hours
> **Prerequisites:** Day 67 (your training run and its loss curve), Day 66 (counting parameters), Day 28 (GPU hardware, FLOP/s and mixed precision)
> **You will leave with:** the ability to estimate the compute, GPU-hours and compute-optimal model size for a training run from three numbers; a miniature iso-FLOP experiment of your own that shows why "bigger" isn't automatically better at a fixed budget; and measured evidence of how noise and data mixture change what a model learns.

## Learning objectives

- **Derive** the training-compute rule C ≈ 6·N·D and **check** it against published training runs.
- **Explain** what a scaling law is, and how the Kaplan (2020) and Chinchilla (2022) results differ and why.
- **Compute** a compute-optimal model size and token count for a FLOP budget, and convert FLOPs to GPU-hours using model FLOPs utilisation (MFU).
- **Run** an iso-FLOP experiment and interpret where its optimum falls.
- **Explain** why modern models are trained far past Chinchilla-optimal, and how data quality, repetition and mixture affect the outcome.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions on parameters, tokens and FLOP/s |
| 0:10–0:55 | Learn | 6ND; scaling laws; Kaplan vs Chinchilla; budgets and MFU; over-training for inference; data quality, repetition and mixture |
| 0:55–1:45 | Build | Check 6ND against real runs; a budget table; an iso-FLOP sweep; noise and mixture experiments |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. How many parameters does your Day 67 model have, and how many tokens did it see?
2. How many floating-point operations does multiplying a (1 × d) vector by a (d × k) matrix take?
3. A GPU is advertised at 989 TFLOP/s. Is that what your training run will achieve? Why not?
4. On Day 67, validation loss was still falling at the last step. What two things could you spend more compute on to lower it?

<details>
<summary>Answers</summary>

1. 809,856 parameters; 1,500 × 32 × 64 = 3,072,000 tokens.
2. About 2·d·k: d·k multiplications and about d·k additions. One multiply-add is counted as 2 FLOPs.
3. No. That's a peak for ideal matrix multiplications in a given precision. Real training loses time to memory movement, communication between GPUs, data loading and non-matmul operations. Good large-scale runs achieve roughly 35–55% of peak.
4. More training steps (more tokens) or a bigger model (more parameters). Today is about how to split a fixed budget between them.

</details>

## Learn (45 min)

### 1. Where 6·N·D comes from

Almost all of a transformer's compute is matrix multiplications against its weights. For one token, every weight is used in roughly one multiply-add in the forward pass: about **2·N FLOPs** (floating-point operations) for a model with N parameters. The backward pass computes two gradients for each matrix multiplication, one with respect to the input (to keep backpropagating) and one with respect to the weights (to update them), each costing about as much as the forward: **4·N FLOPs**. So training costs about 6·N FLOPs per token, and for D training tokens:

```text
C ≈ 6 · N · D          training compute, in FLOPs
```

Inference (generating or scoring text) is the forward pass only, about **2·N FLOPs per token**.

What 6ND leaves out:

- **Attention's own arithmetic.** The score and weighted-sum computations (QKᵀ and AV) don't involve weights, and cost about 6·n_layer·T·d FLOPs per token in training, for context length T (Kaplan et al., Table 1). It's small when d is much bigger than T, but becomes significant for long contexts.
- **Embeddings.** A lookup costs essentially nothing, so Kaplan et al. use *non-embedding* parameters in the formula.
- **Recomputation.** Runs that use activation checkpointing redo part of the forward pass during backward, spending about 8N per token instead of 6N. Those extra FLOPs aren't counted as "model FLOPs".

It's an estimate, but a good one: in Build Step 1 it reproduces two published compute figures to within 1%.

### 2. Scaling laws

Train many models of different sizes on different amounts of data, plot the final loss on log-log axes, and the points fall on remarkably straight lines. A **scaling law** is the fitted equation of those lines. It says how loss falls as you add parameters, data or compute, as a power law with a floor:

```text
L(N, D) = E + A / N^α + B / D^β
```

E is the **irreducible loss**: the entropy of the text itself, which no model can beat, since language has genuine uncertainty ("the next word is either 'cat' or 'dog' and nothing in the context says which"). The other two terms are the excess loss from having finitely many parameters and finitely many tokens. Each shrinks as a power of its resource, so every 10× of a resource buys a constant *fraction* of improvement, never a constant amount.

Two properties make scaling laws useful:

- **Predictability.** Fit the curve on small runs costing thousands of dollars, and extrapolate to the run costing millions. GPT-4's technical report says OpenAI predicted its final loss from models trained with up to 10,000× less compute, and Llama 3's paper fits its laws on runs from 6 × 10¹⁸ to 10²² FLOPs to choose a 405B-parameter model for a 3.8 × 10²⁵ FLOP budget.
- **Allocation.** Given a budget C, they tell you how to split it between model size N and data D.

Scaling laws are about *pretraining loss*: next-token cross-entropy on held-out text. Downstream abilities (answering questions, writing code) usually improve as loss falls, but less smoothly and less predictably. Some benchmarks look flat and then jump.

### 3. Kaplan versus Chinchilla

**Kaplan et al. (2020)**, at OpenAI, fitted power laws for loss against non-embedding parameters N, dataset size D and compute C, for models up to about 1.5B parameters. Their allocation rule said that as the budget grows, most of it should go into *parameters*: N ∝ C^0.73, with data growing only as C^0.27. In practice: train very large models on relatively little data and stop well before convergence. GPT-3 (175B parameters, 300B tokens, about 1.7 tokens per parameter) and Gopher (280B on 300B, about 1.1) followed that thinking.

**Hoffmann et al. (2022)**, at DeepMind, trained over 400 models from 70M to 16B parameters and estimated the optimal allocation in three independent ways:

1. Fix model sizes, vary training length, and take the lowest loss reached at each compute level.
2. **Iso-FLOP profiles:** fix a compute budget, train models of several sizes with exactly that budget (bigger models see fewer tokens), and find the size with the lowest loss. Repeat for several budgets. This is the experiment you'll run in Build Step 4.
3. Fit the parametric formula L(N, D) above to all runs and minimise it under the constraint 6ND = C.

All three agreed that **N and D should grow in roughly equal proportion**: N ∝ C^0.5 and D ∝ C^0.5 (exponents between 0.46 and 0.54). At Gopher's budget (5.76 × 10²³ FLOPs) that meant a model 4× smaller trained on 4× more data. They tested it by training **Chinchilla**, 70B parameters on 1.4T tokens, with the same compute as the 280B Gopher. Chinchilla beat Gopher on nearly every evaluation and was 4× cheaper to serve.

The practical rule of thumb that came out of it is **about 20 tokens per parameter** for compute-optimal training. Combine it with 6ND = C and you can size a model from a budget:

```text
D = 20·N  and  C = 6·N·D = 120·N²   =>   N = √(C / 120),  D = 20·N
```

Why did the two papers disagree? Hoffmann et al. point to the learning-rate schedule: Kaplan et al. used a fixed schedule length for every run, so runs stopped early were measured before their learning rate had decayed, which made "more data" look less valuable than it is. Later analysis (Pearce and Song, 2024) adds that counting only non-embedding parameters, at small scale, biases the exponent too.

Some caveats about precision:

- The rule's "20" is a *rounded summary* of fits to one data mixture and tokenizer. Approach 3's published constants (E = 1.69, A = 406.4, B = 410.7, α = 0.34, β = 0.28) are rounded, and the optimum is sensitive to them. The paper reports Approach 3's optimum for Gopher's budget as 40B parameters; plugging the rounded constants into the closed form gives 32B (you'll see this in Step 2). Besiroglu et al. (2024) tried to replicate the fit from the paper's own data, found that the published Approach 3 estimates were inconsistent with Approaches 1 and 2, and got a refit consistent with about 20 tokens per parameter.
- Llama 3's own iso-FLOP fits put the compute-optimal model for 3.8 × 10²⁵ FLOPs at 402B parameters on 16.55T tokens: about 41 tokens per parameter, not 20. The ratio depends on data, tokenizer and architecture. Re-fit it for your setting rather than treating 20 as a constant of nature.

### 4. From FLOPs to GPU-hours and money

A budget in FLOPs becomes wall-clock time through the hardware's peak throughput and how much of it you actually use:

```text
GPU-hours = C / (peak FLOP/s per GPU × MFU) / 3600
```

**Model FLOPs utilisation (MFU)** is the fraction of the hardware's peak spent on the model's useful FLOPs (6ND, not counting recomputation). Well-tuned large runs reach roughly 35–55%. Llama 3 405B reports 38–43% MFU in BF16 on H100s. Small models, long sequences, slow interconnects and a lot of data-loading overhead all push MFU down.

Worked example. Llama 3.1 405B: C = 3.8 × 10²⁵ FLOPs. An H100 SXM's dense BF16 peak is 989 TFLOP/s (the 1,979 on the spec sheet assumes structured sparsity, which training doesn't use). At 40% MFU:

```text
3.8e25 / (989e12 × 0.40) / 3600 ≈ 26.7 million H100-hours
```

Meta's model card reports 30.84M GPU-hours for the 405B model. The gap is what you'd expect: real runs include restarts after hardware failures, evaluation and periods of lower utilisation. To turn GPU-hours into money, multiply by your provider's hourly price. Prices vary several-fold between providers and commitment levels, so get a current quote rather than trusting a number from a course.

Another unit you'll see: a **petaFLOP/s-day** is 10¹⁵ FLOP/s sustained for a day, 8.64 × 10¹⁹ FLOPs. GPT-3's paper reports its compute in these: 3,640 PF-days.

### 5. Over-training on purpose: inference changes the optimum

Chinchilla optimises one thing: the lowest loss for a fixed *training* budget. But a deployed model costs about 2·N FLOPs for every token it ever serves. If a model will serve trillions of tokens, a smaller model trained for longer can cost less overall, even if it took more training compute to reach the same loss. Sardana et al. (2024) put this into the scaling-law framework: when expected inference demand is large, the optimal model is smaller and trained on far more than 20 tokens per parameter.

That's what the industry does. Llama 2 7B saw 2T tokens (about 290 per parameter). Llama 3 8B saw 15T tokens (about 1,900 per parameter), and its loss was still improving when training stopped. Small models in the SmolLM and Qwen families are trained on many trillions of tokens for the same reason: you pay for training once and for inference on every request.

> **Infra analogy.** It's the capacity-planning trade-off between a build-time cost and a run-time cost: spending longer in CI to produce a smaller, faster binary pays off if the binary runs on a million machines. **Where it breaks:** a compiler's extra optimisation passes don't change the program's behaviour, only its speed. Over-training a smaller model gives you *a different model*, which may be worse at some things than a bigger one trained less, even at the same average loss.

### 6. Data: quality, repetition and mixture

Scaling laws treat D as a number of tokens, as if every token were equally useful. They aren't, and over the past few years data work has become the largest lever in pretraining.

**Quality.** Web crawls are dominated by boilerplate, spam, machine-generated pages and near-duplicates. Filtering pipelines (language identification, deduplication, heuristic rules, and classifiers trained to recognise "educational" or high-quality text) remove most of a crawl. Hugging Face's FineWeb (Penedo et al., 2024) documents one such pipeline and its ablations, and shows that a filtered subset (FineWeb-Edu) trains better models with fewer tokens. Noise doesn't just waste compute: the model learns to imitate it.

**Repetition.** What if you run out of unique data? Muennighoff et al. (2023) found that up to about 4 epochs over the same data is almost as good as fresh data, with value falling off rapidly beyond that. Our Day 67 run (3.1 epochs) is inside that range.

**Mixture.** A pretraining dataset is a blend of sources: web text, code, maths, books, scientific papers, multilingual text. The proportions are a design decision with real trade-offs: a higher share of code improves code ability, may help reasoning, and takes capacity and tokens away from everything else. Llama 3's final pretraining mix was roughly 50% general knowledge, 25% maths and reasoning, 17% code and 8% multilingual. Teams choose these proportions with small-scale experiments, the same way they choose N and D, and often change them towards the end of training ("annealing" on a small amount of very high-quality data).

> **In production.** You probably won't pretrain a foundation model, but you'll face all three questions when you fine-tune (Month 5) or build retrieval (Week 16): is this data clean, how many passes can I make over it, and what mix of tasks do I train on? The lesson carries over: a small amount of clean, relevant data often beats a large amount of noisy data.

## Build (50 min)

The module is [`labs/week_14/scaling.py`](../../../labs/week_14/scaling.py) and the script is [`labs/week_14/day_069_scaling.py`](../../../labs/week_14/day_069_scaling.py).

```bash
uv run python labs/week_14/day_069_scaling.py
```

Steps 1–3 are instant arithmetic. Step 4 trains six small models; in the reference run on a busy shared machine the whole script took about 10 minutes, almost all of it Step 4. While it runs, work through Steps 1–3 with a calculator.

### Step 1 — 6ND against published runs (10 min)

Write `training_flops(n, d)` and a small table of real runs (parameters and tokens from each paper):

```text
run                params   tokens tok/param  6ND FLOPs  reported
GPT-3 175B           175B    0.30T         2   3.15e+23  3.14e+23
Gopher 280B          280B    0.30T         1   5.04e+23         -
Chinchilla 70B        70B    1.40T        20   5.88e+23         -
Llama 2 7B             7B    2.00T       286   8.40e+22         -
Llama 3 8B             8B   15.00T      1875   7.20e+23         -
Llama 3.1 405B       405B   15.60T        39   3.79e+25  3.80e+25
```

**What just happened?** Where a paper reports its compute (GPT-3's Table D.1; Llama 3's 3.8 × 10²⁵), 6ND is within 1%. Read the tokens-per-parameter column as a history of the field: GPT-3 and Gopher at 1–2 (Kaplan-era: big models, little data), Chinchilla at 20 (compute-optimal), Llama 2 and 3 at hundreds to nearly two thousand (over-trained on purpose for cheap inference). Chinchilla and Gopher used the same budget; 6ND gives 5.88 vs 5.04 × 10²³ because both are rounded, and the paper's own figure for both is 5.76 × 10²³.

### Step 2 — A budget table (10 min)

For budgets from 10¹⁹ to 10²⁵ FLOPs: the 20-tokens-per-parameter size, the parametric-fit optimum from Approach 3's published constants, the loss that fit predicts, and H100-hours at 40% MFU:

```text
 budget C  N (20 tok/p)         D   N (fit)   D (fit) pred. loss  H100-hours @40% MFU
 1.00e+19         0.29B    0.006T     0.23B    0.007T      2.989                    7
 1.00e+21         2.89B    0.058T     1.82B    0.091T      2.335                  702
 1.00e+23        28.87B    0.577T    14.60B    1.142T      2.012               70,217
 5.76e+23        69.28B    1.386T    32.19B    2.982T      1.937              404,449
 1.00e+25       288.68B    5.774T   116.82B   14.267T      1.851            7,021,683
1 petaFLOP/s-day = 8.64e+19 FLOPs; Chinchilla's run = 6,806 PF-days
```

**What just happened?**

- At Gopher's budget (5.76 × 10²³), the 20-tokens rule gives 69B parameters on 1.39T tokens: Chinchilla's actual shape. The fitted constants give 32B, below even the paper's own Approach 3 figure of 40B. That's the sensitivity to rounded constants from Learn §3. The two rules diverge further as budgets grow, which is why Approach 3 "predicts even smaller models" at large scale.
- The predicted loss falls by about 0.65 nats from 10¹⁹ to 10²¹, and only about 0.16 nats from 10²³ to 10²⁵: the power law's diminishing returns. Every 100× of compute buys less. (These losses are in nats per token of DeepMind's tokenizer on their data, so don't compare them with your character-level numbers.)
- 10¹⁹ FLOPs is 7 H100-hours: a 290M-parameter model on 6B tokens is an afternoon on one rented GPU. 10²³ is about 70,000 hours: a cluster of 1,000 GPUs for three days.

### Step 3 — Your own model on the same axes (5 min)

```text
tiny GPT: N=809,856  D=3,072,000  tokens/param=3.8  C=6ND=1.49e+13 FLOPs
Chinchilla rule for that C: N≈352,695, D≈7,053,903
6ND ignores attention's own FLOPs: per token ≈ 6·n_layer·T·d = 196,608 vs 6N = 4,859,136
```

**What just happened?** Your Day 67 run cost 1.5 × 10¹³ FLOPs: about 15 milliseconds of one H100 at peak. (It took 9 minutes on CPU, about 27 GFLOP/s.) At 3.8 tokens per parameter it's Kaplan-shaped: by the 20-tokens rule, the same compute would be better spent on a 350k-parameter model seeing 7M tokens. With a 64-character context, attention's own FLOPs add only 4% to the 6N estimate.

### Step 4 — A miniature iso-FLOP experiment (15 min)

Fix C = 6 × 10¹¹ FLOPs (1/25 of Day 67's run). For each of six model shapes, compute how many tokens that budget buys (D = C / 6N), train for exactly that many (batch 16 × 64 characters, Day 67's warmup-then-cosine learning-rate recipe), and record the final validation loss:

```text
L=1 d= 32  N=   16,896  steps= 5780  tokens=5,918,720  tok/param= 350.3  val=1.920  (407.4s)
L=1 d= 48  N=   34,560  steps= 2826  tokens=2,893,824  tok/param=  83.7  val=1.896  (66.6s)
L=2 d= 64  N=  108,352  steps=  901  tokens=  922,624  tok/param=   8.5  val=2.097  (37.7s)
L=2 d= 96  N=  236,256  steps=  413  tokens=  422,912  tok/param=   1.8  val=2.251  (27.7s)
L=4 d=128  N=  809,856  steps=  121  tokens=  123,904  tok/param=   0.2  val=2.464  (25.6s)
L=6 d=192  N=2,694,336  steps=   36  tokens=   36,864  tok/param=   0.0  val=3.322  (27.2s)
best at this budget: L=1 d=48 (83.7 tokens/param)
```

The plot is saved as `labs/week_14/output/day069_isoflop.png`. (The timings are from a busy machine. The smallest model takes longest despite using the same FLOPs, because 5,780 tiny steps are dominated by per-step overhead rather than arithmetic. That's a small-scale version of low MFU.)

**What just happened?**

- **The curve is U-shaped.** Too big (2.7M parameters, 36 steps) and the model barely leaves its initial loss: 3.32. Too small (17k parameters) and it runs out of capacity even with 5.9M tokens: 1.92. The minimum, 1.896, is a 35k-parameter model. The Day 67 architecture, given this budget, gets 2.46: barely better than the bigram's 2.48. *Bigger is not better at a fixed budget.*
- **The optimum sits at about 84 tokens per parameter, not 20.** Don't read too much into the exact number: the grid is coarse (sizes about 2–3× apart), there's one seed per point, the learning rate wasn't tuned per size, embeddings are a big share of such tiny models, and these are characters, not BPE tokens. What transfers is the *method*: Chinchilla's Approach 2 is exactly this experiment, repeated at several budgets, with a parabola fitted to each U to find its minimum.

### Step 5 — Data quality and mixture (10 min)

Training a GPT for every data experiment would take too long, so this step uses byte-level bigram models (Day 62's counting model over 256 byte values), which train in milliseconds. Every training set has the same size, 150,000 bytes. Quality is measured in bits per byte on clean Shakespeare validation text.

**Noise.** Replace a fraction of the training bytes with random printable characters:

```text
noise in training data -> bits/byte on clean Shakespeare val
    0% noise: 3.901
   10% noise: 3.918
   30% noise: 4.150
   50% noise: 4.536
```

**Mixture.** Replace a share of the Shakespeare with Python source code from this course's own `labs/` folder (65 files), and evaluate on both Shakespeare and held-out code:

```text
code corpus: 65 Python files from labs/ -> train 205,754 bytes, val 49,995 bytes
code share of training mix -> bits/byte on Shakespeare val | on code val
    0% code: 3.901 | 6.925
   10% code: 3.870 | 4.985
   25% code: 3.900 | 4.649
   50% code: 4.014 | 4.407
   75% code: 4.216 | 4.278
  100% code: 4.811 | 4.179
```

(Your code numbers will differ slightly if the `labs/` folder has changed since the reference run.)

**What just happened?**

- **Noise hurts, and non-linearly.** 10% noise costs almost nothing (+0.02 bits/byte); 50% costs 0.64. The model spends probability on patterns that don't exist in clean text. In a real LLM, "noise" is spam, boilerplate and garbled text, and the model learns to produce it.
- **A little of a new domain buys a lot.** Swapping in just 10% code cuts the loss on code from 6.93 to 4.99 bits per byte, most of the total gain available, while Shakespeare is unaffected (3.87–3.90 is within noise of 3.90 up to 25% code). Beyond that, the two domains compete: at 50% code, Shakespeare is clearly worse. A mixture is a trade-off curve, and you choose a point on it based on what you need the model to do.
- **Caveat:** a bigram model has very little capacity, so domains compete for it more than they would in a large model. The *shape* of the trade-off is general; the exact numbers aren't.

## Reflect (15 min)

### Check your understanding

1. Explain where each part of "6" in 6·N·D comes from.
2. Estimate the training compute for a 13B-parameter model trained on 2T tokens, and the H100-hours at 40% MFU.
3. You have 10²² FLOPs. What model size and token count does the 20-tokens-per-parameter rule suggest?
4. What's the main difference between Kaplan's and Chinchilla's recommendations, and what did Chinchilla do to test theirs?
5. Why are Llama 3 8B and similar small models trained on hundreds or thousands of tokens per parameter?
6. In your iso-FLOP experiment, why did the largest model do so badly?
7. Your company has 50B tokens of internal text and wants to train a model from scratch. Roughly how big a model could you train compute-optimally without repeating data much, and what does Muennighoff et al. suggest about repeating it?
8. What does MFU measure, and why is it lower for small models?

<details>
<summary>Answers</summary>

1. 2N per token for the forward pass (one multiply-add per weight); 4N for the backward pass (gradients with respect to both inputs and weights, each about the cost of the forward).
2. C = 6 × 13e9 × 2e12 = 1.56 × 10²³ FLOPs. At 989e12 × 0.4 FLOP/s per GPU: 1.56e23 / 3.956e14 ≈ 3.94 × 10⁸ s ≈ 110,000 H100-hours.
3. N = √(10²² / 120) ≈ 9.1B parameters, D = 20N ≈ 183B tokens.
4. Kaplan: put most extra compute into parameters (N ∝ C^0.73), training big models on relatively little data. Chinchilla: grow N and D equally (about 20 tokens per parameter). They trained Chinchilla (70B, 1.4T tokens) with Gopher's compute budget and it outperformed the 280B Gopher.
5. Because inference cost scales with parameters (2N FLOPs per token served). A smaller model trained much longer reaches a given quality with much cheaper serving, and for a widely used model, serving dominates the lifetime cost.
6. With the budget fixed, it could afford only 36 steps (36,864 tokens), not enough to move far from its initialisation. Its parameters were wasted for lack of data.
7. At 20 tokens per parameter, 50B tokens supports about a 2.5B-parameter model in one pass (C ≈ 6 × 2.5e9 × 50e9 = 7.5 × 10²⁰ FLOPs). Muennighoff et al. found up to about 4 epochs is nearly as good as fresh data, so you could stretch to about 200B tokens (and a model of about 10B at 20 tokens per parameter) before repetition really hurts. In practice you'd start from an open-weight model instead (Day 78).
8. The fraction of the hardware's peak FLOP/s spent on the model's useful FLOPs. Small models do little arithmetic per step relative to fixed overheads (kernel launches, memory movement, data loading, communication), so a larger share of time isn't spent on matrix multiplication.

</details>

### Journal prompt

Your manager asks: "Should we train our own LLM?" Write a one-page memo with a back-of-envelope estimate for a 7B model trained compute-optimally and an over-trained version at 1T tokens: FLOPs, H100-hours at 40% MFU, the data you'd need, and three costs that aren't in the FLOP count. End with your recommendation. (Day 78's decision framework will revisit this.)

### Study with NotebookLM

Add to your **Week 14** notebook: this session file; Kaplan et al., [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361); Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556); and Sardana et al., [Beyond Chinchilla-Optimal](https://arxiv.org/abs/2401.00448).

Prompts:

- "Compare the three approaches in the Chinchilla paper for estimating the compute-optimal model size. What does each assume, and how much do their answers differ?"
- "According to Kaplan et al., what happens to sample efficiency as models get larger? How does that square with Chinchilla's conclusion?"
- "Give me five training-budget scenarios with a FLOP budget and an expected inference volume, and ask me to recommend a model size and token count for each. Then critique my answers using Sardana et al."

## Stretch goals (optional)

1. **A second iso-FLOP budget.** Repeat Step 4 at C = 2.4 × 10¹² (4× more). Does the optimal model size grow? By roughly how much, compared with Chinchilla's N ∝ C^0.5?
2. **Fit the curve.** Fit a parabola to validation loss against log(N) for your iso-FLOP points (`numpy.polyfit`, degree 2) and compute the vertex: your estimate of the optimal N for that budget.
3. **Deduplication.** Duplicate 30% of the Shakespeare training bytes (repeat chunks) at a fixed budget, and compare with the noise experiment. Is duplicated data as harmful as noise?

## Further reading

- Kaplan et al., [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (2020).
- Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (2022), the Chinchilla paper.
- Besiroglu et al., [Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102) (2024).
- Pearce and Song, [Reconciling Kaplan and Chinchilla Scaling Laws](https://arxiv.org/abs/2406.12907) (2024).
- Sardana et al., [Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](https://arxiv.org/abs/2401.00448) (2024).
- Muennighoff et al., [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) (2023).
- Penedo et al., [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557) (2024).
- Llama Team, AI @ Meta, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024), Sections 3.1 (data mix) and 3.2.1 (scaling laws).
- Chowdhery et al., [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311) (2022), Appendix B for how MFU is computed.

## New terms

FLOPs (floating-point operations), FLOP/s, training compute (C ≈ 6ND), inference compute (2N per token), activation checkpointing, scaling law, power law, irreducible loss, compute-optimal, Chinchilla scaling, tokens per parameter, iso-FLOP profile, parametric loss fit, model FLOPs utilisation (MFU), petaFLOP/s-day, GPU-hours, over-training, data quality filtering, deduplication, data repetition (epochs), data mixture, annealing (on high-quality data)
