# Day 68 — Decoding strategies: greedy, temperature, top-k, top-p

> **Month 4 · Week 14 · Session 68 of 120** · ~2 hours
> **Prerequisites:** Day 67 (your trained tiny GPT and its checkpoint), Day 62 (softmax, sampling from a distribution), Day 9 (probability distributions)
> **You will leave with:** a tested `sampling.py` implementing greedy decoding, temperature, top-k and top-p (nucleus) filtering, and a measured comparison of the quality and diversity they produce from your own model.

## Learning objectives

- **Explain** why the decoding rule is a separate choice from the model, and why the most likely sequence is often not the best text.
- **Implement** temperature scaling, top-k and top-p filtering on a batch of logits, including the edge cases, and **test** them against hand-computed answers.
- **Measure** how each strategy changes a next-token distribution's entropy and how many tokens it leaves in play.
- **Compare** strategies on generated text using a quality proxy and a diversity metric, and recognise greedy decoding's repetition loops.
- **Choose** sensible decoding settings for a task, and know which defaults Hugging Face Transformers and hosted APIs apply.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions on softmax, sampling and entropy |
| 0:10–0:50 | Learn | Search vs sampling; greedy and beam; temperature; top-k; top-p; min-p and penalties; defaults; determinism |
| 0:50–1:45 | Build | Write and test `sampling.py`; dissect two distributions; compare six strategies on generated text |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Logits are `[2.0, 1.0, 0.0]`. Compute the softmax probabilities (to two decimal places).
2. What is the entropy, in nats, of a uniform distribution over 65 characters? Of a distribution that puts all its mass on one character?
3. On Day 67 you sampled at temperature 0.8. Was that sharper or flatter than the model's own distribution?
4. What does `torch.multinomial(probs, 1, generator=g)` do, and why pass a generator?

<details>
<summary>Answers</summary>

1. e² = 7.39, e¹ = 2.72, e⁰ = 1, summing to 11.11, so about `[0.67, 0.24, 0.09]`.
2. ln 65 ≈ 4.17 nats for uniform; 0 for a one-hot distribution.
3. Sharper. Dividing logits by 0.8 multiplies the gaps between them by 1.25, which pushes probability toward the most likely characters.
4. It draws one index with probability proportional to `probs`. Passing a seeded `torch.Generator` makes the draw reproducible without touching the global random state.

</details>

## Learn (40 min)

### 1. The model gives a distribution; decoding picks a token

At every step your GPT produces a vector of logits: a full probability distribution over the next token. The model's job ends there. Turning that distribution into actual text is the job of the **decoding strategy**, and it's a separate design choice. The same weights can produce a deterministic, repetitive answer or a varied, creative one, depending only on how you pick tokens. Every inference server (Hugging Face `generate`, vLLM, llama.cpp, hosted APIs) exposes the strategy as request parameters: `temperature`, `top_k`, `top_p`, and others.

There are two families:

- **Search** tries to find a high-probability *sequence*: greedy decoding and beam search.
- **Sampling** draws each token at random from a (possibly reshaped) distribution: plain sampling, temperature, top-k, top-p, min-p.

### 2. Greedy decoding and beam search

**Greedy decoding** picks the single most likely token at every step: `argmax(logits)`. It's deterministic and cheap, and it's the default in Hugging Face Transformers (`do_sample=False`).

For open-ended text it has a famous failure: **degenerate repetition**. Once the model has produced "the soul so", the most likely continuation may be a phrase it has already used, and because the context now contains that phrase, repeating it becomes even more likely. The text falls into a loop. Holtzman et al. (2019) documented this in *The Curious Case of Neural Text Degeneration*. It's not a bug in your model: maximising probability one step at a time steers into the bland, high-probability core of the distribution, and human text doesn't live there. People don't choose the most predictable word every time.

**Beam search** keeps the `b` most probable partial sequences (the "beam") at each step instead of one, extends each with every possible token, and keeps the best `b` of the results. It finds sequences with higher total probability than greedy does. That's what you want for tasks with one right answer and little room for creativity, like machine translation, which is where it was standard. For open-ended generation it makes degeneration *worse*, since it's an even better maximiser of probability. Modern chat models rarely use it.

Greedy is still the right choice when there's one correct answer and you want reproducibility: extracting a field, classification by generation, short factual answers, and many evaluation harnesses.

### 3. Temperature

**Temperature** T rescales the logits before the softmax: `p_i = softmax(z / T)_i`.

- T = 1 leaves the model's distribution unchanged.
- T < 1 *sharpens* it: gaps between logits grow, likely tokens get likelier. As T → 0, all the mass goes to the argmax: greedy.
- T > 1 *flattens* it: as T → ∞, every token becomes equally likely.

Temperature changes the shape but keeps the ranking: no token is ever removed, so even at T = 0.5 a token with probability 10⁻⁶ can still occasionally be drawn. Over hundreds of steps, those rare draws add up, and one bad token can derail the rest of the text. That's the motivation for truncation.

The name comes from statistical physics: the Boltzmann distribution `p ∝ exp(−E / kT)`, where higher temperature means more disorder. Entropy, the measure of disorder, rises with T.

### 4. Top-k sampling

**Top-k** keeps only the k most likely tokens, sets every other logit to −∞ (probability 0), renormalises and samples (Fan et al., 2018). With k = 1 it's greedy. With k = V it does nothing.

Its weakness is that k is fixed, whatever the distribution looks like. After "Glouces" a character model is nearly certain the next character is `t`, and keeping the top 10 lets in nine bad options. At the start of a new word, dozens of characters are reasonable, and keeping 10 cuts off good ones. The right number of candidates depends on context.

### 5. Top-p (nucleus) sampling

**Top-p**, or **nucleus sampling** (Holtzman et al., 2019), adapts the cut-off to the distribution's shape. Sort the tokens by probability, and keep the smallest set whose cumulative probability reaches p (say 0.9). When the model is confident, that's one or two tokens. When it's uncertain, it's dozens.

The implementation has one subtle line. Sort descending, compute the cumulative sum, and remove a token if the tokens *before* it already reach p:

```python
sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=True)
probs = torch.softmax(sorted_logits, dim=-1)
remove_sorted = (probs.cumsum(-1) - probs) >= p          # mass *before* this token
remove = remove_sorted.scatter(-1, sorted_idx, remove_sorted)   # undo the sort
logits = logits.masked_fill(remove, float("-inf"))
```

Subtracting the token's own probability is the "shift right by one". It guarantees that the token which *crosses* p is kept, and the top token is always kept (nothing comes before it). Get this wrong and either you keep one token too few or, at small p, you remove everything and the softmax returns `nan`. `scatter` maps the decision from sorted order back to vocabulary order. Forgetting that step applies the mask to the wrong tokens, which is why the tests include a case with unsorted logits.

Worked example with probabilities `[0.5, 0.2, 0.15, 0.1, 0.05]` (already sorted). The mass before each token is `[0, 0.5, 0.7, 0.85, 0.95]`. With p = 0.6, tokens with mass-before ≥ 0.6 are removed, leaving the first two (0.5 + 0.2 = 0.7 ≥ 0.6). With p = 0.5, only the first survives, because 0.5 alone reaches p.

### 6. Combining them, and a few more knobs

The filters compose. Hugging Face's `generate` (version 5 in this course) applies them in this order when `do_sample=True`: temperature, then top-k, then top-p, then min-p. Our `sample_next_token` uses the same order. Order matters: temperature before top-p changes *which* tokens fall inside the nucleus, because it changes the probabilities that get summed.

Other knobs you'll meet:

- **min-p** (Nguyen et al., 2024): keep tokens whose probability is at least `min_p × p_max`. Like top-p it adapts to confidence, but it scales with the top token's probability rather than a cumulative sum, and it behaves better at high temperatures.
- **Repetition penalty** (Hugging Face) divides positive logits of tokens that have already appeared (and multiplies negative ones) by a factor such as 1.1. **Frequency and presence penalties** (OpenAI-style APIs) subtract an amount proportional to how often a token has appeared, or a flat amount if it has appeared at all. All three fight repetition loops directly, at the risk of penalising legitimately repeated words like names.
- **Stop sequences and `max_new_tokens`** bound the output. Always set a maximum in production. A model that never emits its end-of-sequence token will otherwise generate until the context is full.

Defaults to know. Hugging Face Transformers: `do_sample=False` (greedy) unless the model's `generation_config.json` says otherwise; when sampling, `temperature=1.0`, `top_k=50`, `top_p=1.0`. Many instruct models ship a `generation_config.json` that turns sampling on with their recommended settings, so `model.generate()` on two different models can behave differently with identical code. Day 71 looks at one. Hosted chat APIs default to sampling with temperature around 1.

### 7. Determinism and reproducibility

With a seeded generator, sampling on your CPU is reproducible: same seed, same text. In production that guarantee is weaker than you'd expect. Even at temperature 0, many hosted APIs don't promise bit-identical outputs. Floating-point addition isn't associative, and the order of operations inside GPU kernels can depend on how many requests are batched together. A tiny difference in one logit can flip an argmax between two near-tied tokens, and the texts diverge from there. If your system needs reproducibility (tests, audits, evaluations), record the full request (model version, parameters, seed), run evaluations several times and report the spread, and don't assume that temperature 0 means deterministic.

> **Infra analogy.** Decoding settings are like load-balancer policies over the same backend pool: round-robin, least-connections and weighted-random all use the same servers but produce different traffic patterns. Greedy is "always the least-loaded server", which can starve the rest and create hot spots, much as greedy text falls into loops. **Where it breaks:** a load balancer's choices are independent. Each token choice becomes part of the input for every later choice, so one early unusual pick changes everything that follows.

### 8. Measuring quality and diversity

There's no single score for "good text", so we measure two properties that pull against each other:

- **Quality proxy:** the fraction of generated words that appear anywhere in the training text (the "real-word rate"). It's crude, because it ignores grammar and meaning, but it catches gibberish.
- **Diversity:** **distinct-n** (Li et al., 2016), the number of *unique* n-grams divided by the total number of n-grams. We use character 4-grams. Repetitive text scores low.

Real systems use richer measures: human preference ratings, task success rates, MAUVE (which compares the distribution of generated text with human text), or an LLM judge (Day 79). The trade-off you'll see today, where more randomness means more diversity but less coherence, shows up in all of them.

> **In production.** Pick settings per task, not per model. Typical starting points: temperature 0 (greedy) for extraction, classification and tool calls where output must parse; temperature 0.2–0.7 with top-p 0.9–0.95 for factual question answering and code; temperature 0.7–1.0 for brainstorming and creative writing. Then *evaluate*: run your evaluation set at two or three settings and keep the one that scores best, because the model provider's recommended defaults were tuned on someone else's tasks.

## Build (55 min)

The module is [`labs/week_14/sampling.py`](../../../labs/week_14/sampling.py), the script is [`labs/week_14/day_068_decoding.py`](../../../labs/week_14/day_068_decoding.py), and the tests are in [`labs/week_14/test_week14.py`](../../../labs/week_14/test_week14.py).

```bash
uv run python labs/week_14/day_068_decoding.py
```

It loads Day 67's checkpoint (and trains it first if it's missing) and takes a minute or two, most of it spent generating 18 samples of 400 characters without a KV cache (Day 73 fixes that).

### Step 1 — Write `sampling.py` and its tests (20 min)

Every function takes logits of shape (B, V) for the next token. Write:

1. `apply_temperature(logits, t)`: divide; raise `ValueError` for t ≤ 0 (greedy is a separate path).
2. `top_k_filter(logits, k)`: find the k-th largest value per row with `torch.topk(...).values[..., -1:]`, and set everything below it to −∞.
3. `top_p_filter(logits, p)`: the five lines from Learn §5.
4. `greedy(logits)` and `sample_next_token(logits, temperature, top_k, top_p, generator)`, where temperature 0 means greedy, and otherwise temperature → top-k → top-p → softmax → `torch.multinomial`.
5. `entropy(logits)` in nats, treating −∞ logits as contributing zero (`0 · log 0 = 0`; computing it naively gives `nan`).
6. `distinct_n(tokens, n)`.

Then wire `sample_next_token` into `GPT.generate` so it accepts `top_k`, `top_p` and `generator`.

Test with a distribution you can compute by hand, `LOGITS = log([0.5, 0.2, 0.15, 0.1, 0.05])`:

- greedy returns index 0;
- top-k with k = 2 keeps exactly indices 0 and 1;
- top-p keeps 1, 2, 2, 3 and 5 tokens for p = 0.5, 0.6, 0.69, 0.71 and 1.0 (work these out from Learn §5 before you run them);
- shuffle the logits and check that top-p with p = 0.65 still keeps the tokens with probabilities 0.5 and 0.2, wherever they ended up;
- entropy rises with temperature and stays below ln 5;
- 20,000 draws at T = 1 reproduce the probabilities to within 0.01;
- top-k sampling never draws a filtered token.

```bash
uv run pytest labs/week_14/test_week14.py -q -k "greedy or top or temperature or sampling or distinct"
```

```text
.............                                                            [100%]
13 passed, 11 deselected
```

### Step 2 — A confident distribution (5 min)

The script feeds the model "KING RICHARD:\nWhat says my lord of Glouces" and prints the top five next characters:

```text
prompt ends with 'd of Glouces'; top 5 next characters:
  't'    0.850
  ' '    0.076
  ','    0.020
  's'    0.020
  '!'    0.009
entropy at T=1: 0.694 nats
```

**What just happened?** The model is confident: `t` (completing "Gloucest...") gets 85%. An entropy of 0.69 nats is a perplexity of about 2. Here, top-k with k = 10 would keep nine characters that are mostly wrong, while top-p with p = 0.9 keeps `t` and the space (0.85 + 0.076 ≥ 0.9). Plain sampling at T = 1 picks something other than `t` 15% of the time.

### Step 3 — An uncertain distribution (10 min)

Now the prompt ends with "Gloucester? ", the start of a new word, where many characters are plausible:

```text
after 'Gloucester? ' (start of a new word) the distribution is much flatter:
setting             entropy  tokens kept  p(top)
T=0.5                 2.287           65   0.405
T=1.0                 3.333           65   0.147
T=1.5                 3.647           65   0.086
top-k=5               1.542            5   0.352
top-p=0.9             3.023           27   0.162
```

**What just happened?**

- At T = 1 the entropy is 3.33 nats (perplexity about 28): the model is hedging between many first letters, and the most likely gets only 15%.
- Temperature reshapes without removing: all 65 characters stay possible at every T. Halving T raises the top character from 15% to 41%.
- **Top-p = 0.9 keeps 27 characters here, but only 2 after "Glouces".** That adaptivity is the whole point of nucleus sampling. Top-k = 5 keeps 5 in both places: too many in Step 2, too few here (it cuts the entropy from 3.33 to 1.54, throwing away a lot of plausible word starts).

### Step 4 — Six strategies, measured (15 min)

The script generates 400 characters after "ROMEO:\n" with each strategy and three seeds, and averages the two metrics from Learn §8:

```text
strategy           real words distinct-4
greedy                  99.0%      0.184
T=0.5                   91.5%      0.762
T=1.0                   79.9%      0.923
T=1.5                   43.4%      0.990
T=1.0, top-k=10         83.3%      0.905
T=1.0, top-p=0.9        92.9%      0.895
```

And samples (first 220 characters of seed 0):

```text
--- greedy ---
The shall be so so the sound of the should be the
should be the soul so so soul to the shall be
That the shall be the soul so so soul
To the soul shall be the soul so souls of the
should be the soul so so so so souls the

--- T=0.5 ---
Thou makes the self of Here executy in the stree
Thoughty hath were my struch one in the good
For that of the warms and the darter:
And smill the speak of the can oise to the thee and the
Whose that a man that his fill b

--- T=1.5 ---
Tybremhmed has! Tlee, ouch meansolvaid Igels eagMy
of woy his twere: chath Doic OF All:Bears,
Plast, though reity we alcosendart, trunk-days thy!
Hope, yet for 'f Iile votty.
Fescon'ts uzper-up f.Sevant, pradithi
Evily m

--- T=1.0, top-p=0.9 ---
Thou more it whose fillowell.

ANGELO:
I the earters you, how thereforest, this being such one
Bosome at of portice we and send did to lead.

DUKE VINCENTIO:
What's I seek, the head brother from me.

QUEEN ELIZABETH:
Alas,
```

**What just happened?**

- **Greedy** has the best real-word rate (99%) and terrible diversity (0.18): it found a loop ("the soul so so soul") and stayed in it. This is Holtzman et al.'s degeneration, in a 0.8M-parameter model. The real-word metric alone would rank it first, which is why you need two metrics.
- **Temperature** trades one metric for the other smoothly: from T = 0.5 to 1.5 the real-word rate falls from 92% to 43%, while diversity rises from 0.76 to 0.99. At T = 1.5 the rare, wrong characters that temperature never removes take over ("Tybremhmed", "eagMy").
- **Top-p 0.9 at T = 1** reaches a higher real-word rate (92.9%) than T = 0.5 *and* much higher diversity (0.895 vs 0.762). By cutting off the unreliable tail only where the model is confident, it avoids both failure modes. Its sample also shows the most structure: four speaker turns with real character names (ANGELO, DUKE VINCENTIO, QUEEN ELIZABETH).
- Top-k 10 helps less than top-p (83.3%): ten candidates is too many after "Glouces".

These are averages over three 400-character samples, so differences of a couple of percentage points are noise. Rerun with `SEEDS = 10` if you want tighter numbers. The *ordering* (greedy loops; high temperature degrades; top-p gives the best balance) is robust and matches the literature.

### Step 5 — Explore (5 min)

Try in a Python shell:

```python
from labs.week_14.train import train_or_load
import torch
model, vocab = train_or_load()
start = torch.tensor([vocab.encode("ROMEO:\n")])
for p in (0.5, 0.7, 0.95):
    out = model.generate(start, 200, temperature=1.0, top_p=p, generator=torch.Generator().manual_seed(0))
    print(p, repr(vocab.decode(out[0].tolist()))[:120])
```

Then combine a high temperature with top-p (`temperature=1.5, top_p=0.8`). Does the truncation rescue the T = 1.5 text? Why might it only partly do so? (Hint: Learn §6, on the order of operations.)

## Reflect (15 min)

### Check your understanding

1. Why does greedy decoding often produce repetitive text, even from a good model?
2. When is beam search a good choice, and why is it a poor one for chat or story generation?
3. What does temperature do to the *ranking* of tokens? What does it do to entropy?
4. Give a situation where top-k = 40 keeps too many tokens and one where it keeps too few.
5. Probabilities (sorted) are `[0.4, 0.3, 0.2, 0.1]`. Which tokens does top-p keep for p = 0.4, 0.5 and 0.95?
6. Why does the top-p implementation subtract each token's own probability from the cumulative sum?
7. A colleague sets `temperature=0` in their API calls and assumes their test suite is now deterministic. What would you tell them?
8. You're building a tool that extracts invoice numbers from emails with an LLM. Which decoding settings would you start with, and why?

<details>
<summary>Answers</summary>

1. It always takes the single most likely next token. Phrases it has already produced make themselves more likely in the context, so it falls into high-probability loops. Human text isn't made of the most probable word at each step, so maximising probability locally produces bland, repetitive text.
2. When there's essentially one correct output and fidelity matters more than variety: translation, some summarisation, speech recognition. For open-ended generation it maximises sequence probability even harder than greedy, which makes the output generic and repetitive.
3. It preserves the ranking (dividing by a positive constant doesn't reorder logits). Lower temperature lowers entropy (sharper), higher temperature raises it (flatter).
4. Too many: the model is nearly certain (completing "Glouces"), and 39 of the 40 are wrong. Too few: an open choice like the first word of a story or a noun in a list, where hundreds of tokens are reasonable.
5. Mass before each token is `[0, 0.4, 0.7, 0.9]`. p = 0.4: keep only the first (0.4 reaches p). p = 0.5: keep the first two. p = 0.95: keep all four (the fourth token's mass-before is 0.9 < 0.95).
6. To keep the token that *crosses* p. Using the cumulative sum including the token itself would remove the crossing token and could leave fewer tokens than needed, or none.
7. That's not guaranteed. Hosted inference can give different results for the same request because floating-point results depend on batching and kernel choices, and a tiny logit change can flip a near-tie. Pin the model version, record all parameters, and make the tests tolerant (check properties of the output, or run several times), or mock the model in unit tests.
8. Greedy (temperature 0), a small `max_new_tokens`, and a stop sequence or structured-output constraint. There's one correct answer, creativity is a liability, and the output must parse.

</details>

### Journal prompt

You run an internal assistant that answers questions about your company's runbooks. Users complain that answers are sometimes "creative" about command flags. Write down which decoding settings you'd change, which you'd leave alone, and how you would check that the change helped without making answers worse in another way.

### Study with NotebookLM

Add to your **Week 14** notebook: this session file; Holtzman et al., [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751); Fan et al., [Hierarchical Neural Story Generation](https://arxiv.org/abs/1805.04833); and Hugging Face's [text generation strategies guide](https://huggingface.co/docs/transformers/generation_strategies).

Prompts:

- "Using the Holtzman paper, explain why maximisation-based decoding leads to repetition, and how nucleus sampling addresses the 'unreliable tail'."
- "Make a table of the decoding parameters in the Hugging Face guide, with what each does and a sensible value for (a) code completion and (b) brainstorming."
- "Quiz me: give me five next-token distributions and a top-k or top-p setting, and ask me which tokens survive."

## Stretch goals (optional)

1. **min-p.** Implement `min_p_filter(logits, min_p)` (keep tokens with probability ≥ `min_p × max probability`), add a test, and add "T=1.0, min-p=0.1" to the comparison table.
2. **Repetition penalty.** Implement Hugging Face's repetition penalty (divide positive logits of seen tokens by θ, multiply negative ones by θ). Does θ = 1.2 fix greedy decoding's loop? What does it do to the real-word rate?
3. **Beam search.** Implement beam search with width 4 for 100 characters. Compare the total log-probability of its output with greedy's, and read the text. Is higher probability better text?

## Further reading

- Holtzman et al., [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) (2019), the nucleus sampling paper.
- Fan et al., [Hierarchical Neural Story Generation](https://arxiv.org/abs/1805.04833) (2018), the top-k sampling paper.
- Nguyen et al., [Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs](https://arxiv.org/abs/2407.01082) (2024).
- Li et al., [A Diversity-Promoting Objective Function for Neural Conversation Models](https://arxiv.org/abs/1510.03055) (2016), which introduced distinct-n.
- Hugging Face, [Generation strategies](https://huggingface.co/docs/transformers/generation_strategies) and the [`GenerationConfig` reference](https://huggingface.co/docs/transformers/main_classes/text_generation).
- Thinking Machines Lab, [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (2025).

## New terms

decoding strategy, greedy decoding, beam search, degenerate repetition, sampling, temperature, top-k sampling, top-p (nucleus) sampling, nucleus, min-p sampling, repetition penalty, frequency penalty, presence penalty, stop sequence, `max_new_tokens`, `generation_config.json`, `do_sample`, distinct-n, real-word rate, MAUVE
