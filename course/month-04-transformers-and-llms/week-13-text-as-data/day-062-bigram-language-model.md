# Day 62 — Language modeling as next-token prediction; a bigram model; cross-entropy and perplexity

> **Month 4 · Week 13 · Session 62 of 120** · ~2 hours
> **Prerequisites:** Day 61 (tokenizers and token IDs), Day 10 (log loss and maximum likelihood), Day 24 (the PyTorch training loop)
> **You will leave with:** a bigram language model built two ways (by counting and as a PyTorch module) that agree with each other, and the ability to compute and interpret cross-entropy, perplexity and bits per byte for any language model.

## Learning objectives

- **Explain** how the chain rule of probability turns "model the probability of text" into "predict the next token", and why that makes language modeling self-supervised.
- **Build** a bigram model by counting, with Laplace smoothing, and as an `nn.Module` trained with cross-entropy; show that both reach the same answer.
- **Compute** cross-entropy and perplexity from a model's probabilities, and interpret perplexity as an effective branching factor.
- **Compare** models with different tokenizers fairly, using bits per byte instead of per-token perplexity.
- **Sample** text from a language model, one token at a time.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 61 |
| 0:10–0:50 | Learn | The chain rule; n-gram models; maximum likelihood by counting; cross-entropy; perplexity; bits per byte; why neural models |
| 0:50–1:45 | Build | Count bigram, neural bigram, loss curve, sampling, char vs BPE comparison |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Your BPE tokenizer learned the merges `(" ", "t")` then `("h", "e")` then `(" t", "he")`. How many tokens does `" the"` become?
2. Why can byte-level BPE encode an emoji it never saw during training?
3. Two tokenizers encode the same 10 KB document as 2,500 and 3,300 tokens. Which one gives you more document per context window, and by roughly how much?
4. What goes wrong if you serve a model with a different tokenizer from the one it was trained with?

<details>
<summary>Answers</summary>

1. One. Bytes `" " t h e` → `" t" h e` → `" t" "he"` → `" the"`.
2. UTF-8 turns it into four bytes, and all 256 byte values are in the base vocabulary. Worst case, it costs one token per byte.
3. The 2,500-token tokenizer: 3,300 / 2,500 = 1.32, so about 32% more text fits.
4. Each ID indexes a different embedding row than in training, so the model gets meaningless input. Nothing errors; the outputs are just wrong.

</details>

## Learn (40 min)

### 1. A language model assigns probabilities to text

A **language model (LM)** is a probability distribution over sequences of tokens. Give it `x_1, x_2, …, x_T` and it tells you how probable that sequence is. That sounds abstract, but the **chain rule of probability** turns it into something concrete. Any joint probability can be factored into a product of conditionals:

```
P(x_1, x_2, ..., x_T) = P(x_1) · P(x_2 | x_1) · P(x_3 | x_1, x_2) · ... · P(x_T | x_1, ..., x_{T-1})
```

In words: the probability of a whole text is the probability of the first token, times the probability of the second given the first, and so on. This is exact, not an approximation. So if you can build a model that answers one question well, "given everything so far, what is the probability distribution of the **next token**?", you have a full language model.

Next-token prediction is just **multi-class classification**: the input is the context so far, the classes are the vocabulary entries (65 characters today, 49,152 tokens for SmolLM2, about 128k for Llama 3), and the label is the token that actually came next. You know how to train a classifier.

The labels come free. Every position in every document is a training example: the input is the text up to that point, the label is the next token. No human labelling is needed. Learning from labels that the data itself provides is called **self-supervised learning**, and it is why language models can train on trillions of tokens.

> **Infra analogy.** Think of shell autocomplete trained on your history file. Given `kubectl get`, it predicts `pods` because that's what usually came next. **Where it breaks:** autocomplete stores and looks up history. A language model must *generalise*: assign sensible probabilities to contexts it has never seen, which is the whole point of the neural models you'll build this month.

### 2. Generation is repeated prediction

Once you have `P(next | context)`, you can generate text **autoregressively**: predict a distribution, choose a token from it, append it to the context, and repeat. Every chatbot answer you have ever read was produced this way, one token at a time. How you *choose* from the distribution (always the top token, or sample it, with what temperature) is Day 68's topic. Today we sample in proportion to the probabilities.

### 3. n-gram models and the Markov assumption

Conditioning on the *entire* history is hard. Classical language models made a simplifying **Markov assumption**: only the last `n − 1` tokens matter.

- **Unigram** (n = 1): `P(x_t)`. Ignore context entirely.
- **Bigram** (n = 2): `P(x_t | x_{t−1})`. Only the previous token matters.
- **Trigram** (n = 3): `P(x_t | x_{t−2}, x_{t−1})`.

These **n-gram models** were the state of the art in speech recognition and machine translation for decades. A bigram model over a vocabulary of size V is just a V × V table: row `a` holds the distribution over what comes after `a`.

### 4. Maximum likelihood by counting

How do you fill in the table? On Day 10 you met **maximum likelihood estimation (MLE)**: choose the parameters that make the training data most probable. For a bigram model the MLE has a closed form. Count how often each pair occurs, then normalise each row:

```
P(b | a) = count(a, b) / count(a, ·)
```

In words: of all the times `a` appeared, what fraction were followed by `b`? In the training split of tiny Shakespeare, `q` appears 563 times and is followed by `u` all 563 times, so the MLE says `P(u | q) = 1.0`.

The catch is **sparsity**. Most pairs never occur in training. In tiny Shakespeare, 2,845 of the 4,225 possible character pairs (67%) never appear. Pure MLE gives them probability 0. If one shows up in validation text, the probability of that text is 0, and its log is −∞: the loss is infinite. **Smoothing** fixes this by reserving some probability for unseen events. The simplest is **Laplace (add-one) smoothing**: add 1 to every count before normalising. It's crude (it takes a lot of mass from frequent pairs: `P(u | q)` becomes (563 + 1) / (563 + 65) ≈ 0.90), but it guarantees a finite loss. Better schemes (Kneser–Ney) powered n-gram systems for years.

The deeper problem is that n-gram tables explode. A 5-gram table over a 50k vocabulary has 50,000⁵ ≈ 3 × 10²³ cells. Almost all are empty, and the model can't share knowledge between similar contexts: seeing "the pod was evicted" teaches it nothing about "the container was evicted". Bengio et al. (2003) proposed the fix that leads directly to GPT: represent tokens as learned vectors (embeddings) and compute the next-token distribution with a neural network, so similar contexts get similar predictions.

### 5. The same model as a neural network

A bigram model can be written as a neural network with exactly one layer: an embedding table of shape V × V. Row `a` holds **logits** (unnormalised scores) for the next token, and a **softmax** turns them into probabilities:

```
logits = W[a]                          # a row of V numbers
P(b | a) = exp(logits[b]) / sum_j exp(logits[j])
```

Train it with gradient descent on the loss below and it converges to the same probabilities as counting, because both are maximising the same likelihood. The neural version is slower and gives the same answer. So why bother? Because the *loss, training loop, batching and sampling code* stay identical when you replace the one-layer table with a 6-layer transformer on Day 66. Only the model changes.

### 6. Cross-entropy: the loss of every language model

For each position, the model gives some probability `p_t` to the token that actually came next. The loss is the **negative log-likelihood (NLL)**, averaged over all positions:

```
loss = -(1/N) · sum_t log P_model(x_t | context_t)
```

In words: on average, how surprised was the model by the real next token? Probability 1 means no surprise (loss 0); probability 0.01 means −ln(0.01) ≈ 4.6. This is **cross-entropy** between the data's distribution and the model's, and it's the multi-class generalisation of the log loss you used on Day 10. In PyTorch, `F.cross_entropy(logits, targets)` computes it directly from logits: it applies a numerically stable log-softmax, picks the target's log-probability, negates and averages. You'll verify that by hand in the lab.

Units: with natural logs (PyTorch's default) the loss is in **nats**; divide by ln 2 for **bits**. A useful anchor: a model that knows nothing and spreads probability uniformly over V tokens has loss ln V. With 65 characters, ln 65 ≈ 4.17 nats. With a 50,257-token vocabulary, ln 50,257 ≈ 10.8 nats. **Any freshly initialised language model should start at roughly ln V.** If yours starts much higher, the initialisation is broken (confident and wrong); this is the first thing to check on Day 67.

### 7. Perplexity

Cross-entropy is hard to feel. **Perplexity** turns it into a count:

```
perplexity = exp(mean NLL)
```

In words: perplexity is the number of equally likely choices the model is, on average, effectively picking between at each step. A uniform model over 65 characters has perplexity exactly 65. A perfect model has perplexity 1. Today's bigram reaches about 12: knowing the previous character narrows 65 options to the equivalent of about 12 equally likely ones. Perplexity is just a re-expression of the loss (lower is better, and a loss drop of 0.1 nats is a ~10% perplexity drop), but it's the number papers report.

Two rules for using it:

- **Only compare perplexities computed with the same tokenizer on the same text.** A per-token number depends on what a token is. A BPE model predicts bigger, rarer units than a character model, so its per-token perplexity is higher even when it's a better model of the text. To compare across tokenizers, normalise by the length of the *text*, not the token count: **bits per byte (BPB)** = total NLL in bits / number of UTF-8 bytes. (Bits per character, BPC, is the same idea per character.) You'll see a case in the lab where the model with the *worse* perplexity is the *better* model.
- **Perplexity is not quality.** It measures how well the model predicts held-out text like its training data. It says nothing directly about helpfulness, truthfulness or safety. It's an excellent training diagnostic and a good regression check, and a poor product metric.

> **In production.** Perplexity shows up in three places you'll meet later. Quantization evals (Month 6) compare perplexity before and after compressing a model: llama.cpp ships a `llama-perplexity` tool for this. Data pipelines filter web text by the perplexity a small reference model assigns it (CCNet, used for several large pretraining sets, does this). And monitoring can track the perplexity of incoming prompts as an out-of-distribution signal.

### 8. Training data as shifted windows

To train efficiently, take a random window of `block_size + 1` tokens from the corpus. The first `block_size` are the inputs `x`; the last `block_size`, shifted by one, are the targets `y`. Position `t` of `y` is the token that follows position `t` of `x`. One window of 64 tokens gives 64 training examples at once. This "inputs and targets offset by one" pattern is called **teacher forcing**: during training, the model always sees the *true* previous tokens, never its own guesses. You'll reuse `get_batch()` unchanged for the GPT on Day 67.

## Build (55 min)

The reference module is [`labs/week_13/bigram.py`](../../../labs/week_13/bigram.py), the lab script is [`labs/week_13/day_062_bigram.py`](../../../labs/week_13/day_062_bigram.py) and the tests are [`labs/week_13/test_bigram.py`](../../../labs/week_13/test_bigram.py).

```bash
uv run python labs/week_13/day_062_bigram.py
```

It runs in about 10 seconds (plus ~15 seconds the first time if Day 61's tokenizer file isn't in `labs/week_13/output/`).

### Step 1 — Character vocabulary and a split (5 min)

Character-level tokenization keeps today's numbers interpretable. Build a `CharVocab` from the sorted set of characters, encode the corpus to a `torch.long` tensor, and take the first 90% for training and the last 10% for validation (contiguous, not shuffled: shuffled characters would leak context across the split).

```text
vocab size 65: "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
train tokens 1,003,854  val tokens 111,540
uniform baseline: NLL = ln(65) = 4.174 nats, perplexity = 65
```

### Step 2 — The counting model (10 min)

Count pairs with one vectorised call: map each pair `(a, b)` to the single integer `a·V + b`, then `torch.bincount`:

```python
def bigram_counts(ids, vocab_size):
    pairs = ids[:-1] * vocab_size + ids[1:]
    return torch.bincount(pairs, minlength=vocab_size**2).reshape(vocab_size, vocab_size)

def counts_to_probs(counts, smoothing=1.0):
    c = counts.double() + smoothing
    return c / c.sum(dim=1, keepdim=True)

def mean_nll(probs, ids):
    return float(-torch.log(probs[ids[:-1], ids[1:]]).mean())
```

`probs[ids[:-1], ids[1:]]` uses advanced indexing to pick, for every position, the probability of the actual next character in one shot.

```text
2845 of 4225 possible pairs never occur in training
count bigram train: NLL=2.455 nats/char  perplexity=11.64
count bigram val  : NLL=2.482 nats/char  perplexity=11.96
P(next | 'q') top 3: [('u', 0.898), ('d', 0.002), ('e', 0.002)]
```

**What just happened?** The bigram cuts the loss from 4.17 to about 2.48 nats per character: perplexity from 65 to 12. Train and validation are very close because the model has only 4,225 parameters and a million examples; it can't overfit. The `q` row shows smoothing's cost: in the raw counts `u` follows `q` every one of 563 times, but add-one smoothing hands 64 pseudo-counts to the other characters.

### Step 3 — Cross-entropy by hand (5 min)

Before trusting `F.cross_entropy`, check it against the definition:

```python
logits = torch.randn(4, vocab.size)
targets = torch.tensor([1, 5, 9, 2])
by_hand = -F.log_softmax(logits, dim=-1)[torch.arange(4), targets].mean()
```

```text
cross-entropy check: by hand 5.1597 == F.cross_entropy 5.1597
```

(The value is large because random logits are confidently wrong; the exact number depends on the random draw.)

### Step 4 — The neural bigram (15 min)

```python
class BigramLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.logits_table = nn.Embedding(vocab_size, vocab_size)
        nn.init.zeros_(self.logits_table.weight)      # start uniform: loss = ln V

    def forward(self, idx, targets=None):
        logits = self.logits_table(idx)               # (B, T, V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
```

Note the reshape: `F.cross_entropy` expects `(N, C)` logits and `(N,)` targets, so flatten batch and time together. Train with `get_batch(train, batch_size=64, block_size=64, generator=gen)` and AdamW (learning rate 0.1, large because this is a tiny convex problem) for 1,500 steps:

```text
step    0  train batch loss 4.174
step  300  train batch loss 2.481
step  600  train batch loss 2.453
step  900  train batch loss 2.481
step 1200  train batch loss 2.459
trained in 3.1s
neural bigram train: NLL=2.461  perplexity=11.71
neural bigram val  : NLL=2.491  perplexity=12.07
```

**What just happened?** The first loss is exactly ln 65 = 4.174 because the zero-initialised table is uniform: the sanity check from Learn §6 passes. Within a few hundred steps the loss reaches the counting model's level and then just jitters (each batch is a different sample of 4,096 positions). The final numbers are within 0.01 nats of the counts. Gradient descent found the maximum-likelihood answer that counting computes directly; the tiny gap is optimisation noise and the absence of smoothing. Open `labs/week_13/output/day062_bigram_loss.png`: the batch loss falls from the uniform line onto the red count-bigram line.

### Step 5 — Sample (5 min)

```python
def sample_bigram(probs, start, length, generator):
    out = [start]
    for _ in range(length):
        out.append(int(torch.multinomial(probs[out[-1]].float(), 1, generator=generator)))
    return out
```

```text
"\n\nK:\nYOLIfe\nThand nd f my char nd, onoutndy nd fe t o e tar heed lamston,\n\nSS:\nI be thall k thel heere, t toour'u\nLereie t\n\nNUSIOfeandat nde lflercthin wboughareng n d p, wavinif lfe, thothunir his, bu"
```

**What just happened?** It's gibberish, but *structured* gibberish: line breaks after colons, capitalised speaker-like names, word-length chunks separated by spaces, plausible letter pairs (`th`, `nd`, `he`). That's everything one character of context can capture. Your GPT on Day 67 will use 128 characters of context and do much better.

### Step 6 — Perplexity depends on the tokenizer (10 min)

Now repeat the counting model with your 512-token BPE tokenizer from Day 61 and compare:

```text
char bigram: perplexity/token= 11.96  bits/byte=3.581
BPE  bigram: perplexity/token= 53.40  bits/byte=2.846
```

**What just happened?** By perplexity, the BPE bigram looks 4.5× *worse*. By bits per byte, it's clearly *better*: it needs 2.85 bits to encode each byte of validation text versus 3.58. Both are true. Each BPE token covers about two characters, so a BPE bigram effectively conditions on more text and predicts bigger units; its per-token uncertainty is higher, but its per-byte uncertainty is lower. Bits per byte is the fair comparison. When a paper or a model card quotes perplexity, check which tokenizer and which text it was computed on.

### Step 7 — Run the tests (5 min)

```bash
uv run pytest labs/week_13/test_bigram.py -q
```

```text
........                                                                 [100%]
8 passed
```

The tests include a known-answer count table, rows summing to 1, "uniform model has perplexity V", and an equivalence test: a `BigramLM` whose logits are set to the log of a count table gets *exactly* the count model's NLL from `F.cross_entropy`.

## Reflect (15 min)

### Check your understanding

1. Write the chain-rule factorisation of `P("cat")` for a character-level model. Which factor does a bigram model approximate, and how?
2. Why is next-token prediction called self-supervised? Where do the labels come from?
3. A freshly initialised model with a 32,000-token vocabulary reports a first-step loss of 45. What do you expect instead, and what's likely wrong?
4. Model A has validation loss 1.50 nats/token; model B has 1.40 on the same text with the same tokenizer. What are their perplexities, and how would you describe the difference?
5. Why can't you compare a character model's perplexity with a BPE model's? What do you use instead?
6. Laplace smoothing changed `P(u | q)` from 1.0 to 0.90. Why does the model need smoothing at all, and what's the cost?

<details>
<summary>Answers</summary>

1. `P(c) · P(a | c) · P(t | c, a)`. The bigram approximates `P(t | c, a)` by `P(t | a)`: it keeps only the previous character.
2. The labels are the text itself: the target at each position is the token that actually comes next. No human annotation is needed.
3. About ln 32,000 ≈ 10.4 nats. A loss of 45 means the model is confidently wrong at initialisation, typically because the output layer's weights or logits are far too large (bad init, or a missing scaling). Fix it before training.
4. exp(1.50) ≈ 4.48 and exp(1.40) ≈ 4.06. B is about 9% less "perplexed": it's effectively choosing among ~4.1 rather than ~4.5 options per token. Whether that matters depends on downstream evals.
5. Perplexity is per token, and a token means different amounts of text in each. Use bits per byte (or per character): total NLL in bits divided by the number of bytes of text.
6. Without smoothing, any pair unseen in training gets probability 0 and an infinite loss on any validation text that contains it. Smoothing guarantees finite loss but moves probability mass from well-observed events to unobserved ones, making confident predictions less confident.

</details>

### Journal prompt

In your own words, explain to a colleague why "it just predicts the next word" is both literally true and misleading as a description of a language model. What does a model have to *know* about the world to get the next token right in a sentence like "The pod was OOMKilled because its memory limit was"?

### Study with NotebookLM

Add to your **Week 13** notebook: this session file; Jurafsky and Martin, *Speech and Language Processing*, [Chapter 3: N-gram Language Models](https://web.stanford.edu/~jurafsky/slp3/); Bengio et al., [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf).

Prompts:

- "Quiz me: given a loss in nats, compute perplexity and bits; given perplexity, compute the loss. Use five different values."
- "Explain why the Bengio 2003 paper says n-gram models suffer from the curse of dimensionality, and how word embeddings address it. Relate it to my Day 62 sparsity number (67% of character pairs never seen)."
- "Give me three situations in which a lower perplexity would *not* mean a better model for my use case."

## Stretch goals (optional)

1. **Trigram.** Extend `bigram_counts` to a V × V × V table. What are the train and validation perplexities? How many of the 274,625 cells are empty, and how does the train–validation gap change?
2. **Tune the smoothing.** Replace add-one with add-k smoothing and sweep k from 0.001 to 1 on validation. Which k minimises validation NLL?
3. **Bits per byte for real.** Compute the bits per byte of SmolLM2-135M on the validation split's first 2,000 characters (you'll learn the API on Day 71; `model(input_ids, labels=input_ids).loss` gives mean NLL per token). How far is it from your bigram's 3.58?

## Further reading

- Jurafsky and Martin, [*Speech and Language Processing*, 3rd edition draft](https://web.stanford.edu/~jurafsky/slp3/), Chapter 3 (n-gram language models, perplexity, smoothing).
- Bengio, Ducharme, Vincent and Jauvin, [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) (JMLR, 2003).
- Andrej Karpathy, [makemore](https://github.com/karpathy/makemore) and the accompanying "Neural Networks: Zero to Hero" lecture on bigrams.
- PyTorch, [`torch.nn.functional.cross_entropy`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html).
- Hugging Face, [Perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity).

## New terms

language model (LM), chain rule of probability, next-token prediction, multi-class classification, self-supervised learning, autoregressive generation, Markov assumption, n-gram model, bigram model, sparsity, smoothing (Laplace / add-one), logits, negative log-likelihood (NLL), cross-entropy, nats and bits, perplexity, bits per byte (BPB), teacher forcing
