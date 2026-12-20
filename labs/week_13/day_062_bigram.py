# %% [markdown]
# # Day 62 — Language modeling as next-token prediction: a bigram model
#
# Reference solution for the Day 62 lab:
#
#     uv run python labs/week_13/day_062_bigram.py
#
# 1. Character-level tokenization of tiny Shakespeare and a 90/10 train/validation split.
# 2. A bigram model by counting, with Laplace smoothing; NLL and perplexity.
# 3. The same model as a PyTorch module trained with cross-entropy: it converges to the counts.
# 4. Sampling, and a comparison with a BPE-token bigram using bits per byte.
#
# Takes about 30 seconds (longer if Day 61's tokenizer file is missing and must be retrained).

# %%
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from labs.week_13.bigram import (
    BigramLM,
    CharVocab,
    bigram_counts,
    bits_per_byte,
    counts_to_probs,
    get_batch,
    mean_nll,
    perplexity,
    sample_bigram,
)
from labs.week_13.bpe import ByteBPETokenizer
from labs.week_13.corpus import load_tiny_shakespeare

torch.manual_seed(0)
torch.set_num_threads(4)
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# %% [markdown]
# ## Step 1 — Tokenize and split

# %%
text = load_tiny_shakespeare()
vocab = CharVocab.from_text(text)
data = torch.tensor(vocab.encode(text), dtype=torch.long)
n_train = int(0.9 * len(data))
train, val = data[:n_train], data[n_train:]
print(f"vocab size {vocab.size}: {vocab.chars!r}")
print(f"train tokens {len(train):,}  val tokens {len(val):,}")
print(f"uniform baseline: NLL = ln({vocab.size}) = {math.log(vocab.size):.3f} nats, "
      f"perplexity = {vocab.size}")

# %% [markdown]
# ## Step 2 — Bigram by counting

# %%
counts = bigram_counts(train, vocab.size)
zero_pairs = int((counts == 0).sum())
print(f"{zero_pairs} of {vocab.size**2} possible pairs never occur in training")
probs = counts_to_probs(counts, smoothing=1.0)
for split, ids in [("train", train), ("val", val)]:
    nll = mean_nll(probs, ids)
    print(f"count bigram {split:5}: NLL={nll:.3f} nats/char  perplexity={perplexity(nll):.2f}")
after_q = probs[vocab.encode("q")[0]]
top = torch.topk(after_q, 3)
print("P(next | 'q') top 3:",
      [(vocab.decode([int(i)]), round(float(p), 3)) for p, i in zip(top.values, top.indices)])

# %% [markdown]
# ## Step 3 — The same model as a neural network
#
# Cross-entropy on logits is exactly the mean NLL of the softmax probabilities.

# %%
logits = torch.randn(4, vocab.size)
targets = torch.tensor([1, 5, 9, 2])
by_hand = -F.log_softmax(logits, dim=-1)[torch.arange(4), targets].mean()
print(f"cross-entropy check: by hand {by_hand:.4f} == F.cross_entropy "
      f"{F.cross_entropy(logits, targets):.4f}")

model = BigramLM(vocab.size)
opt = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.0)
gen = torch.Generator().manual_seed(0)
losses = []
start = time.perf_counter()
for step in range(1500):
    xb, yb = get_batch(train, batch_size=64, block_size=64, generator=gen)
    _, loss = model(xb, yb)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    losses.append(loss.item())
    if step % 300 == 0:
        print(f"step {step:4d}  train batch loss {loss.item():.3f}")
print(f"trained in {time.perf_counter() - start:.1f}s")
with torch.no_grad():
    learned = F.softmax(model.logits_table.weight, dim=-1).double()
for split, ids in [("train", train), ("val", val)]:
    nll = mean_nll(learned, ids)
    print(f"neural bigram {split:5}: NLL={nll:.3f}  perplexity={perplexity(nll):.2f}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(losses, alpha=0.4, label="batch loss")
ax.axhline(math.log(vocab.size), color="grey", ls=":", label="uniform ln(65)")
ax.axhline(mean_nll(probs, val), color="red", ls="--", label="count bigram (val)")
ax.set(xlabel="step", ylabel="cross-entropy (nats)", title="Neural bigram converges to counts")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "day062_bigram_loss.png", dpi=120)

# %% [markdown]
# ## Step 4 — Sample from it

# %%
gen = torch.Generator().manual_seed(42)
print(repr(vocab.decode(sample_bigram(probs, vocab.encode("\n")[0], 200, gen))))

# %% [markdown]
# ## Step 5 — Perplexity depends on the tokenizer; bits per byte does not

# %%
bpe_path = OUT / "bpe_shakespeare_512.json"
if bpe_path.exists():
    bpe = ByteBPETokenizer.load(bpe_path)
else:
    bpe = ByteBPETokenizer()
    bpe.train(text, vocab_size=512)
    bpe.save(bpe_path)
train_text, val_text = text[:n_train], text[n_train:]
bpe_train = torch.tensor(bpe.encode(train_text))
bpe_val = torch.tensor(bpe.encode(val_text))
bpe_probs = counts_to_probs(bigram_counts(bpe_train, bpe.vocab_size), smoothing=1.0)
char_nll, bpe_nll = mean_nll(probs, val), mean_nll(bpe_probs, bpe_val)
n_bytes = len(val_text.encode("utf-8"))
print(f"char bigram: perplexity/token={perplexity(char_nll):6.2f}  "
      f"bits/byte={bits_per_byte(char_nll, len(val), n_bytes):.3f}")
print(f"BPE  bigram: perplexity/token={perplexity(bpe_nll):6.2f}  "
      f"bits/byte={bits_per_byte(bpe_nll, len(bpe_val), n_bytes):.3f}")
