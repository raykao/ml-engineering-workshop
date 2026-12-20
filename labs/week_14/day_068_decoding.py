# %% [markdown]
# # Day 68 — Decoding strategies: greedy, temperature, top-k, top-p
#
# Reference solution for the Day 68 lab:
#
#     uv run python labs/week_14/day_068_decoding.py
#
# Uses the checkpoint from Day 67 (trains it first if it's missing).
#
# 1. Look at one next-token distribution and what each strategy does to it.
# 2. Generate with each strategy and measure quality and diversity.
# 3. Watch greedy decoding repeat itself.
#
# Takes about 1-2 minutes.

# %%
import re

import torch
import torch.nn.functional as F

from labs.week_13.corpus import load_tiny_shakespeare
from labs.week_14.sampling import distinct_n, entropy, top_k_filter, top_p_filter
from labs.week_14.train import train_or_load

torch.set_num_threads(4)
model, vocab = train_or_load()
model.eval()

# %% [markdown]
# ## Step 1 — One distribution, four strategies

# %%
prompt = "KING RICHARD:\nWhat says my lord of Glouces"
idx = torch.tensor([vocab.encode(prompt)])
with torch.no_grad():
    logits = model(idx)[0][:, -1, :]
probs = F.softmax(logits, -1)[0]
top = torch.topk(probs, 5)
print(f"prompt ends with {prompt[-12:]!r}; top 5 next characters:")
for p, i in zip(top.values.tolist(), top.indices.tolist()):
    print(f"  {vocab.chars[i]!r:6} {p:.3f}")
print(f"entropy at T=1: {entropy(logits).item():.3f} nats")

prompt2 = "KING RICHARD:\nWhat says my lord of Gloucester? "
with torch.no_grad():
    logits2 = model(torch.tensor([vocab.encode(prompt2)]))[0][:, -1, :]
print(f"\nafter {prompt2[-12:]!r} (start of a new word) the distribution is much flatter:")
print(f"{'setting':18} {'entropy':>8} {'tokens kept':>12} {'p(top)':>7}")
for name, filtered in [
    ("T=0.5", logits2 / 0.5),
    ("T=1.0", logits2),
    ("T=1.5", logits2 / 1.5),
    ("top-k=5", top_k_filter(logits2, 5)),
    ("top-p=0.9", top_p_filter(logits2, 0.9)),
]:
    kept = torch.isfinite(filtered).sum().item()
    print(f"{name:18} {entropy(filtered).item():8.3f} {kept:12d} "
          f"{F.softmax(filtered, -1).max().item():7.3f}")

# %% [markdown]
# ## Step 2 — Generate with each strategy, then measure
#
# Quality proxy: the fraction of generated words that appear anywhere in the training text.
# Diversity: distinct-4 (unique character 4-grams / all 4-grams).

# %%
words = set(re.findall(r"[a-z']+", load_tiny_shakespeare().lower()))


def real_word_rate(text: str) -> float:
    ws = re.findall(r"[a-z']+", text.lower())
    return sum(w in words for w in ws) / max(len(ws), 1)


strategies = {
    "greedy": {"temperature": 0},
    "T=0.5": {"temperature": 0.5},
    "T=1.0": {"temperature": 1.0},
    "T=1.5": {"temperature": 1.5},
    "T=1.0, top-k=10": {"temperature": 1.0, "top_k": 10},
    "T=1.0, top-p=0.9": {"temperature": 1.0, "top_p": 0.9},
}
start = torch.tensor([vocab.encode("ROMEO:\n")])
N_NEW, SEEDS = 400, 3
print(f"\n{'strategy':18} {'real words':>10} {'distinct-4':>10}")
samples = {}
for name, kwargs in strategies.items():
    rates, divs = [], []
    for seed in range(SEEDS):
        gen = torch.Generator().manual_seed(seed)
        out = model.generate(start, N_NEW, generator=gen, **kwargs)[0, start.size(1):].tolist()
        text = vocab.decode(out)
        rates.append(real_word_rate(text))
        divs.append(distinct_n(out, 4))
        samples.setdefault(name, text)
    print(f"{name:18} {sum(rates) / SEEDS:10.1%} {sum(divs) / SEEDS:10.3f}")

for name in ["greedy", "T=0.5", "T=1.5", "T=1.0, top-p=0.9"]:
    print(f"\n--- {name} ---\n{samples[name][:220]}")
