# %% [markdown]
# # Day 67 — Train the tiny GPT; read the loss curve; sample from it
#
# Reference solution for the Day 67 lab:
#
#     uv run python labs/week_14/day_067_train.py
#
# Trains a 0.8M-parameter character-level GPT on tiny Shakespeare on CPU, prints train and
# validation loss every 250 steps, plots the curves, samples text before and after training, and
# saves a checkpoint to labs/week_14/output/tiny_gpt/ for Days 68, 70, 73 and 80.
#
# Takes about 3-10 minutes depending on your CPU (and on what else it's doing).

# %%
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from labs.week_13.bigram import bigram_counts, counts_to_probs, mean_nll
from labs.week_14.gpt import GPT, GPTConfig
from labs.week_14.train import (
      CHECKPOINT_DIR,
      OUTPUT_DIR,
      TrainConfig,
      load_char_data,
      save_trained,
      train,
)

torch.manual_seed(1337)
OUTPUT_DIR.mkdir(exist_ok=True)

# %% [markdown]
# ## Step 1 — Data, model, and the loss before training

# %%
data = load_char_data()
model_cfg = GPTConfig(vocab_size=data.vocab.size)
train_cfg = TrainConfig()
model = GPT(model_cfg)
print(f"model: {model_cfg}")
print(f"parameters: {model.num_params(non_embedding=False):,} total, "
      f"{model.num_params():,} non-embedding")
tokens = train_cfg.max_steps * train_cfg.batch_size * model_cfg.block_size
print(f"training budget: {train_cfg.max_steps} steps x {train_cfg.batch_size} x "
      f"{model_cfg.block_size} = {tokens:,} tokens "
      f"({tokens / len(data.train):.1f} epochs of {len(data.train):,} training chars)")
print(f"expected initial loss ln({data.vocab.size}) = {math.log(data.vocab.size):.3f}")
bigram_val = mean_nll(counts_to_probs(bigram_counts(data.train, data.vocab.size)), data.val)
print(f"Day 62 count-bigram val loss to beat: {bigram_val:.3f}")

prompt = torch.tensor([data.vocab.encode("ROMEO:\n")])
gen = torch.Generator().manual_seed(0)
before = model.generate(prompt, 120, temperature=1.0, generator=gen)[0].tolist()
print("sample BEFORE training:", repr(data.vocab.decode(before)))

# %% [markdown]
# ## Step 2 — Train

# %%
hist = train(model, data, train_cfg, log_every=1)
print(f"trained in {hist.seconds:.0f}s ({hist.seconds / train_cfg.max_steps * 1000:.0f} ms/step)")
final_val = hist.eval_val[-1]
print(f"final: train {hist.eval_train[-1]:.3f}  val {final_val:.3f}  "
      f"(val perplexity {math.exp(final_val):.2f}, {final_val / math.log(2):.2f} bits/char)")

# %% [markdown]
# ## Step 3 — The loss curve

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
window = 25
smooth = [sum(hist.train_loss[max(0, i - window + 1): i + 1]) / len(hist.train_loss[max(0, i - window + 1): i + 1])
          for i in range(len(hist.train_loss))]
ax1.plot(hist.steps, hist.train_loss, alpha=0.25, label="train (batch)")
ax1.plot(hist.steps, smooth, label=f"train (moving avg {window})")
ax1.plot(hist.eval_steps, hist.eval_val, "o-", label="val (estimate)")
ax1.axhline(math.log(data.vocab.size), ls=":", c="grey", label="uniform ln(65)")
ax1.axhline(bigram_val, ls="--", c="red", label="count bigram (Day 62)")
ax1.set(xlabel="step", ylabel="cross-entropy (nats/char)", title="Tiny GPT on tiny Shakespeare")
ax1.legend()
ax2.plot(hist.steps, hist.lrs)
ax2.set(xlabel="step", ylabel="learning rate", title="Warm-up + cosine decay")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "day067_loss_curve.png", dpi=120)

# %% [markdown]
# ## Step 4 — Sample after training, and save

# %%
gen = torch.Generator().manual_seed(0)
after = model.generate(prompt, 300, temperature=0.8, generator=gen)[0].tolist()
print("sample AFTER training (temperature 0.8):\n" + data.vocab.decode(after))
folder = save_trained(model, data, train_cfg, hist)
(OUTPUT_DIR / "day067_history.json").write_text(json.dumps(hist.__dict__) + "\n")
print("saved:", sorted(p.name for p in Path(folder).iterdir()))
print("checkpoint dir:", CHECKPOINT_DIR.relative_to(Path.cwd()) if CHECKPOINT_DIR.is_relative_to(Path.cwd()) else CHECKPOINT_DIR)
