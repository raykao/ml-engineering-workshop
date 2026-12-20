# %% [markdown]
# # Day 34 — Transfer learning with pretrained models from Hugging Face Hub
#
#     uv run python labs/week_07/day_034_transfer.py
#
# Sentiment classification of movie-review snippets (Rotten Tomatoes) with only 1,000 labelled
# training examples. Compares ways to use a pretrained model against a no-pretraining baseline.
# Downloads ~90 MB from the Hugging Face Hub on the first run; 3-6 minutes on a 4-core CPU.

# %%
from labs.week_05.compare import set_threads
from labs.week_07.transfer import (
    finetune,
    frozen_embedding_baseline,
    hub_facts,
    load_text,
    tfidf_baseline,
)

set_threads(4)
data = load_text(n_train=1000)
print(f"train {len(data.train_text)} examples, test {len(data.test_text)}; positive rate {data.train_y.mean():.2f}")
print("example:", data.train_text[0])

# %% [markdown]
# ## Step 1 — Know what you are downloading

# %%
for repo in ("distilbert/distilbert-base-uncased", "sentence-transformers/all-MiniLM-L6-v2"):
    print(hub_facts(repo))

# %% [markdown]
# ## Step 2 — Baselines: no pretraining, and a frozen pretrained encoder

# %%
print(f"\nTF-IDF + logistic regression (no pretraining) : test accuracy {tfidf_baseline(data):.3f}")
print(f"frozen MiniLM embeddings + logistic regression : test accuracy {frozen_embedding_baseline(data):.3f}")

# %% [markdown]
# ## Step 3 — Fine-tune MiniLM: how much of the network do we update?
# `head` trains only the new pooler and classifier, `top2` also the last two transformer blocks,
# `full` updates every weight. 2 epochs, batch 16, max 48 tokens.

# %%
print(f"\n{'mode':<6} {'trainable':>12} {'of total':>12} {'test acc':>9} {'seconds':>8}")
for mode in ("head", "top2", "full"):
    r = finetune(data, mode=mode)
    print(f"{r.mode:<6} {r.trainable:>12,} {r.total:>12,} {r.test_accuracy:>9.3f} {r.seconds:>8.0f}")
