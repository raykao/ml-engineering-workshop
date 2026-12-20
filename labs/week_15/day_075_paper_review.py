# %% [markdown]
# # Day 75 — Paper day: InstructGPT and the Llama papers
#
# Reproduce numbers the papers state, from the architecture they describe:
# parameter counts from Llama 1's Table 2 and Llama 3's Table 3, the feed-forward widths, training
# compute for the flagship models, tokens per parameter against Chinchilla, the KV savings of
# grouped-query attention, and how InstructGPT turns rankings into reward-model training pairs.
#
#     uv run python labs/week_15/day_075_paper_review.py
#
# A few seconds; no downloads.

# %%
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from labs.week_15.kv_cache import kv_cache_bytes
from labs.week_15.papers import llama_params, ranking_pairs, swiglu_hidden, training_flops

# %% [markdown]
# ## Step 1 — Llama 1 (arXiv 2302.13971), Table 2
#
# The paper gives d_model, heads and layers; the FFN width follows from the SwiGLU rule
# 2/3 x 4d rounded up to a multiple of 256. Vocabulary 32,000; untied input/output embeddings.

# %%
llama1 = {"7B": (4096, 32, 32, 6.7, 1.0e12), "13B": (5120, 40, 40, 13.0, 1.0e12),
          "33B": (6656, 52, 60, 32.5, 1.4e12), "65B": (8192, 64, 80, 65.2, 1.4e12)}
print(f"{'Llama 1':8s} {'d':>5s} {'FFN':>6s} {'ours':>8s} {'paper':>6s} {'tokens':>7s} {'tok/param':>9s} {'6ND':>9s}")
for name, (d, h, L, paper, tokens) in llama1.items():
    ffn = swiglu_hidden(d)
    n = llama_params(d, L, ffn, h, h, 32000)
    print(f"{name:8s} {d:5d} {ffn:6d} {n / 1e9:7.2f}B {paper:5.1f}B {tokens / 1e12:5.1f}T "
          f"{tokens / n:9.0f} {training_flops(n, tokens):9.2e}")

# %% [markdown]
# ## Step 2 — Llama 2 70B (arXiv 2307.09288): grouped-query attention arrives

# %%
n = llama_params(8192, 80, 28672, 64, 8, 32000)
mha = llama_params(8192, 80, 28672, 64, 64, 32000)
print(f"\nLlama 2 70B: {n / 1e9:.2f}B params with 8 KV heads ({mha / 1e9:.2f}B if it kept 64); "
      f"2.0T tokens -> {2e12 / n:.0f} tokens/param, 6ND = {training_flops(n, 2e12):.2e} FLOPs")
print(f"KV cache per 4,096-token sequence (bf16): GQA {kv_cache_bytes(80, 8, 128, 4096) / 2**30:.2f} GiB "
      f"vs MHA {kv_cache_bytes(80, 64, 128, 4096) / 2**30:.2f} GiB")

# %% [markdown]
# ## Step 3 — Llama 3 (arXiv 2407.21783), Table 3; vocabulary 128,256

# %%
llama3 = {"8B": (4096, 32, 14336, 32), "70B": (8192, 80, 28672, 64), "405B": (16384, 126, 53248, 128)}
for name, (d, L, ffn, h) in llama3.items():
    n = llama_params(d, L, ffn, h, 8, 128256)
    print(f"Llama 3 {name:5s}: {n / 1e9:6.2f}B params")
n405 = llama_params(16384, 126, 53248, 128, 8, 128256)
c = training_flops(n405, 15.6e12)
print(f"405B on 15.6T tokens: 6ND = {c:.2e} FLOPs (paper: 3.8e25); {15.6e12 / n405:.0f} tokens/param")
n8 = llama_params(4096, 32, 14336, 32, 8, 128256)
print(f"8B on ~15T tokens: {15e12 / n8:,.0f} tokens/param, ~{15e12 / n8 / 20:.0f}x Chinchilla's 20")

cfg = LlamaConfig(hidden_size=4096, intermediate_size=14336, num_hidden_layers=32,
                  num_attention_heads=32, num_key_value_heads=8, vocab_size=128256,
                  tie_word_embeddings=False)
with torch.device("meta"):
    hf = LlamaForCausalLM(cfg)
print(f"cross-check: transformers builds the 8B config with "
      f"{sum(p.numel() for p in hf.parameters()):,} params; our formula says {n8:,}")

# %% [markdown]
# ## Step 4 — InstructGPT (arXiv 2203.02155): rankings become comparisons

# %%
print("\nInstructGPT data: ~13k SFT prompts, 33k reward-model prompts, 31k PPO prompts")
for k in (4, 6, 9):
    print(f"ranking K={k} responses yields C({k},2) = {ranking_pairs(k)} reward-model training pairs")
print("the paper trains on all C(K,2) pairs from one prompt as a single batch element to avoid "
      "overfitting")
