# %% [markdown]
# # Day 78 — Prompting vs RAG vs fine-tuning vs pretraining: a decision framework
#
# Put numbers on the choice for one concrete case, "answer questions about this course's Month 1
# notes with SmolLM2-360M-Instruct": how many tokens is the knowledge, what does stuffing it into
# the prompt cost per query compared with RAG, what would fine-tuning or pretraining cost, and
# how fast can each approach absorb a changed document? Then run a rule-of-thumb decision helper
# over six scenarios.
#
#     uv run python labs/week_16/day_078_decision.py
#
# About 1-3 minutes on CPU.

# %%
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from labs.week_13.corpus import load_course_markdown
from labs.week_16.decision import SCENARIOS, decide
from labs.week_16.rag import GENERATOR
from labs.week_16.retrieval import CORPUS_GLOB, chunk_markdown, embed

torch.set_num_threads(4)

# %% [markdown]
# ## Step 1 — How big is the knowledge, in the model's tokens?

# %%
tok = AutoTokenizer.from_pretrained(GENERATOR)
model = AutoModelForCausalLM.from_pretrained(GENERATOR, dtype=torch.float32).eval()
cfg = model.config
month1 = load_course_markdown(CORPUS_GLOB)
course = load_course_markdown("course/**/*.md")
m1_tokens = sum(len(tok(t, verbose=False)["input_ids"]) for t in month1.values())
all_tokens = sum(len(tok(t, verbose=False)["input_ids"]) for t in course.values())
ctx = cfg.max_position_embeddings
print(f"context window of {GENERATOR.split('/')[-1]}: {ctx:,} tokens")
print(f"Month 1 notes: {len(month1)} files, {m1_tokens:,} tokens = {m1_tokens / ctx:.1f} context windows")
print(f"whole course so far: {len(course)} files, {all_tokens:,} tokens = {all_tokens / ctx:.1f} windows")

# %% [markdown]
# ## Step 2 — Per-query cost: RAG prompt vs a context window full of notes
#
# Prefill time grows faster than linearly with prompt length (attention is quadratic in it) and
# the KV cache grows linearly. Measure prefill for one forward pass at several lengths.

# %%
head_dim = cfg.hidden_size // cfg.num_attention_heads
kv_per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * 4   # fp32 bytes
print(f"\nKV cache per token: 2 x {cfg.num_hidden_layers} layers x {cfg.num_key_value_heads} KV heads "
      f"x {head_dim} x 4 bytes = {kv_per_token / 1024:.0f} KiB (fp32)")
ids = torch.tensor([tok(" ".join(month1.values()), verbose=False)["input_ids"][:ctx]])
print(f"{'prompt tokens':>14s} {'prefill s':>10s} {'tokens/s':>9s} {'KV cache MiB':>13s}")
prefill = {}
with torch.no_grad():
    model(ids[:, :32])                                     # warm-up
    for n in (256, 1024, 4096, 8000):
        t0 = time.perf_counter()
        model(ids[:, :n], use_cache=True)
        prefill[n] = time.perf_counter() - t0
        print(f"{n:14,d} {prefill[n]:10.2f} {n / prefill[n]:9.0f} {n * kv_per_token / 2**20:13.0f}")
rag_prompt = 800                                           # Day 77's prompts were 709-901 tokens
print(f"\nper query, a ~{rag_prompt}-token RAG prompt vs an 8,000-token stuffed prompt: "
      f"{8000 / rag_prompt:.0f}x the tokens, ~{prefill[8000] / prefill[1024]:.0f}x the prefill time "
      f"of 1,024 tokens -- and 8,000 tokens still hold only {8000 / m1_tokens:.0%} of Month 1")

# %% [markdown]
# ## Step 3 — What would fine-tuning or pretraining cost? (C ~ 6·N·D, Day 69)

# %%
a = torch.randn(2048, 2048)
b = torch.randn(2048, 2048)
a @ b
t0 = time.perf_counter()
for _ in range(10):
    a @ b
flops_per_s = 10 * 2 * 2048**3 / (time.perf_counter() - t0)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nthis CPU (4 threads), fp32 2048x2048 matmul: {flops_per_s / 1e9:.0f} GFLOP/s "
      f"(an upper bound for training throughput)")
rows = [
    ("fine-tune on Month 1, 3 epochs", 3 * m1_tokens),
    ("pretrain, Chinchilla-optimal (20 tok/param)", 20 * n_params),
    ("pretrain like SmolLM2-360M (4T tokens)", 4e12),
]
print(f"{'':46s} {'tokens D':>10s} {'FLOPs 6ND':>10s} {'CPU time':>12s} {'H100 days*':>11s}")
for name, d in rows:
    c = 6 * n_params * d
    cpu_s = c / flops_per_s
    h100_days = c / (400e12 * 86400)                       # ~40% of ~1 PFLOP/s dense BF16
    cpu = f"{cpu_s / 3600:.1f} h" if cpu_s < 86400 * 365 else f"{cpu_s / (86400 * 365):,.0f} years"
    print(f"{name:46s} {d:10.2e} {c:10.2e} {cpu:>12s} {h100_days:11.3g}")
print("* assuming ~400 TFLOP/s sustained per H100 in BF16; real utilisation varies widely")

# %% [markdown]
# ## Step 4 — Freshness: a document changes. How long until answers reflect it?

# %%
path, text = next(iter(month1.items()))
changed = chunk_markdown(text, path)
embed(["warm-up: load the embedding model"], cache=False)
t0 = time.perf_counter()
embed([c.text for c in changed], cache=False)
reindex_s = time.perf_counter() - t0
print(f"\nRAG: re-chunk and re-embed {path.rsplit('/', 1)[-1]} ({len(changed)} chunks): "
      f"{reindex_s:.1f} s, then swap the index")
print("fine-tuning: rebuild the training set, retrain, re-evaluate and redeploy the model -- "
      "and still no guarantee the model recalls the new fact rather than the old one")

# %% [markdown]
# ## Step 5 — The decision helper on six scenarios

# %%
for s in SCENARIOS:
    d = decide(s)
    print(f"\n{s.name}\n  -> {' + '.join(d.approaches)}")
    for r in d.reasons[1:]:
        print(f"     because {r}")
