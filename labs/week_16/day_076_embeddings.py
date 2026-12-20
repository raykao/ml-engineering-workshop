# %% [markdown]
# # Day 76 — Embedding models and vector databases; semantic search
#
# Embed sentences with all-MiniLM-L6-v2 and look at what "similar" means; search this course's
# Month 1 notes by meaning; then compare exact and approximate nearest-neighbour indexes in
# faiss (flat, IVF, HNSW, IVF-PQ) on 100,000 vectors for recall, speed and memory.
#
#     uv run python labs/week_16/day_076_embeddings.py
#
# About 1-3 minutes on CPU (the first run also embeds the Month 1 chunks and caches them).

# %%
import time
from pathlib import Path

import faiss
import numpy as np
import torch

from labs.week_16.retrieval import DenseRetriever, embed, embedder, load_chunks
from labs.week_16.vector_index import (
    build,
    clustered_vectors,
    index_bytes,
    recall_vs_exact,
    set_search_param,
    timed_search,
)

torch.set_num_threads(4)
faiss.omp_set_num_threads(4)
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# %% [markdown]
# ## Step 1 — What an embedding model gives you

# %%
model = embedder()
print(f"model: all-MiniLM-L6-v2, dimension {model.get_embedding_dimension()}, "
      f"max {model.max_seq_length} word-piece tokens, similarity: {model.similarity_fn_name}")
sentences = [
    "The build failed because a unit test timed out.",
    "CI broke: one of the tests exceeded its time limit.",
    "Our pipeline passed every check this morning.",
    "The model is deployed behind a load balancer.",
    "We serve the classifier from three replicas.",
    "A fashion model walked down the runway.",
]
vecs = embed(sentences, cache=False)
print(f"vector norms: {np.round(np.linalg.norm(vecs, axis=1), 3).tolist()}")
sim = vecs @ vecs.T
print("\ncosine similarity (rows and columns in sentence order)")
for i, row in enumerate(sim):
    print(f"  s{i}: " + " ".join(f"{v:5.2f}" for v in row) + f"   {sentences[i][:44]}")

long_text = " ".join(["Gradient descent takes small steps downhill."] * 80)
cut = model.tokenizer.convert_tokens_to_string(model.tokenizer.tokenize(long_text)[:200])
a, b = embed([long_text, cut + " Completely unrelated text about cooking pasta."], cache=False)
print(f"\n{len(model.tokenizer.tokenize(long_text))}-token text vs its first 200 tokens + "
      f"unrelated text: cosine {float(a @ b):.3f}  (the model sees at most 256 tokens)")

# %% [markdown]
# ## Step 2 — Semantic search over the course notes

# %%
chunks = load_chunks("markdown")
sample = [c.text for c in chunks[:200]]
t0 = time.perf_counter()
embed(sample, cache=False)
rate = len(sample) / (time.perf_counter() - t0)
print(f"\nuncached embedding speed: {rate:.0f} chunks/s on 4 CPU threads "
      f"(~{len(chunks) / rate:.0f} s for all {len(chunks)}; later runs read the cache)")
t0 = time.perf_counter()
dense = DenseRetriever(chunks)
print(f"\n{len(chunks)} chunks from Month 1 indexed in {time.perf_counter() - t0:.1f} s "
      f"(vectors from the cache); "
      f"index holds {dense.index.ntotal} x {dense.vectors.shape[1]} float32 = "
      f"{dense.vectors.nbytes / 2**20:.2f} MiB")
for q in ("how do I stop my model from memorising the training data?",
          "my CI job should fail if the new model is worse",
          "keep large datasets out of git"):
    t0 = time.perf_counter()
    hits = dense.search(q, 3)
    ms = (time.perf_counter() - t0) * 1e3
    print(f"\nQ: {q}   ({ms:.0f} ms)")
    for i, s in hits:
        print(f"  {s:.3f}  {chunks[i].heading[:95]}")

# %% [markdown]
# ## Step 3 — Exact vs approximate nearest neighbours at 100,000 vectors
#
# Synthetic, clustered unit vectors (384 dimensions, like MiniLM's) so the experiment runs
# anywhere. We pick the clustering so that neighbour similarities are in the same range as the
# real course embeddings; recall numbers on your own data will differ, so always re-measure.

# %%
real = dense.vectors @ dense.vectors.T
np.fill_diagonal(real, -1)
real_sorted = np.sort(real, axis=1)
x = clustered_vectors(101_000, n_clusters=10_000, spread=0.8)
syn = x[100_000:100_200] @ x[:100_000].T
syn_sorted = np.sort(syn, axis=1)
print(f"\nmean cosine to 1st / 10th nearest neighbour: real Month 1 chunks "
      f"{real_sorted[:, -1].mean():.3f} / {real_sorted[:, -10].mean():.3f}; "
      f"synthetic {syn_sorted[:, -1].mean():.3f} / {syn_sorted[:, -10].mean():.3f}")
xb, xq = x[:100_000], x[100_000:]
k = 10
flat = build("flat", xb)
exact, flat_ms = timed_search(flat, xq, k)
print(f"\n{'index':38s} {'build s':>8s} {'ms/query':>9s} {'recall@10':>10s} {'bytes/vector':>13s}")
print(f"{'Flat (exact)':38s} {0.0:8.1f} {flat_ms:9.3f} {1.0:10.3f} {index_bytes(flat) / len(xb):13.0f}")
configs = [("ivf", {"nlist": 256}, "nprobe", (1, 8, 32)),
           ("hnsw", {"M": 32}, "efSearch", (16, 64, 256)),
           ("ivfpq", {"nlist": 256, "m": 48}, "nprobe", (8, 32)),
           ("ivfpq_refine", {"nlist": 256, "m": 48}, "nprobe", (8, 32))]
for kind, params, knob, values in configs:
    t0 = time.perf_counter()
    index = build(kind, xb, **params)
    build_s = time.perf_counter() - t0
    size = index_bytes(index) / len(xb)
    for v in values:
        set_search_param(index, v)
        ids, ms = timed_search(index, xq, k)
        name = kind.upper().replace("_REFINE", "+refine")
        label = f"{name} {','.join(f'{a}={b}' for a, b in params.items())} {knob}={v}"
        print(f"{label:38s} {build_s:8.1f} {ms:9.3f} {recall_vs_exact(ids, exact):10.3f} {size:13.0f}")

faiss.write_index(flat, str(OUT / "day076_flat.index"))
print(f"\nflat index written: {(OUT / 'day076_flat.index').stat().st_size / 2**20:.1f} MiB on disk")
