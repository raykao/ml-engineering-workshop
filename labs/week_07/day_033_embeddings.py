# %% [markdown]
# # Day 33 — Embeddings and representation learning; vector similarity search
#
#     uv run python labs/week_07/day_033_embeddings.py
#
# Part A: learned entity embeddings for the CI-run categoricals vs one-hot (a tie, honestly).
# Part B: sentence embeddings (all-MiniLM-L6-v2) + faiss search over synthetic commit messages,
#         compared with keyword (TF-IDF) search. Part C: exact vs approximate (HNSW) search at 100k vectors.
# First run downloads the ~90 MB model from the Hugging Face Hub; about 2 minutes total on CPU.

# %%
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from labs.week_05.compare import set_threads
from labs.week_05.tabular import make_tabular_data
from labs.week_07.embeddings import (
    CatEncoder,
    ann_benchmark,
    cosine_neighbours,
    make_commit_messages,
    make_queries,
    one_hot_equivalence,
    precision_at_k,
    train_entity,
    train_one_hot,
)

set_threads(4)

# %% [markdown]
# ## Part A — An embedding table is a one-hot matrix multiply in disguise

# %%
print("max |Embedding(i) - one_hot(i) @ W| =", f"{one_hot_equivalence():.1e}")

data = make_tabular_data()
enc = CatEncoder.fit(data.train_df)
print("cardinalities (incl. id 0 = unknown):", dict(zip(enc.vocab, enc.cardinalities, strict=True)))

rows = []
for seed in range(3):
    auc_oh, _ = train_one_hot(data, seed=seed)
    _, auc_ent, _ = train_entity(data, enc, seed=seed)
    rows.append((auc_oh, auc_ent))
    print(f"seed {seed}: one-hot MLP AUC {auc_oh:.4f}   entity-embedding MLP AUC {auc_ent:.4f}")
oh, ent = np.mean(rows, axis=0)
print(f"mean over 3 seeds:    one-hot {oh:.4f}                    entity {ent:.4f}")

# %% [markdown]
# ## What did the repo embedding learn?

# %%
model, _, _ = train_entity(data, enc, seed=0)
repo_weight = model.tables[0].weight[1:]  # drop the "unknown" row
repos = list(enc.vocab["repo"])
rate = data.train_df.groupby("repo")["failed"].mean()
nbrs = cosine_neighbours(repo_weight, repos, k=2)
print("repo   -> nearest repos by cosine (train failure rate)")
for r in repos:
    print(f"  {r:<18} {rate[r]:.3f} -> " + ", ".join(f"{n} ({rate[n]:.3f})" for n in nbrs[r]))

# %% [markdown]
# ## The unknown-category hazard: a repo created after training
# Row 0 of each table is for ids never seen in training. Without "category dropout" it is never updated.

# %%
from labs.week_05.train import evaluate
from labs.week_07.embeddings import pack

for unk_rate in (0.0, 0.05):
    m, auc, _ = train_entity(data, enc, seed=0, unk_rate=unk_rate)
    x_test = pack(data, enc, "test")
    k = x_test.shape[1] - len(enc.vocab)
    x_test[:, k] = 0  # pretend every test run comes from a brand-new repo
    _, auc_unknown = evaluate(m, x_test, data.y_test)
    print(f"unk_rate={unk_rate:.2f}: normal test AUC {auc:.4f} | all repos unknown {auc_unknown:.4f}")

# %% [markdown]
# ## Part B — Semantic search over commit messages

# %%
docs = make_commit_messages()
queries = make_queries()
print(f"{len(docs)} messages, {len(queries)} queries. Example:")
print("  doc  :", docs.message.iloc[0], f"[{docs.category.iloc[0]} / {docs.thing.iloc[0]}]")
print("  query:", queries["query"].iloc[0], f"[{queries.category.iloc[0]} / {queries.thing.iloc[0]}]")

tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(docs.message)
scores = linear_kernel(tfidf.transform(queries["query"]), tfidf.transform(docs.message))
tfidf_top = np.argsort(-scores, axis=1)[:, :10]
print(f"\nkeyword (TF-IDF) precision@10: {precision_at_k(tfidf_top, docs, queries):.3f}")

# %%
import time

import faiss
from sentence_transformers import SentenceTransformer

st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
t = time.perf_counter()
doc_vecs = st.encode(docs.message.tolist(), batch_size=128, normalize_embeddings=True)
print(f"encoded {len(docs)} messages -> {doc_vecs.shape} in {time.perf_counter() - t:.1f}s")
q_vecs = st.encode(queries["query"].tolist(), normalize_embeddings=True)

index = faiss.IndexFlatIP(doc_vecs.shape[1])  # inner product on unit vectors == cosine similarity
index.add(doc_vecs)
_, found = index.search(q_vecs, 10)
print(f"semantic (MiniLM + faiss) precision@10: {precision_at_k(found, docs, queries):.3f}")

per_cat = {}
for c in sorted(set(queries.category)):
    sel = np.where(queries.category == c)[0]
    per_cat[c] = (
        precision_at_k(tfidf_top[sel], docs, queries.iloc[sel]),
        precision_at_k(found[sel], docs, queries.iloc[sel]),
    )
print(f"\n{'category':<12} {'TF-IDF':>7} {'MiniLM':>7}")
for c, (a, b) in per_cat.items():
    print(f"{c:<12} {a:>7.2f} {b:>7.2f}")

print("\nQuery: 'stabilise unreliable checks for payment retries'")
qv = st.encode(["stabilise unreliable checks for payment retries"], normalize_embeddings=True)
sims, ids = index.search(qv, 5)
for s, i in zip(sims[0], ids[0], strict=True):
    print(f"  {s:.3f}  {docs.message.iloc[i]}")

# %% [markdown]
# ## Part C — Exact vs approximate nearest neighbour search at 100,000 vectors

# %%
for label, kwargs in [("well-clustered (2000 clusters, noise 0.5)", {}),
                      ("diffuse (200 clusters, noise 0.7)", {"clusters": 200, "noise": 0.7})]:
    print(f"\n{label}")
    print(f"{'index':<38} {'build s':>8} {'ms/query':>9} {'recall@10':>10}")
    for r in ann_benchmark(**kwargs):
        print(f"{r.name:<38} {r.build_s:>8.1f} {r.query_ms:>9.3f} {r.recall_at_10:>10.3f}")
