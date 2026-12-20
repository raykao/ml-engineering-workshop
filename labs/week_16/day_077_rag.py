# %% [markdown]
# # Day 77 — Retrieval-augmented generation (RAG): chunking, retrieval, reranking
#
# Build a RAG system over this course's own Month 1 notes: compare two chunking strategies,
# four retrievers (BM25, dense, hybrid with reciprocal rank fusion, hybrid + cross-encoder
# reranking), then generate grounded, cited answers with SmolLM2-360M-Instruct on CPU and
# compare them with the same model answering "closed book".
#
#     uv run python labs/week_16/day_077_rag.py
#
# About 3-6 minutes on CPU (most of it is generation).

# %%
import statistics
import time
from pathlib import Path

import faiss
import torch

from labs.week_16.golden_set import GOLDEN
from labs.week_16.rag import RAG, Generator, build_messages
from labs.week_16.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RerankedRetriever,
    Reranker,
    embedder,
    load_chunks,
)

torch.set_num_threads(4)
faiss.omp_set_num_threads(4)
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# %% [markdown]
# ## Step 1 — Chunking: fixed windows vs Markdown-aware sections

# %%
tok = embedder().tokenizer
for strategy in ("fixed", "markdown"):
    chunks = load_chunks(strategy)
    words = [len(c.text.split()) for c in chunks]
    tokens = [len(tok.tokenize(c.text)) for c in chunks]
    over = sum(t > 256 for t in tokens) / len(tokens)
    print(f"{strategy:9s}: {len(chunks):4d} chunks, words mean {statistics.mean(words):5.1f} "
          f"max {max(words):3d}; MiniLM tokens median {statistics.median(tokens):5.1f} "
          f"max {max(tokens):3d}; {over:5.1%} longer than 256 tokens (truncated when embedded)")

fixed, md = load_chunks("fixed"), load_chunks("markdown")
example_fixed = next(c for c in fixed if "Why Git isn't enough" in c.text)
example_md = next(c for c in md if c.heading.endswith("Why Git isn't enough for data"))
print("\nA fixed window that contains the 'Why Git isn't enough for data' heading:")
print("  " + example_fixed.text[:330].replace("\n", " ") + " ...")
print("\nThe Markdown-aware chunk for the same section (heading path first):")
print("  " + example_md.text[:330].replace("\n", " | ", 1) + " ...")

# %% [markdown]
# ## Step 2 — Four retrievers on three kinds of question

# %%
t0 = time.perf_counter()
bm25 = BM25Retriever(md)
t_bm25 = time.perf_counter() - t0
t0 = time.perf_counter()
dense = DenseRetriever(md)
t_dense = time.perf_counter() - t0
hybrid = HybridRetriever(bm25, dense)
reranked = RerankedRetriever(hybrid, Reranker(), candidates=20)
print(f"\nBM25 index built in {t_bm25:.2f} s; dense index in {t_dense:.2f} s "
      f"(embeddings cached by Day 76)")

retrievers = {"BM25": bm25, "dense": dense, "hybrid": hybrid, "hybrid+rerank": reranked}
queries = [
    ("paraphrase", GOLDEN[6].question),          # q07: autologging, no shared keywords
    ("exact term", "uv lock --check"),           # a command name: lexical match matters
    ("vague", "what does dvc repro do"),
]
for kind, q in queries:
    print(f"\n[{kind}] Q: {q}")
    for name, r in retrievers.items():
        t0 = time.perf_counter()
        hits = r.search(q, 3)
        ms = (time.perf_counter() - t0) * 1e3
        tops = "; ".join(f"{md[i].short_source[4:7]}:{md[i].heading.split(' > ')[-1][:28]}"
                         for i, _ in hits)
        print(f"  {name:13s} {ms:7.0f} ms  {tops}")

# %% [markdown]
# ## Step 3 — Generate grounded answers (and compare with closed book)

# %%
t0 = time.perf_counter()
gen = Generator()
print(f"\ngenerator {gen.name} loaded in {time.perf_counter() - t0:.1f} s "
      f"({sum(p.numel() for p in gen.model.parameters()) / 1e6:.0f}M parameters, fp32)")
rag = RAG(hybrid, gen, k=3)

msgs = build_messages(GOLDEN[7].question, [md[i] for i, _ in hybrid.search(GOLDEN[7].question, 3)])
print("\n--- the user message the model sees (first 700 characters) ---")
print(msgs[1]["content"][:700] + " ...")

results = []
for item in (GOLDEN[7], GOLDEN[11], GOLDEN[24]):   # q08 alias, q12 bootstrap, q25 unanswerable
    a = rag.ask(item.question, max_new_tokens=80)
    results.append(a)
    print(f"\nQ ({item.qid}): {item.question}")
    print(f"  retrieved: {[c.short_source[4:7] + ':' + c.heading.split(' > ')[-1][:24] for c in a.chunks]}")
    print(f"  prompt {a.prompt_tokens} tokens; retrieve {a.retrieve_s * 1e3:.0f} ms; "
          f"generate {a.generate_s:.1f} s")
    print(f"  RAG answer: {a.answer}")

for item in (GOLDEN[7], GOLDEN[24]):
    t0 = time.perf_counter()
    cb = rag.closed_book(item.question, max_new_tokens=80)
    print(f"\nclosed book ({item.qid}, {time.perf_counter() - t0:.1f} s): {cb}")

# %% [markdown]
# ## Step 4 — Don't ask a 360M model to decide whether to refuse: gate on retrieval
#
# The cross-encoder's top score is a usable "is the answer in the corpus?" signal. -7.0 is chosen
# by looking at this course's questions, so it is tuned on the same data it is shown on: in a
# real system, choose it on a held-out set and monitor it.

# %%
gated = RAG(reranked, gen, k=3, min_score=-7.0)
for item in (GOLDEN[24], GOLDEN[25], GOLDEN[7]):    # q25, q26 unanswerable; q08 answerable
    a = gated.ask(item.question, max_new_tokens=80)
    top = reranked.search(item.question, 1)[0][1]
    print(f"\nQ ({item.qid}): {item.question}\n  top rerank score {top:.2f}; gated={a.gated}; "
          f"generate {a.generate_s:.1f} s")
    print(f"  answer: {a.answer}")
    results.append(a)

(OUT / "day077_answers.txt").write_text(
    "\n\n".join(f"Q: {a.question}\nA: {a.answer}\nSources: "
                + ", ".join(c.short_source for c in a.chunks) for a in results) + "\n")
print(f"\nanswers written to {OUT / 'day077_answers.txt'}")
