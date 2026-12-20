# %% [markdown]
# # Day 79 — Evaluating retrieval and generation: recall@k, MRR, faithfulness
#
# Score the Day 77 retrievers against a hand-built golden set of 24 answerable questions about
# the Month 1 notes (hit rate@k, recall@k, MRR, nDCG, with bootstrap intervals), look at what
# the numbers hide, then score generated answers for faithfulness with two CPU-only checks
# (lexical overlap and an NLI cross-encoder), correctness keywords and refusals.
#
#     uv run python labs/week_16/day_079_evals.py
#
# About 3-6 minutes on CPU (reranking and generation dominate).

# %%
import json
import time
from pathlib import Path

import faiss
import numpy as np
import torch

from labs.week_16.evals import (
    NLIJudge,
    bootstrap_ci,
    hit_rate_at_k,
    is_refusal,
    lexical_faithfulness,
    lexical_support,
    mentions_any,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from labs.week_16.golden_set import ANSWERABLE, GOLDEN, grade, relevance
from labs.week_16.rag import RAG, Generator
from labs.week_16.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RerankedRetriever,
    Reranker,
    load_chunks,
)

torch.set_num_threads(4)
faiss.omp_set_num_threads(4)
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# %% [markdown]
# ## Step 1 — The metrics on one ranking you can check by hand

# %%
ranked = [7, 3, 9, 1, 4]
grades = {3: 2, 4: 1, 8: 1}                # chunk 8 is relevant but was not retrieved
rel = set(grades)
print(f"ranking {ranked}, relevant {sorted(rel)} with grades {grades}")
print(f"  hit@1 {hit_rate_at_k(ranked, rel, 1):.0f}  hit@5 {hit_rate_at_k(ranked, rel, 5):.0f}  "
      f"recall@5 {recall_at_k(ranked, rel, 5):.3f}  RR {reciprocal_rank(ranked, rel):.3f}  "
      f"nDCG@5 {ndcg_at_k(ranked, grades, 5):.3f}")

# %% [markdown]
# ## Step 2 — Retrieval evals: 2 chunkings x 3 retrievers (+ reranking)

# %%
def evaluate(retriever, chunks, items, k_max=10):
    rows = []
    for item in items:
        grades = relevance(item, chunks)
        rel = {i for i, g in grades.items() if g == 2}      # binary metrics: "highly relevant"
        ids = [i for i, _ in retriever.search(item.question, k_max)]
        rows.append({"qid": item.qid, "hit@1": hit_rate_at_k(ids, rel, 1),
                     "hit@5": hit_rate_at_k(ids, rel, 5), "recall@5": recall_at_k(ids, rel, 5),
                     "MRR@10": reciprocal_rank(ids, rel, 10), "nDCG@10": ndcg_at_k(ids, grades, 10),
                     "top": ids[0], "n_relevant": len(rel)})
    return rows


metrics = ["hit@1", "hit@5", "recall@5", "MRR@10", "nDCG@10"]
results, systems = {}, {}
for strategy in ("fixed", "markdown"):
    chunks = load_chunks(strategy)
    bm25, dense = BM25Retriever(chunks), DenseRetriever(chunks)
    hybrid = HybridRetriever(bm25, dense)
    systems[strategy] = {"BM25": bm25, "dense": dense, "hybrid": hybrid}
    if strategy == "markdown":
        systems[strategy]["hybrid+rerank"] = RerankedRetriever(hybrid, Reranker(), candidates=20)
    for name, r in systems[strategy].items():
        t0 = time.perf_counter()
        results[(strategy, name)] = evaluate(r, chunks, ANSWERABLE)
        results[(strategy, name, "s")] = (time.perf_counter() - t0) / len(ANSWERABLE)

n_rel = [r["n_relevant"] for r in results[("markdown", "dense")]]
print(f"\n{len(ANSWERABLE)} answerable questions; grade-2 Markdown chunks per question: "
      f"median {int(np.median(n_rel))}, min {min(n_rel)}, max {max(n_rel)}")
print(f"\n{'chunks':9s} {'retriever':14s} " + " ".join(f"{m:>8s}" for m in metrics) + "   s/query")
for strategy, sys_ in systems.items():
    for name in sys_:
        rows = results[(strategy, name)]
        vals = " ".join(f"{np.mean([r[m] for r in rows]):8.3f}" for m in metrics)
        print(f"{strategy:9s} {name:14s} {vals}   {results[(strategy, name, 's')]:7.3f}")

print("\n95% bootstrap intervals for MRR@10 (Markdown chunks):")
for name in systems["markdown"]:
    rr = [r["MRR@10"] for r in results[("markdown", name)]]
    lo, hi = bootstrap_ci(rr)
    print(f"  {name:14s} {np.mean(rr):.3f}  [{lo:.3f}, {hi:.3f}]")
diff = [a["MRR@10"] - b["MRR@10"] for a, b in zip(results[("markdown", "dense")],
                                                  results[("markdown", "BM25")])]
lo, hi = bootstrap_ci(diff)
print(f"  paired difference dense - BM25: {np.mean(diff):+.3f}  [{lo:+.3f}, {hi:+.3f}]")

# %% [markdown]
# ## Step 3 — What the numbers hide: per-question misses and unjudged chunks

# %%
md = load_chunks("markdown")
print("\nquestions where hybrid+rerank's top chunk is not grade 2 (gold file + key phrase):")
for row in results[("markdown", "hybrid+rerank")]:
    if row["hit@1"] == 0:
        item = next(g for g in GOLDEN if g.qid == row["qid"])
        c = md[row["top"]]
        print(f"  {item.qid} (gold: {item.source[4:7]}) top: {c.short_source[4:7]} "
              f"'{c.heading.split(' > ')[-1][:40]}' grade {grade(item, c)}")
q16 = next(g for g in GOLDEN if g.qid == "q16")
top = md[results[("markdown", "hybrid+rerank")][15]["top"]]
print(f"\n{q16.qid}: {q16.question}\n  top chunk ({top.short_source}): {top.text[:260]} ...")

# %% [markdown]
# ## Step 4 — Generation evals: faithfulness, correctness, refusals

# %%
gen = Generator()
judge = NLIJudge()
rag = RAG(systems["markdown"]["hybrid+rerank"], gen, k=3, min_score=-7.0)
qids = ("q02", "q07", "q08", "q09", "q12", "q16", "q25", "q26")
records = []
print(f"\n{'qid':4s} {'gen s':>6s} {'lexical':>8s} {'NLI':>6s} {'keywords':>9s} {'refused':>8s}  answer")
for item in (g for g in GOLDEN if g.qid in qids):
    a = rag.ask(item.question, max_new_tokens=64)
    ctx = [c.text for c in a.chunks]
    rec = {"qid": item.qid, "answerable": item.source is not None, "answer": a.answer,
           "refused": is_refusal(a.answer), "gated": a.gated, "generate_s": round(a.generate_s, 1),
           "lexical": lexical_faithfulness(a.answer, ctx),
           "nli": judge.faithfulness(a.answer, ctx) if not a.gated else 1.0,
           "keywords": mentions_any(a.answer, item.answer_keywords) if item.source else None}
    records.append(rec)
    kw = "-" if rec["keywords"] is None else str(rec["keywords"])
    print(f"{item.qid:4s} {a.generate_s:6.1f} {rec['lexical']:8.2f} {rec['nli']:6.2f} {kw:>9s} "
          f"{rec['refused']!s:>8s}  {a.answer[:70].replace(chr(10), ' ')}")

ans = [r for r in records if r["answerable"]]
una = [r for r in records if not r["answerable"]]
print(f"\nanswerable: mean lexical faithfulness {np.mean([r['lexical'] for r in ans]):.2f}, "
      f"mean NLI faithfulness {np.mean([r['nli'] for r in ans]):.2f}, "
      f"keyword correctness {np.mean([r['keywords'] for r in ans]):.2f}, "
      f"wrongly refused {sum(r['refused'] for r in ans)}/{len(ans)}")
print(f"unanswerable: correctly refused {sum(r['refused'] for r in una)}/{len(una)}")
(OUT / "day079_generation.json").write_text(json.dumps(records, indent=2))

worst = min(ans, key=lambda r: r["nli"])
item = next(g for g in GOLDEN if g.qid == worst["qid"])
a = rag.ask(item.question, max_new_tokens=64)
print(f"\nsentence-level view of the least-supported answer ({item.qid}):")
ctx = [c.text for c in a.chunks]
whole = dict(judge.sentence_scores(a.answer, ctx, window=None))
for s, p in judge.sentence_scores(a.answer, ctx):
    print(f"  NLI windows {p:.2f} (whole chunks {whole[s]:.2f})  "
          f"lexical {lexical_support(s, ' '.join(ctx)):.2f}  {s[:90]}")

# %% [markdown]
# ## Step 5 — When the two faithfulness checks disagree

# %%
context = [md[i].text for i, _ in systems["markdown"]["dense"].search(GOLDEN[8].question, 3)]
claims = {
    "copied": "DVC stores each file in its cache under a name derived from a hash of its content.",
    "paraphrased": "Identical data is saved only once because files are addressed by a checksum.",
    "negated": "DVC does not store files under a name derived from a hash of their content.",
    "unsupported": "DVC compresses every file with gzip before uploading it to S3.",
}
print(f"\ncontext: top-3 dense chunks for {GOLDEN[8].qid} ('{GOLDEN[8].question}')")
for kind, claim in claims.items():
    lex = lexical_support(claim, " ".join(context))
    whole = max(judge.entailment(context, claim))
    windowed = max(judge.entailment(judge.premises(context), claim))
    print(f"  {kind:12s} lexical {lex:.2f}  NLI whole chunks {whole:.2f}  "
          f"3-sentence windows {windowed:.2f}  {claim}")
