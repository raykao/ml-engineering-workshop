"""The Month 4 capstone's evaluation gate: retrieval, generation and tiny-GPT checks (Day 80).

``run_gate(services)`` measures the shipped system against the golden set and compares each
metric with a threshold. Thresholds sit a margin below the reference run, so a regression fails
the gate but normal noise does not. They were set by looking at that run, which makes them a
regression guard, not evidence of quality: re-derive them when the golden set grows.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field

import numpy as np

from labs.week_16.evals import (
    NLIJudge,
    hit_rate_at_k,
    is_refusal,
    mentions_any,
    reciprocal_rank,
)
from labs.week_16.golden_set import ANSWERABLE, GOLDEN, relevance

GEN_QIDS = ("q02", "q07", "q08", "q09", "q12", "q16", "q25", "q26")

# (metric, comparison, threshold)
THRESHOLDS: list[tuple[str, str, float]] = [
    ("search_dense_hit@5", ">=", 0.85),
    ("search_dense_mrr@10", ">=", 0.70),
    ("ask_retrieval_hit@5", ">=", 0.85),
    ("ask_unanswerable_refusal_rate", ">=", 1.0),
    ("ask_wrong_refusals", "<=", 1),
    ("ask_keyword_correctness", ">=", 0.5),
    ("ask_nli_faithfulness", ">=", 0.5),
    ("search_p50_ms", "<=", 250.0),
    ("tiny_gpt_val_loss", "<=", 1.80),
]


@dataclass
class GateResult:
    metrics: dict[str, float]
    checks: list[dict] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c["passed"] for c in self.checks)

    def report(self) -> str:
        lines = ["| check | value | threshold | result |", "| --- | --- | --- | --- |"]
        for c in self.checks:
            lines.append(f"| {c['metric']} | {c['value']:.3f} | {c['op']} {c['threshold']} | "
                         f"{'PASS' if c['passed'] else 'FAIL'} |")
        return "\n".join(lines)


def compare(value: float, op: str, threshold: float) -> bool:
    return value >= threshold if op == ">=" else value <= threshold


def apply_thresholds(metrics: dict[str, float],
                     thresholds: list[tuple[str, str, float]] = THRESHOLDS) -> list[dict]:
    return [{"metric": m, "value": float(metrics[m]), "op": op, "threshold": t,
             "passed": compare(float(metrics[m]), op, t)} for m, op, t in thresholds]


def retrieval_metrics(retriever, k: int = 10) -> tuple[float, float, list[float]]:
    hits, rrs, times = [], [], []
    for item in ANSWERABLE:
        rel = {i for i, g in relevance(item, retriever.chunks).items() if g == 2}
        t0 = time.perf_counter()
        ids = [i for i, _ in retriever.search(item.question, k)]
        times.append((time.perf_counter() - t0) * 1e3)
        hits.append(hit_rate_at_k(ids, rel, 5))
        rrs.append(reciprocal_rank(ids, rel, k))
    return float(np.mean(hits)), float(np.mean(rrs)), times


def run_gate(services, judge: NLIJudge | None = None, tiny_gpt_val_loss: float | None = None,
             max_new_tokens: int = 64) -> GateResult:
    m: dict[str, float] = {}
    hit5, mrr, times = retrieval_metrics(services.retrievers["dense"])
    m["search_dense_hit@5"], m["search_dense_mrr@10"] = hit5, mrr
    m["search_p50_ms"] = statistics.median(times)
    m["ask_retrieval_hit@5"], m["ask_retrieval_mrr@10"], _ = retrieval_metrics(services.rag.retriever)

    judge = judge or NLIJudge()
    records = []
    for item in (g for g in GOLDEN if g.qid in GEN_QIDS):
        a = services.rag.ask(item.question, max_new_tokens=max_new_tokens)
        ctx = [c.text for c in a.chunks]
        records.append({
            "qid": item.qid, "question": item.question, "answerable": item.source is not None,
            "answer": a.answer, "sources": [c.short_source for c in a.chunks], "gated": a.gated,
            "refused": is_refusal(a.answer), "generate_s": round(a.generate_s, 2),
            "nli": judge.faithfulness(a.answer, ctx) if not is_refusal(a.answer) else None,
            "keywords": mentions_any(a.answer, item.answer_keywords) if item.source else None,
        })
    ans = [r for r in records if r["answerable"]]
    una = [r for r in records if not r["answerable"]]
    m["ask_unanswerable_refusal_rate"] = float(np.mean([r["refused"] for r in una]))
    m["ask_wrong_refusals"] = float(sum(r["refused"] for r in ans))
    m["ask_keyword_correctness"] = float(np.mean([r["keywords"] for r in ans]))
    m["ask_nli_faithfulness"] = float(np.mean([r["nli"] for r in ans if r["nli"] is not None]))
    m["ask_p50_generate_s"] = statistics.median(r["generate_s"] for r in ans)
    if tiny_gpt_val_loss is None:
        from labs.week_14.train import CHECKPOINT_DIR
        tiny_gpt_val_loss = json.loads((CHECKPOINT_DIR / "training.json").read_text())["final_val_loss"]
    m["tiny_gpt_val_loss"] = float(tiny_gpt_val_loss)
    return GateResult(m, apply_thresholds(m), records)
