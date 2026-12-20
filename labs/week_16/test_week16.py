import itertools
import math

import faiss
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from labs.week_13.bigram import CharVocab
from labs.week_14.gpt import GPT, GPTConfig
from labs.week_16.app import Services, create_app
from labs.week_16.decision import Scenario, decide
from labs.week_16.eval_gate import apply_thresholds
from labs.week_16.evals import (
    bootstrap_ci,
    hit_rate_at_k,
    is_refusal,
    lexical_faithfulness,
    lexical_support,
    ndcg_at_k,
    premise_windows,
    recall_at_k,
    reciprocal_rank,
    sentences,
)
from labs.week_16.golden_set import GOLDEN, GoldenItem, grade
from labs.week_16.rag import RAG, REFUSAL, build_messages
from labs.week_16.retrieval import (
    BM25Retriever,
    Chunk,
    _windows,
    chunk_fixed,
    chunk_markdown,
    markdown_sections,
    rrf,
)
from labs.week_16.vector_index import build, clustered_vectors, recall_vs_exact, set_search_param

DOC = """# Day 99 — Example

Intro words here.

## Learn

### Caching

The cache stores results.

```bash
# not a heading
echo hi
```

## Build

Run the thing.
"""

TOY = [
    Chunk("a.md", "A > uv", "A > uv\nuv lock --check fails when the lockfile is stale"),
    Chunk("b.md", "B > DVC", "B > DVC\nDVC stores files by content hash in a cache"),
    Chunk("c.md", "C > MLflow", "C > MLflow\nautolog captures parameters and metrics for you"),
]


# ---------------------------------------------------------------------- chunking


def test_markdown_sections_use_heading_paths_and_ignore_fenced_comments():
    sections = dict(markdown_sections(DOC))
    assert list(sections) == ["Day 99 — Example", "Day 99 — Example > Learn > Caching",
                              "Day 99 — Example > Build"]
    assert "# not a heading" in sections["Day 99 — Example > Learn > Caching"]


def test_windows_overlap_and_cover_every_word():
    words = [str(i) for i in range(23)]
    wins = _windows(words, size=10, overlap=3)
    assert [w[0] for w in wins] == ["0", "7", "14"]
    assert all(a[-3:] == b[:3] for a, b in itertools.pairwise(wins))
    assert {w for win in wins for w in win} == set(words)
    with pytest.raises(ValueError):
        _windows(words, size=3, overlap=3)


def test_chunkers():
    md = chunk_markdown(DOC, "x.md", max_words=150, min_words=3)
    assert all(c.text.startswith(c.heading + "\n") for c in md)
    assert [c.heading.split(" > ")[-1] for c in md] == ["Day 99 — Example", "Caching", "Build"]
    fixed = chunk_fixed(" ".join(["w"] * 400), "x.md", size=150, overlap=30)
    assert [len(c.text.split()) for c in fixed] == [150, 150, 150, 40]


# ---------------------------------------------------------------------- retrieval


def test_bm25_ranks_exact_term_match_first():
    hits = BM25Retriever(TOY).search("uv lock --check", 3)
    assert hits[0][0] == 0 and hits[0][1] > hits[1][1]


def test_rrf_by_hand():
    fused = dict(rrf([[1, 2, 3], [3, 1]], k=60))
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)
    assert fused[2] == pytest.approx(1 / 62)
    assert [i for i, _ in rrf([[1, 2, 3], [3, 1]], k=60)] == [1, 3, 2]


# ---------------------------------------------------------------------- metrics


def test_retrieval_metrics_by_hand():
    ranked, grades = [7, 3, 9, 1, 4], {3: 2, 4: 1, 8: 1}
    rel = set(grades)
    assert hit_rate_at_k(ranked, rel, 1) == 0 and hit_rate_at_k(ranked, rel, 2) == 1
    assert recall_at_k(ranked, rel, 5) == pytest.approx(2 / 3)
    assert reciprocal_rank(ranked, rel) == 0.5
    assert reciprocal_rank(ranked, rel, k=1) == 0.0
    dcg = 3 / math.log2(3) + 1 / math.log2(6)
    idcg = 3 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(ranked, grades, 5) == pytest.approx(dcg / idcg)
    assert ndcg_at_k([3, 4, 8], grades, 3) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        recall_at_k(ranked, set(), 5)


def test_bootstrap_ci_brackets_the_mean():
    x = [0, 1] * 20
    lo, hi = bootstrap_ci(x)
    assert lo < 0.5 < hi
    assert bootstrap_ci([1.0] * 10) == (1.0, 1.0)


def test_golden_grades_match_whole_word_starts():
    item = GoldenItem("t", "q?", "day-002-your-ml-workstation", ("uv",))
    src = "course/x/day-002-your-ml-workstation.md"
    assert grade(item, Chunk(src, "", "Install uv first")) == 2
    assert grade(item, Chunk(src, "", "the value of a variable")) == 1
    assert grade(item, Chunk("course/x/day-001-x.md", "", "uv")) == 0
    assert all(g.question.endswith("?") for g in GOLDEN)
    assert len({g.qid for g in GOLDEN}) == len(GOLDEN)


# ---------------------------------------------------------------------- generation checks


def test_sentences_and_refusals():
    assert sentences("DVC hashes files [1]. It caches them [2, 3].\nOk.") == [
        "DVC hashes files .", "It caches them ."]
    assert is_refusal("I don\u2019t know based on the course notes.")
    assert not is_refusal("Use the champion alias.")


def test_lexical_faithfulness():
    ctx = ["DVC stores each file in a cache named by its content hash."]
    assert lexical_support("DVC stores files by content hash.", ctx[0]) == pytest.approx(4 / 5)
    assert lexical_faithfulness("DVC stores file content hash. Kubernetes schedules pods.", ctx) == 0.5


def test_premise_windows():
    assert premise_windows("A b c. D e f. G h i. J k l.", 3) == ["A b c. D e f. G h i.",
                                                                   "D e f. G h i. J k l."]
    assert premise_windows("One sentence only.", 3) == ["One sentence only."]


def test_build_messages_numbers_and_truncates_passages():
    long = Chunk("course/d.md", "H", " ".join(["word"] * 300))
    msgs = build_messages("Q?", [TOY[0], long], max_words=50)
    user = msgs[1]["content"]
    assert msgs[0]["role"] == "system" and "[1] (source: a)" in user and "[2] (source: d)" in user
    assert user.count("word") == 50 and user.rstrip().endswith("Question: Q?")
    assert "(no passages retrieved)" in build_messages("Q?", [])[1]["content"]


class FakeRetriever:
    def __init__(self, score):
        self.chunks, self.score = TOY, score

    def search(self, query, k=10):
        return [(i, self.score - i) for i in range(min(k, len(TOY)))]


class FakeGenerator:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, max_new_tokens=80):
        self.calls += 1
        return "Use uv [1].", 42


def test_rag_retrieval_gate_refuses_without_calling_the_model():
    gen = FakeGenerator()
    low = RAG(FakeRetriever(-9.0), gen, k=2, min_score=-7.0).ask("speculative decoding?")
    assert low.gated and low.answer == REFUSAL and gen.calls == 0
    high = RAG(FakeRetriever(3.0), gen, k=2, min_score=-7.0).ask("uv?")
    assert not high.gated and high.answer == "Use uv [1]." and gen.calls == 1
    assert len(high.chunks) == 2


# ---------------------------------------------------------------------- vector indexes


def test_ann_indexes_against_exact_search():
    x = clustered_vectors(2_050, d=32, n_clusters=500, spread=1.2)
    xb, xq = x[:2_000], x[2_000:]
    faiss.omp_set_num_threads(1)
    _, exact = build("flat", xb).search(xq, 5)
    assert np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-5)
    ivf = build("ivf", xb, nlist=16)
    set_search_param(ivf, 16)                       # visit every list = exhaustive search
    assert recall_vs_exact(ivf.search(xq, 5)[1], exact) == 1.0
    set_search_param(ivf, 1)
    assert recall_vs_exact(ivf.search(xq, 5)[1], exact) < 1.0
    refined = build("ivfpq_refine", xb, nlist=16, m=8)
    set_search_param(refined, 16)
    assert recall_vs_exact(refined.search(xq, 5)[1], exact) >= 0.9


# ---------------------------------------------------------------------- decision helper


def test_decide_scenarios():
    assert decide(Scenario("s")).approaches == ["prompting"]
    docs = decide(Scenario("d", knowledge_needed=True, knowledge_changes_often=True,
                           corpus_tokens=10**6))
    assert docs.approaches == ["prompting", "RAG"]
    small = decide(Scenario("p", knowledge_needed=True, corpus_tokens=1_000, context_tokens=128_000))
    assert small.approaches == ["prompting"]
    assert decide(Scenario("f", behaviour_gap=True, labelled_examples=5_000)).approaches == [
        "prompting", "fine-tuning"]
    assert decide(Scenario("n", no_suitable_base_model=True, budget_gpu_hours=50_000)
                  ).approaches == ["pretraining"]


def test_apply_thresholds():
    checks = apply_thresholds({"a": 0.9, "b": 3.0}, [("a", ">=", 0.85), ("b", "<=", 2.0)])
    assert [c["passed"] for c in checks] == [True, False]


# ---------------------------------------------------------------------- service


class FakeRAG:
    def __init__(self):
        self.retriever = FakeRetriever(1.0)

    def ask(self, question, max_new_tokens=64):
        return RAG(self.retriever, FakeGenerator(), k=2).ask(question, max_new_tokens)


@pytest.fixture
def client():
    torch.manual_seed(0)
    vocab = CharVocab.from_text("ROMEO: abcdefghijklmnopqrstuvwxyz\n")
    gpt = GPT(GPTConfig(vocab_size=vocab.size, block_size=16, n_layer=1, n_head=2, d_model=16))
    services = Services({"bm25": BM25Retriever(TOY)}, FakeRAG(), gpt.eval(), vocab, {"chunks": 3})
    return TestClient(create_app(services))


def test_service_endpoints(client):
    health = client.get("/healthz").json()
    assert health["status"] == "ok" and health["retrievers"] == ["bm25"] and health["chunks"] == 3

    r = client.post("/search", json={"query": "content hash", "k": 2, "retriever": "bm25"})
    assert r.status_code == 200
    hits = r.json()["hits"]
    assert hits[0]["source"] == "b.md" and hits[0]["rank"] == 1 and len(hits) == 2
    assert not hits[0]["snippet"].startswith("B > DVC")        # heading header stripped
    assert client.post("/search", json={"query": "x", "retriever": "dense"}).status_code == 503

    a = client.post("/ask", json={"question": "Which tool?"}).json()
    assert a["answer"] == "Use uv [1]." and a["sources"] == ["a.md", "b.md"] and not a["gated"]

    g = client.post("/generate", json={"prompt": "ROMEO:", "max_new_tokens": 10, "seed": 1})
    assert g.status_code == 200 and g.json()["text"].startswith("ROMEO:")
    assert len(g.json()["text"]) == len("ROMEO:") + 10
    same = client.post("/generate", json={"prompt": "ROMEO:", "max_new_tokens": 10, "seed": 1})
    assert same.json()["text"] == g.json()["text"]


def test_service_rejects_bad_requests(client):
    assert client.post("/generate", json={"prompt": "{x}"}).status_code == 422
    assert client.post("/search", json={"query": "", "k": 2}).status_code == 422
    assert client.post("/search", json={"query": "x", "k": 50}).status_code == 422
    assert client.post("/ask", json={"question": "q", "max_new_tokens": 0}).status_code == 422
