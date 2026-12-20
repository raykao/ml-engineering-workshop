"""Chunking, sparse (BM25) and dense retrieval, hybrid fusion and reranking (Days 76-80).

Everything runs on CPU. The default corpus is Month 1 of this course (21 Markdown files), which
is complete and stable, so retrieval results are reproducible while later months are written.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from labs.week_13.corpus import load_course_markdown

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
CORPUS_GLOB = "course/month-01-foundations/**/*.md"
CACHE = Path(__file__).resolve().parent / "output" / "cache"

_STOPWORD_TEXT = (
    "a an and are as at be but by can do does for from has have how i if in into is it its of on or "
    "our should so than that the their then there these this to was we what when where which who "
    "why will with you your"
)
STOPWORDS = frozenset(_STOPWORD_TEXT.split())


@dataclass(frozen=True)
class Chunk:
    source: str      # repository-relative path
    heading: str     # "Document title > Section" for Markdown-aware chunks, "" for fixed windows
    text: str        # the text that is embedded, indexed and shown to the generator

    @property
    def short_source(self) -> str:
        return Path(self.source).stem


# ------------------------------------------------------------------------------------ chunking


def _windows(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if size <= overlap:
        raise ValueError("size must be larger than overlap")
    if len(words) <= size:
        return [words] if words else []
    step = size - overlap
    out = [words[i:i + size] for i in range(0, len(words) - overlap, step)]
    return [w for w in out if w]


def chunk_fixed(text: str, source: str, size: int = 150, overlap: int = 30) -> list[Chunk]:
    """Fixed-size word windows that ignore document structure."""
    return [Chunk(source, "", " ".join(w)) for w in _windows(text.split(), size, overlap)]


def markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown into (heading path, body) sections at #, ## and ### headings.

    Lines inside ``` fences are never treated as headings (``# comment`` in a code block is not
    a section).
    """
    title, h2, h3 = "", "", ""
    sections: list[tuple[str, list[str]]] = [("", [])]
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else re.match(r"^(#{1,3}) (.+)", line)
        if m:
            level, name = len(m.group(1)), m.group(2).strip()
            if level == 1:
                title, h2, h3 = name, "", ""
            elif level == 2:
                h2, h3 = name, ""
            else:
                h3 = name
            sections.append((" > ".join(x for x in (title, h2, h3) if x), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(body).strip()) for h, body in sections if "\n".join(body).strip()]


def chunk_markdown(text: str, source: str, max_words: int = 150, overlap: int = 30,
                   min_words: int = 12) -> list[Chunk]:
    """Heading-aware chunks: one per section, long sections split into overlapping windows.

    Each chunk starts with its heading path ("contextual chunk header"), so a window from the
    middle of a section still says what it is about.
    """
    chunks = []
    for heading, body in markdown_sections(text):
        for words in _windows(body.split(), max_words, overlap):
            if len(words) >= min_words:
                chunks.append(Chunk(source, heading, f"{heading}\n{' '.join(words)}"))
    return chunks


def load_chunks(strategy: str = "markdown", pattern: str = CORPUS_GLOB, **kwargs) -> list[Chunk]:
    docs = load_course_markdown(pattern)
    fn = {"markdown": chunk_markdown, "fixed": chunk_fixed}[strategy]
    return [c for path, text in docs.items() for c in fn(text, path, **kwargs)]


# ----------------------------------------------------------------------------------- retrievers


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25Retriever:
    """Okapi BM25 over the chunks' words (k1 = 1.5, b = 0.75, rank-bm25's defaults)."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


_models: dict[str, object] = {}


def embedder(name: str = EMBED_MODEL):
    from sentence_transformers import SentenceTransformer

    if name not in _models:
        _models[name] = SentenceTransformer(name, device="cpu")
    return _models[name]


def embed(texts: list[str], name: str = EMBED_MODEL, cache: bool = True) -> np.ndarray:
    """L2-normalised float32 embeddings, cached on disk by content hash."""
    key = hashlib.sha256((name + "\x00" + "\x00".join(texts)).encode()).hexdigest()[:16]
    path = CACHE / f"emb_{key}.npy"
    if cache and path.exists():
        return np.load(path)
    vecs = embedder(name).encode(texts, batch_size=64, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)
    vecs = np.ascontiguousarray(vecs, dtype=np.float32)
    if cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
    return vecs


class DenseRetriever:
    """Exact inner-product search over normalised embeddings (= cosine similarity)."""

    def __init__(self, chunks: list[Chunk], name: str = EMBED_MODEL) -> None:
        self.chunks, self.name = chunks, name
        self.vectors = embed([c.text for c in chunks], name)
        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.index.add(self.vectors)

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        q = embed([query], self.name, cache=False)
        scores, ids = self.index.search(q, k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank), rank from 1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class HybridRetriever:
    """BM25 and dense candidates fused with RRF. Scores are not comparable, ranks are."""

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, depth: int = 50) -> None:
        self.bm25, self.dense, self.depth = bm25, dense, depth
        self.chunks = bm25.chunks

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        lists = [[i for i, _ in r.search(query, self.depth)] for r in (self.bm25, self.dense)]
        return rrf(lists)[:k]


class Reranker:
    """A cross-encoder reads (query, passage) together and scores relevance directly."""

    def __init__(self, name: str = RERANK_MODEL) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(name, device="cpu")

    def rerank(self, query: str, chunks: list[Chunk], ids: list[int], k: int = 5
               ) -> list[tuple[int, float]]:
        scores = self.model.predict([(query, chunks[i].text) for i in ids], show_progress_bar=False)
        order = np.argsort(-np.asarray(scores), kind="stable")[:k]
        return [(ids[j], float(scores[j])) for j in order]


class RerankedRetriever:
    """First stage (any retriever) for recall, cross-encoder for precision at the top."""

    def __init__(self, first: object, reranker: Reranker, candidates: int = 20) -> None:
        self.first, self.reranker, self.candidates = first, reranker, candidates
        self.chunks = first.chunks

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        ids = [i for i, _ in self.first.search(query, self.candidates)]
        return self.reranker.rerank(query, self.chunks, ids, k)
