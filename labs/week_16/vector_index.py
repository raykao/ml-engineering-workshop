"""Approximate nearest-neighbour (ANN) indexes with faiss, and how to measure them (Day 76)."""

from __future__ import annotations

import time

import faiss
import numpy as np


def clustered_vectors(n: int, d: int = 384, n_clusters: int = 200, spread: float = 1.0,
                      seed: int = 0) -> np.ndarray:
    """Unit vectors grouped around random centres: a stand-in for real embeddings, which are
    clustered by topic rather than uniform on the sphere. ``spread`` is the noise norm relative
    to the centre's (1.0 gives cosine similarity of about 0.5 within a cluster)."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_clusters, d)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    noise = rng.standard_normal((n, d)).astype(np.float32) * (spread / np.sqrt(d))
    x = centres[rng.integers(0, n_clusters, n)] + noise
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(x, dtype=np.float32)


def build(kind: str, xb: np.ndarray, **p) -> faiss.Index:
    """Build an inner-product index. kinds: flat, ivf, hnsw, ivfpq, ivfpq_refine (IVF-PQ
    candidates re-scored exactly against stored full vectors)."""
    d = xb.shape[1]
    if kind == "flat":
        index = faiss.IndexFlatIP(d)
    elif kind == "ivf":
        index = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, p.get("nlist", 256),
                                   faiss.METRIC_INNER_PRODUCT)
    elif kind == "ivfpq":
        index = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, p.get("nlist", 256), p.get("m", 48),
                                 8, faiss.METRIC_INNER_PRODUCT)
    elif kind == "ivfpq_refine":
        base = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, p.get("nlist", 256), p.get("m", 48),
                                8, faiss.METRIC_INNER_PRODUCT)
        index = faiss.IndexRefineFlat(base)
        index.k_factor = p.get("k_factor", 4)
    elif kind == "hnsw":
        index = faiss.IndexHNSWFlat(d, p.get("M", 32), faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = p.get("efConstruction", 64)
    else:
        raise ValueError(kind)
    if not index.is_trained:
        index.train(xb)
    index.add(xb)
    return index


def set_search_param(index: faiss.Index, value: int) -> None:
    """nprobe for IVF indexes (lists to visit), efSearch for HNSW (candidate list size)."""
    if isinstance(index, faiss.IndexHNSWFlat):
        index.hnsw.efSearch = value
    else:
        faiss.extract_index_ivf(index).nprobe = value


def recall_vs_exact(found: np.ndarray, exact: np.ndarray) -> float:
    """recall@k against exact search: the share of the true k nearest neighbours found."""
    k = exact.shape[1]
    return float(np.mean([len(set(f) & set(e)) / k for f, e in zip(found, exact)]))


def timed_search(index: faiss.Index, xq: np.ndarray, k: int, repeats: int = 3
                 ) -> tuple[np.ndarray, float]:
    """Neighbour ids and median milliseconds per query (searching the query batch at once)."""
    times, ids = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        _, ids = index.search(xq, k)
        times.append(time.perf_counter() - t0)
    return ids, float(np.median(times)) / len(xq) * 1e3


def index_bytes(index: faiss.Index) -> int:
    return int(faiss.serialize_index(index).nbytes)
