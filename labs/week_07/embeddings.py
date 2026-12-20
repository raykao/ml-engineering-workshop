"""Embeddings for Day 33: entity embeddings for CI categoricals, commit-message search with faiss."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from labs.week_05.tabular import TabularData
from labs.week_05.train import MLP, evaluate, fit, seed_everything

CAT_COLS = ["repo", "language", "runner_os", "branch_type"]
UNK = 0  # index reserved for "category never seen in training"


# ---------------------------------------------------------------- entity embeddings
@dataclass
class CatEncoder:
    """Maps category strings to integer ids. Id 0 is reserved for unknown categories."""

    vocab: dict[str, dict[str, int]]

    @classmethod
    def fit(cls, df: pd.DataFrame, cols: list[str] = CAT_COLS) -> CatEncoder:
        return cls({c: {v: i + 1 for i, v in enumerate(sorted(df[c].unique()))} for c in cols})

    @property
    def cardinalities(self) -> list[int]:
        return [len(v) + 1 for v in self.vocab.values()]

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cols = [df[c].map(self.vocab[c]).fillna(UNK).astype(np.int64).to_numpy() for c in self.vocab]
        return np.stack(cols, axis=1)


def n_numeric(data: TabularData) -> int:
    return sum(name.startswith("num__") for name in data.feature_names)


def pack(data: TabularData, enc: CatEncoder, split: str, unk_rate: float = 0.0, seed: int = 0) -> np.ndarray:
    """One float32 matrix: numeric columns first, then the integer category ids (as floats)."""
    k = n_numeric(data)
    x = getattr(data, f"x_{split}")[:, :k]
    codes = enc.transform(getattr(data, f"{split}_df"))
    if unk_rate > 0:
        mask = np.random.default_rng(seed).random(codes.shape) < unk_rate
        codes = np.where(mask, UNK, codes)
    return np.hstack([x, codes.astype(np.float32)]).astype(np.float32)


class EntityMLP(nn.Module):
    """Numeric features + one learned embedding table per categorical column -> MLP -> logit."""

    def __init__(self, n_num: int, cardinalities: list[int], hidden: tuple[int, ...] = (64, 32)):
        super().__init__()
        self.n_num = n_num
        self.tables = nn.ModuleList(nn.Embedding(c, min(50, (c + 1) // 2)) for c in cardinalities)
        width = n_num + sum(t.embedding_dim for t in self.tables)
        self.mlp = MLP(width, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        num, cats = x[:, : self.n_num], x[:, self.n_num :].long()
        embedded = [table(cats[:, i]) for i, table in enumerate(self.tables)]
        return self.mlp(torch.cat([num, *embedded], dim=1))


def one_hot_equivalence(num_categories: int = 12, dim: int = 6) -> float:
    """Largest difference between nn.Embedding(i) and one_hot(i) @ W. Should be ~0."""
    torch.manual_seed(0)
    emb = nn.Embedding(num_categories, dim)
    ids = torch.randint(0, num_categories, (100,))
    via_lookup = emb(ids)
    via_matmul = nn.functional.one_hot(ids, num_categories).float() @ emb.weight
    return (via_lookup - via_matmul).abs().max().item()


def train_entity(
    data: TabularData, enc: CatEncoder, seed: int = 0, unk_rate: float = 0.0, epochs: int = 40
) -> tuple[EntityMLP, float, float]:
    """Returns (model, test_auc, test_loss). Early stopping on validation loss, as on Day 27."""
    seed_everything(seed)
    model = EntityMLP(n_numeric(data), enc.cardinalities)
    train = (pack(data, enc, "train", unk_rate, seed), data.y_train, pack(data, enc, "val"), data.y_val)
    fit(model, train, epochs=epochs, patience=6, seed=seed)
    loss, auc = evaluate(model, pack(data, enc, "test"), data.y_test)
    return model, auc, loss


def train_one_hot(data: TabularData, seed: int = 0, epochs: int = 40) -> tuple[float, float]:
    seed_everything(seed)
    model = MLP(data.n_features)
    fit(model, (data.x_train, data.y_train, data.x_val, data.y_val), epochs=epochs, patience=6, seed=seed)
    loss, auc = evaluate(model, data.x_test, data.y_test)
    return auc, loss


def cosine_neighbours(weight: torch.Tensor, labels: list[str], k: int = 2) -> dict[str, list[str]]:
    w = nn.functional.normalize(weight.detach(), dim=1)
    sim = w @ w.T
    sim.fill_diagonal_(-1)
    return {labels[i]: [labels[j] for j in sim[i].topk(k).indices.tolist()] for i in range(len(labels))}


# ---------------------------------------------------------------- synthetic commit messages
CATEGORIES = {
    "bugfix": [
        "fix crash in {thing}", "resolve null pointer error in {thing}", "patch bug causing {thing} to fail",
        "hotfix: {thing} returns wrong result", "correct off-by-one in {thing}",
    ],
    "feature": [
        "add support for {thing}", "introduce new {thing} endpoint", "implement {thing} for users",
        "feat: ship {thing}", "enable {thing} behind a flag",
    ],
    "docs": [
        "document how {thing} works", "update README section on {thing}", "add examples for {thing} to the guide",
        "docs: clarify {thing} configuration", "write a tutorial about {thing}",
    ],
    "dependency": [
        "bump library used by {thing}", "upgrade dependency of {thing} to latest version",
        "chore: update packages for {thing}", "renovate: pin versions for {thing}", "security update to {thing} requirements",
    ],
    "performance": [
        "speed up {thing}", "reduce latency of {thing}", "optimize memory usage in {thing}",
        "perf: cache results of {thing}", "make {thing} faster by batching",
    ],
    "refactor": [
        "refactor {thing} into smaller modules", "clean up {thing} code", "rename helpers in {thing}",
        "simplify control flow of {thing}", "extract shared logic from {thing}",
    ],
    "test": [
        "add unit tests for {thing}", "increase test coverage of {thing}", "fix flaky test around {thing}",
        "test: cover edge cases in {thing}", "add integration test for {thing}",
    ],
    "ci": [
        "update workflow for {thing}", "ci: speed up pipeline building {thing}", "change build matrix used by {thing}",
        "cache dependencies when building {thing}", "add lint step to the {thing} job",
    ],
}
THINGS = [
    "login flow", "payment retries", "search index", "cart totals", "email notifications", "rate limiting",
    "file uploads", "user profile page", "order history", "inventory sync", "audit logging", "session tokens",
]
SCOPES = ["api", "web", "worker", "infra", "billing", "auth", "ui", "core"]
# Paraphrases written with deliberately different words than the templates above.
QUERY_TEMPLATES = {
    "bugfix": ["repair the broken behaviour of {thing}", "stop {thing} from blowing up", "address a defect affecting {thing}"],
    "feature": ["new capability for {thing}", "let people use {thing}", "launch {thing} functionality"],
    "docs": ["explain {thing} to readers", "write guidance for {thing}", "improve the manual for {thing}"],
    "dependency": ["move {thing} to newer third-party releases", "refresh external libraries of {thing}", "version bump for {thing} requirements"],
    "performance": ["make {thing} quicker and lighter", "lower the response time of {thing}", "trim resource consumption of {thing}"],
    "refactor": ["restructure {thing} internals", "tidy up the implementation of {thing}", "reorganise {thing} without changing behaviour"],
    "test": ["verify {thing} with automated checks", "improve how well {thing} is tested", "stabilise unreliable checks for {thing}"],
    "ci": ["tweak the automation that builds {thing}", "speed up the build job for {thing}", "modify the delivery pipeline of {thing}"],
}


def make_commit_messages(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        category = rng.choice(list(CATEGORIES))
        thing = rng.choice(THINGS)
        message = rng.choice(CATEGORIES[category]).format(thing=thing)
        if rng.random() < 0.7:  # realistic noise: scope prefixes and PR numbers make messages unique
            message = f"[{rng.choice(SCOPES)}] {message} (#{rng.randint(100, 9999)})"
        rows.append({"message": message, "category": category, "thing": thing})
    return pd.DataFrame(rows)


def make_queries(seed: int = 1) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = [
        {"query": rng.choice(QUERY_TEMPLATES[c]).format(thing=t), "category": c, "thing": t}
        for c in CATEGORIES
        for t in THINGS
    ]
    return pd.DataFrame(rows)


def precision_at_k(retrieved: np.ndarray, docs: pd.DataFrame, queries: pd.DataFrame, k: int = 10) -> float:
    """Share of the top-k hits whose (category, thing) matches the query's intent."""
    hits = []
    for qi, ids in enumerate(retrieved[:, :k]):
        want = (queries.category.iloc[qi], queries.thing.iloc[qi])
        hits.append(np.mean([(docs.category.iloc[i], docs.thing.iloc[i]) == want for i in ids]))
    return float(np.mean(hits))


# ---------------------------------------------------------------- faiss benchmark
def clustered_vectors(
    n: int, dim: int = 384, clusters: int = 2000, noise: float = 0.5, seed: int = 0
) -> np.ndarray:
    """Unit vectors grouped around random centres: crude stand-in for real embeddings."""
    rng = np.random.default_rng(seed)
    centres = np.random.default_rng(0).normal(size=(clusters, dim)).astype(np.float32)
    x = centres[rng.integers(0, clusters, n)] + noise * rng.normal(size=(n, dim)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@dataclass
class AnnResult:
    name: str
    build_s: float
    query_ms: float
    recall_at_10: float


def ann_benchmark(
    n: int = 100_000,
    n_queries: int = 500,
    m: int = 32,
    ef_searches: tuple[int, ...] = (16, 64, 256),
    clusters: int = 2000,
    noise: float = 0.5,
) -> list[AnnResult]:
    """Exact (flat) vs HNSW (hierarchical navigable small world) index on `n` unit vectors."""
    import faiss

    x = clustered_vectors(n, clusters=clusters, noise=noise)
    q = clustered_vectors(n_queries, clusters=clusters, noise=noise, seed=7)
    flat = faiss.IndexFlatIP(x.shape[1])
    t = time.perf_counter()
    flat.add(x)
    flat_build = time.perf_counter() - t
    t = time.perf_counter()
    _, truth = flat.search(q, 10)
    flat_ms = (time.perf_counter() - t) / n_queries * 1000

    hnsw = faiss.IndexHNSWFlat(x.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 100
    t = time.perf_counter()
    hnsw.add(x)
    hnsw_build = time.perf_counter() - t
    out = [AnnResult("IndexFlatIP (exact)", flat_build, flat_ms, 1.0)]
    for ef in ef_searches:
        hnsw.hnsw.efSearch = ef
        t = time.perf_counter()
        _, found = hnsw.search(q, 10)
        ms = (time.perf_counter() - t) / n_queries * 1000
        recall = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, truth, strict=True)]))
        out.append(AnnResult(f"IndexHNSWFlat (M={m}, efSearch={ef})", hnsw_build, ms, recall))
    return out
