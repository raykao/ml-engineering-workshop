"""Month 4 capstone service: semantic search + RAG over the course notes, and the tiny GPT (Day 80).

    uv run uvicorn labs.week_16.app:app --port 18480

Endpoints: GET /healthz, POST /search, POST /ask, POST /generate. Models load once at start-up
(FastAPI lifespan). Tests build the app with ``create_app(services)`` and fake services.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

MIN_RERANK_SCORE = -7.0          # Day 77/79: below this, the corpus probably lacks the answer


@dataclass
class Services:
    retrievers: dict[str, object]            # name -> object with .chunks and .search(q, k)
    rag: object | None = None                # labs.week_16.rag.RAG (or a fake in tests)
    gpt: object | None = None                # labs.week_14.gpt.GPT
    vocab: object | None = None              # labs.week_13.bigram.CharVocab
    info: dict = field(default_factory=dict)

    @classmethod
    def load(cls, generator: bool = True) -> Services:
        from labs.week_14.train import train_or_load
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
        chunks = load_chunks("markdown")
        bm25, dense = BM25Retriever(chunks), DenseRetriever(chunks)
        hybrid = HybridRetriever(bm25, dense)
        reranked = RerankedRetriever(hybrid, Reranker(), candidates=20)
        retrievers = {"bm25": bm25, "dense": dense, "hybrid": hybrid, "rerank": reranked}
        gen = Generator() if generator else None
        rag = RAG(reranked, gen, k=3, min_score=MIN_RERANK_SCORE)
        gpt, vocab = train_or_load(verbose=False)
        info = {"chunks": len(chunks), "generator": gen.name if gen else None,
                "tiny_gpt_params": gpt.num_params(non_embedding=False)}
        return cls(retrievers, rag, gpt, vocab, info)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=20)
    retriever: Literal["bm25", "dense", "hybrid", "rerank"] = "dense"


class Hit(BaseModel):
    rank: int
    score: float
    source: str
    heading: str
    snippet: str


class SearchResponse(BaseModel):
    retriever: str
    hits: list[Hit]
    latency_ms: float


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    max_new_tokens: int = Field(default=64, ge=1, le=256)


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    gated: bool
    prompt_tokens: int
    retrieve_ms: float
    generate_ms: float


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=256)
    max_new_tokens: int = Field(default=100, ge=1, le=500)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: int | None = Field(default=None, ge=1)
    seed: int | None = None


class GenerateResponse(BaseModel):
    text: str
    new_tokens: int
    latency_ms: float


def create_app(services: Services | None = None) -> FastAPI:
    """Build the app. With ``services=None`` the real models load in the lifespan handler."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.services is None:
            app.state.services = Services.load()
        yield

    app = FastAPI(title="Month 4 capstone: course-notes RAG + tiny GPT", lifespan=lifespan)
    app.state.services = services

    def svc(request: Request) -> Services:
        return request.app.state.services

    @app.get("/healthz")
    def healthz(request: Request) -> dict:
        s = svc(request)
        return {"status": "ok", "retrievers": sorted(s.retrievers),
                "rag": s.rag is not None, "gpt": s.gpt is not None, **s.info}

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest, request: Request) -> SearchResponse:
        r = svc(request).retrievers.get(req.retriever)
        if r is None:
            raise HTTPException(503, f"retriever {req.retriever!r} not loaded")
        t0 = time.perf_counter()
        hits = r.search(req.query, req.k)
        ms = (time.perf_counter() - t0) * 1e3
        out = []
        for rank, (i, score) in enumerate(hits, start=1):
            c = r.chunks[i]
            body = c.text.split("\n", 1)[-1]
            out.append(Hit(rank=rank, score=round(float(score), 4), source=c.source,
                           heading=c.heading, snippet=body[:240]))
        return SearchResponse(retriever=req.retriever, hits=out, latency_ms=round(ms, 1))

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request) -> AskResponse:
        rag = svc(request).rag
        if rag is None:
            raise HTTPException(503, "RAG pipeline not loaded")
        a = rag.ask(req.question, max_new_tokens=req.max_new_tokens)
        return AskResponse(answer=a.answer, sources=[c.source for c in a.chunks], gated=a.gated,
                           prompt_tokens=a.prompt_tokens, retrieve_ms=round(a.retrieve_s * 1e3, 1),
                           generate_ms=round(a.generate_s * 1e3, 1))

    @app.post("/generate", response_model=GenerateResponse)
    def generate(req: GenerateRequest, request: Request) -> GenerateResponse:
        s = svc(request)
        if s.gpt is None:
            raise HTTPException(503, "tiny GPT not loaded")
        unknown = sorted(set(req.prompt) - set(s.vocab.chars))
        if unknown:
            raise HTTPException(422, f"characters not in the tiny GPT's vocabulary: {unknown}")
        g = torch.Generator().manual_seed(req.seed) if req.seed is not None else None
        idx = torch.tensor([s.vocab.encode(req.prompt)])
        t0 = time.perf_counter()
        out = s.gpt.generate(idx, req.max_new_tokens, temperature=req.temperature,
                             top_k=req.top_k, generator=g)
        ms = (time.perf_counter() - t0) * 1e3
        return GenerateResponse(text=s.vocab.decode(out[0].tolist()), new_tokens=req.max_new_tokens,
                                latency_ms=round(ms, 1))

    return app


app = create_app()
