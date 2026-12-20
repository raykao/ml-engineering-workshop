"""Retrieval-augmented generation (RAG) with a small instruct model on CPU (Days 77-80)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from labs.week_16.retrieval import Chunk

GENERATOR = "HuggingFaceTB/SmolLM2-360M-Instruct"
SYSTEM = (
    "You answer questions about a machine learning engineering course. Use ONLY the numbered "
    "context passages. Cite the passages you use like [1]. If the passages do not contain the "
    "answer, reply exactly: I don't know based on the course notes."
)
REFUSAL = "I don't know based on the course notes."


def build_messages(question: str, chunks: list[Chunk], max_words: int = 160) -> list[dict]:
    """Chat messages with numbered, source-labelled context passages."""
    blocks = []
    for n, c in enumerate(chunks, start=1):
        words = c.text.split()
        body = " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")
        blocks.append(f"[{n}] (source: {c.short_source})\n{body}")
    context = "\n\n".join(blocks) if blocks else "(no passages retrieved)"
    user = f"Context passages:\n\n{context}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


class Generator:
    """Greedy generation with a chat template. fp32: faster than bf16 on most CPUs."""

    def __init__(self, name: str = GENERATOR, dtype: torch.dtype = torch.float32) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).eval()

    @torch.no_grad()
    def chat(self, messages: list[dict], max_new_tokens: int = 80) -> tuple[str, int]:
        enc = self.tok.apply_chat_template(messages, add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id)
        new = out[0, enc["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True).strip(), enc["input_ids"].shape[1]


@dataclass
class RAGAnswer:
    question: str
    answer: str
    chunks: list[Chunk]
    prompt_tokens: int
    retrieve_s: float
    generate_s: float
    gated: bool = False          # True if the retrieval gate refused without calling the model


class RAG:
    """retriever.search -> top-k chunks -> prompt -> generator.

    ``min_score`` is an optional retrieval gate: if the best retrieval score is below it, answer
    with REFUSAL without calling the generator. Small models rarely refuse on their own, so the
    decision "is this answerable from the corpus?" is better made by the retriever (ideally a
    cross-encoder, whose scores are comparable across queries).
    """

    def __init__(self, retriever, generator: Generator | None, k: int = 3,
                 min_score: float | None = None) -> None:
        self.retriever, self.generator, self.k, self.min_score = retriever, generator, k, min_score

    def ask(self, question: str, max_new_tokens: int = 80) -> RAGAnswer:
        t0 = time.perf_counter()
        hits = self.retriever.search(question, self.k)
        chunks = [self.retriever.chunks[i] for i, _ in hits]
        t1 = time.perf_counter()
        if self.min_score is not None and (not hits or hits[0][1] < self.min_score):
            return RAGAnswer(question, REFUSAL, chunks, 0, t1 - t0, 0.0, gated=True)
        answer, n_prompt = self.generator.chat(build_messages(question, chunks), max_new_tokens)
        t2 = time.perf_counter()
        return RAGAnswer(question, answer, chunks, n_prompt, t1 - t0, t2 - t1)

    def closed_book(self, question: str, max_new_tokens: int = 80) -> str:
        """The same model with no retrieval, for comparison."""
        msgs = [{"role": "user", "content": question}]
        return self.generator.chat(msgs, max_new_tokens)[0]
