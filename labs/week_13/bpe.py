"""A byte-level byte-pair encoding (BPE) tokenizer, written from scratch (Day 61).

The algorithm is the one GPT-2 introduced and tiktoken implements:

1. Pre-tokenize: split text into chunks with a regular expression (words, numbers, punctuation,
   whitespace), so merges never cross a word boundary.
2. Start from the 256 possible byte values. Every string is representable, so there is never an
   "unknown" token.
3. Training: repeatedly count adjacent token pairs (weighted by how often each chunk occurs) and
   merge the most frequent pair into a new token, until the vocabulary reaches ``vocab_size``.
4. Encoding: apply the learned merges to new text in the order they were learned (lowest rank
   first). Decoding: concatenate each token's bytes and decode them as UTF-8.

It is deliberately small and readable rather than fast. For real work use ``tiktoken`` (encode
only) or Hugging Face ``tokenizers`` (train and encode).
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path

import regex

# Pre-tokenization pattern adapted from OpenAI's cl100k_base (GPT-4) encoding in tiktoken.
GPT4_SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*"""
    r"""|\s*[\r\n]|\s+(?!\S)|\s+"""
)

Pair = tuple[int, int]


def get_pair_counts(words: dict[tuple[int, ...], int]) -> Counter[Pair]:
    """Count adjacent pairs across all chunks, weighting each chunk by its frequency."""
    counts: Counter[Pair] = Counter()
    for word, freq in words.items():
        for pair in itertools.pairwise(word):
            counts[pair] += freq
    return counts


def merge_pair(ids: tuple[int, ...] | list[int], pair: Pair, new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of ``pair`` in ``ids`` with ``new_id``."""
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class ByteBPETokenizer:
    """Byte-level BPE with GPT-4-style pre-tokenization and optional special tokens."""

    def __init__(self, pattern: str = GPT4_SPLIT_PATTERN) -> None:
        self.pattern = pattern
        self._compiled = regex.compile(pattern)
        self.merges: dict[Pair, int] = {}  # (left id, right id) -> new id, in learning order
        self.special_tokens: dict[str, int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    # ------------------------------------------------------------------ training
    def train(self, text: str, vocab_size: int, verbose: bool = False) -> list[tuple[bytes, int]]:
        """Learn ``vocab_size - 256`` merges from ``text``. Returns (new token bytes, count) per merge."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (the byte alphabet)")
        chunk_counts = Counter(self._compiled.findall(text))
        words = {tuple(chunk.encode("utf-8")): n for chunk, n in chunk_counts.items()}
        self.merges, self.vocab, self._cache = {}, {i: bytes([i]) for i in range(256)}, {}
        history = []
        for new_id in range(256, vocab_size):
            counts = get_pair_counts(words)
            if not counts:
                break  # every chunk is a single token already
            # Most frequent pair; ties broken by the smaller pair ids so training is deterministic.
            pair = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            words = {tuple(merge_pair(w, pair, new_id)): n for w, n in words.items()}
            history.append((self.vocab[new_id], counts[pair]))
            if verbose and (new_id - 256) % 50 == 0:
                print(f"merge {new_id - 256:4d}: {self.vocab[new_id]!r} (count {counts[pair]})")
        return history

    def add_special_tokens(self, tokens: list[str]) -> None:
        """Reserve ids after the merges for strings that must never be split, e.g. <|endoftext|>."""
        for tok in tokens:
            if tok not in self.special_tokens:
                self.special_tokens[tok] = 256 + len(self.merges) + len(self.special_tokens)

    # ------------------------------------------------------------------ encoding
    def _encode_chunk(self, chunk: str) -> list[int]:
        if chunk in self._cache:
            return self._cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # Apply the earliest-learned merge present in this chunk (lowest rank wins).
            pair = min(itertools.pairwise(ids), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge_pair(ids, pair, self.merges[pair])
        self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text, treating special-token strings as plain text."""
        out: list[int] = []
        for chunk in self._compiled.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text: str) -> list[int]:
        """Encode text; occurrences of registered special tokens map to their reserved ids."""
        if not self.special_tokens:
            return self.encode_ordinary(text)
        special = "(" + "|".join(regex.escape(s) for s in self.special_tokens) + ")"
        out: list[int] = []
        for part in regex.split(special, text):
            if part in self.special_tokens:
                out.append(self.special_tokens[part])
            elif part:
                out.extend(self.encode_ordinary(part))
        return out

    def decode(self, ids: list[int]) -> str:
        inverse_special = {v: k.encode("utf-8") for k, v in self.special_tokens.items()}
        data = b"".join(inverse_special.get(i) or self.vocab[i] for i in ids)
        # A slice of tokens can end mid-character; "replace" shows U+FFFD instead of crashing.
        return data.decode("utf-8", errors="replace")

    def token_strings(self, ids: list[int]) -> list[str]:
        """Human-readable pieces for each id (bytes shown with Python's repr when not valid UTF-8)."""
        inverse_special = {v: k for k, v in self.special_tokens.items()}
        pieces = []
        for i in ids:
            if i in inverse_special:
                pieces.append(inverse_special[i])
                continue
            raw = self.vocab[i]
            try:
                pieces.append(raw.decode("utf-8"))
            except UnicodeDecodeError:
                pieces.append(repr(raw))
        return pieces

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        payload = {
            "pattern": self.pattern,
            "merges": [[a, b, new] for (a, b), new in self.merges.items()],
            "special_tokens": self.special_tokens,
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ByteBPETokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(pattern=payload["pattern"])
        for a, b, new in payload["merges"]:
            tok.merges[(a, b)] = new
            tok.vocab[new] = tok.vocab[a] + tok.vocab[b]
        tok.special_tokens = dict(payload["special_tokens"])
        return tok


def bytes_per_token(text: str, ids: list[int]) -> float:
    """Compression ratio: UTF-8 bytes of input per token (higher = fewer tokens = cheaper)."""
    return len(text.encode("utf-8")) / max(len(ids), 1)
