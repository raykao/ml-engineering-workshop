"""Dataset design helpers for Day 81: chat formatting, loss masks, deduplication, contamination.

Everything here is small and dependency-light on purpose, so you can read it in one sitting:

* ``to_messages`` / ``to_prompt_completion``: turn an issue row into a chat conversation.
* ``tokenize_with_assistant_mask``: apply a chat template and build labels where only the
  assistant's answer is trained on (prompt tokens get the ignore index -100).
* ``normalize`` / ``exact_dedup``: hash-based exact deduplication after normalisation.
* ``shingles`` / ``MinHasher`` / ``near_duplicate_pairs``: MinHash + LSH (locality-sensitive
  hashing) near-duplicate detection, implemented from scratch.
* ``ngram_overlap`` / ``contamination_report``: n-gram overlap between eval and train text.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable

import numpy as np
import pandas as pd

from labs.week_17.issues import LABELS

SYSTEM_PROMPT = "Triage this GitHub issue. Reply with one label: " + ", ".join(LABELS) + "."
SYSTEM_PROMPT_JSON = (
    'Triage this GitHub issue. Reply with JSON: {"label": one of ' + ", ".join(LABELS)
    + ', "priority": one of p0, p1, p2}.'
)
IGNORE_INDEX = -100


def issue_text(row) -> str:
    return f"Title: {row['title']}\n\n{row['body']}"


def target_text(row, fmt: str = "label") -> str:
    if fmt == "label":
        return row["label"]
    if fmt == "json":
        return json.dumps({"label": row["label"], "priority": row["priority"]})
    raise ValueError(f"unknown format {fmt!r}")


def to_messages(row, fmt: str = "label", with_answer: bool = True) -> list[dict]:
    """Conversational format: a list of {"role", "content"} messages."""
    system = SYSTEM_PROMPT if fmt == "label" else SYSTEM_PROMPT_JSON
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": issue_text(row)}]
    if with_answer:
        msgs.append({"role": "assistant", "content": target_text(row, fmt)})
    return msgs


def to_prompt_completion(row, fmt: str = "label") -> dict:
    """Conversational prompt-completion format, as TRL's SFTTrainer and DPOTrainer accept it."""
    msgs = to_messages(row, fmt)
    return {"prompt": msgs[:-1], "completion": msgs[-1:]}


def tokenize_with_assistant_mask(tokenizer, messages: list[dict]) -> dict:
    """Tokenize a conversation whose last message is the assistant's, masking everything else.

    The prompt is rendered with ``add_generation_prompt=True`` (ending in the assistant header),
    the full conversation without it; the prompt must be a token-level prefix of the full text.
    Labels for prompt tokens are IGNORE_INDEX, so the loss only covers the answer (and its
    end-of-turn token, which teaches the model to stop).
    """
    if messages[-1]["role"] != "assistant":
        raise ValueError("last message must be the assistant's answer")
    prompt_ids = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True,
                                               return_dict=True)["input_ids"]
    full_ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)["input_ids"]
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("prompt tokens are not a prefix of the full conversation; check the template")
    labels = [IGNORE_INDEX] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels, "attention_mask": [1] * len(full_ids)}


# ---------------------------------------------------------------------------------------------
# Exact deduplication
# ---------------------------------------------------------------------------------------------

def normalize(text: str) -> str:
    """Unicode-normalise, lowercase, strip punctuation and collapse whitespace."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def exact_dedup(df: pd.DataFrame, text_col: str = "text") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the first row per normalised-content hash. Returns (kept, dropped)."""
    hashes = df[text_col].map(content_hash)
    dup_mask = hashes.duplicated(keep="first")
    return df[~dup_mask].copy(), df[dup_mask].copy()


# ---------------------------------------------------------------------------------------------
# Near-duplicate detection: MinHash + LSH banding
# ---------------------------------------------------------------------------------------------

def shingles(text: str, k: int = 5) -> set[str]:
    """Word k-grams ("shingles") of the normalised text. Short texts yield one shingle."""
    words = normalize(text).split()
    if len(words) <= k:
        return {" ".join(words)}
    return {" ".join(words[i: i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


_MERSENNE = (1 << 61) - 1


def _hash64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


class MinHasher:
    """MinHash signatures with ``num_perm`` universal hash functions h(x) = (a*x + b) mod p.

    The probability that two sets get the same minimum under one random hash equals their
    Jaccard similarity, so the fraction of matching signature slots estimates Jaccard.
    """

    def __init__(self, num_perm: int = 128, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.a = rng.integers(1, _MERSENNE, size=num_perm, dtype=np.uint64).astype(object)
        self.b = rng.integers(0, _MERSENNE, size=num_perm, dtype=np.uint64).astype(object)

    def signature(self, items: Iterable[str]) -> np.ndarray:
        hashes = [_hash64(s) for s in items]
        if not hashes:
            return np.full(self.num_perm, _MERSENNE, dtype=object)
        x = np.array(hashes, dtype=object)
        # (num_perm, n_items) table of permuted hashes; min over items per permutation.
        return ((np.outer(self.a, x) + self.b[:, None]) % _MERSENNE).min(axis=1)

    @staticmethod
    def estimate(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        return float(np.mean(sig_a == sig_b))


def lsh_candidates(signatures: list[np.ndarray], bands: int = 32) -> set[tuple[int, int]]:
    """Locality-sensitive hashing: split signatures into bands; same band bucket -> candidate pair.

    With r = num_perm / bands rows per band, a pair with Jaccard s becomes a candidate with
    probability 1 - (1 - s**r)**bands, an S-curve whose threshold is roughly (1/bands)**(1/r).
    """
    rows = len(signatures[0]) // bands
    pairs: set[tuple[int, int]] = set()
    for band in range(bands):
        buckets: dict[tuple, list[int]] = defaultdict(list)
        for idx, sig in enumerate(signatures):
            buckets[tuple(sig[band * rows: (band + 1) * rows])].append(idx)
        for members in buckets.values():
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    pairs.add((members[i], members[j]))
    return pairs


def near_duplicate_pairs(texts: list[str], threshold: float = 0.7, k: int = 5, num_perm: int = 128,
                         bands: int = 32, seed: int = 0) -> list[tuple[int, int, float]]:
    """Candidate pairs from LSH, verified with exact Jaccard >= threshold. Returns (i, j, jaccard)."""
    hasher = MinHasher(num_perm=num_perm, seed=seed)
    sh = [shingles(t, k) for t in texts]
    sigs = [hasher.signature(s) for s in sh]
    out = []
    for i, j in sorted(lsh_candidates(sigs, bands=bands)):
        sim = jaccard(sh[i], sh[j])
        if sim >= threshold:
            out.append((i, j, sim))
    return out


def near_dedup(df: pd.DataFrame, text_col: str = "text", threshold: float = 0.7,
               **kwargs) -> tuple[pd.DataFrame, list[tuple[int, int, float]]]:
    """Drop the later member of every near-duplicate pair (union-find over pairs)."""
    texts = df[text_col].tolist()
    pairs = near_duplicate_pairs(texts, threshold=threshold, **kwargs)
    parent = list(range(len(texts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _ in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    keep = [find(i) == i for i in range(len(texts))]
    return df[keep].copy(), pairs


# ---------------------------------------------------------------------------------------------
# Contamination: n-gram overlap between evaluation and training text
# ---------------------------------------------------------------------------------------------

def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = normalize(text).split()
    return {tuple(words[i: i + n]) for i in range(len(words) - n + 1)}


def ngram_overlap(eval_text: str, train_ngrams: set, n: int) -> float:
    """Fraction of the eval text's n-grams that also appear somewhere in the training corpus."""
    grams = ngrams(eval_text, n)
    if not grams:
        return 0.0
    return len(grams & train_ngrams) / len(grams)


def contamination_report(train_texts: Iterable[str], eval_texts: list[str], n: int = 8,
                         threshold: float = 0.5) -> pd.DataFrame:
    """Per eval item: n-gram overlap with train and a ``contaminated`` flag (overlap >= threshold)."""
    train_grams: set = set()
    for t in train_texts:
        train_grams |= ngrams(t, n)
    overlap = [ngram_overlap(t, train_grams, n) for t in eval_texts]
    return pd.DataFrame({"overlap": overlap, "flagged": [o >= threshold for o in overlap]})


def nearest_train_jaccard(train_texts: Iterable[str], eval_texts: Iterable[str], k: int = 5) -> list[float]:
    """For each eval text, the highest shingle-Jaccard similarity to any training text."""
    train_sh = [shingles(t, k) for t in train_texts]
    return [max(jaccard(shingles(t, k), s) for s in train_sh) for t in eval_texts]


def decontaminate(eval_df: pd.DataFrame, train_df: pd.DataFrame, threshold: float = 0.6) -> pd.DataFrame:
    """Drop eval rows whose nearest training document has Jaccard >= threshold."""
    sims = nearest_train_jaccard(train_df.apply(issue_text, axis=1), eval_df.apply(issue_text, axis=1))
    return eval_df[[s < threshold for s in sims]].reset_index(drop=True)


_CLEAN: dict[int, dict[str, pd.DataFrame]] = {}


def load_clean_splits(seed: int = 17) -> dict[str, pd.DataFrame]:
    """Day 81's cleaned splits: deduplicated train, decontaminated eval and test (cached)."""
    if seed not in _CLEAN:
        from labs.week_17.issues import load_issues

        s = load_issues(seed)
        train = s["train"].assign(text=s["train"].apply(issue_text, axis=1))
        train, _ = exact_dedup(train)
        train, _ = near_dedup(train, threshold=0.7)
        train = train.drop(columns=["text"]).reset_index(drop=True)
        _CLEAN[seed] = {"train": train, "eval": decontaminate(s["eval"], train),
                        "test": decontaminate(s["test"], train)}
    return {k: v.copy() for k, v in _CLEAN[seed].items()}
