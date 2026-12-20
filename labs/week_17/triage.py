"""Triage model helpers: load SmolLM2 (+ optional LoRA adapter), predict labels, score them.

Two ways to turn a causal language model into a classifier:

* ``predict_generate``: greedy-decode a few tokens and parse the first label word (what a
  chat user would see). Unparseable replies count as wrong (label "invalid").
* ``predict_rank``: one forward pass over the prompt, then compare the next-token
  probabilities of the four label tokens (each label is a single token in SmolLM2's
  vocabulary). This is *constrained* classification: the model can only pick a valid label,
  so it measures what the model knows separately from whether it follows the output format.

Both sort prompts by length before batching (less padding = less wasted CPU time).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from labs.week_17.dataprep import to_messages
from labs.week_17.issues import LABELS

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
WEEK_DIR = Path(__file__).resolve().parent
OUT = WEEK_DIR / "output"


def set_threads(n: int | None = None) -> int:
    """Use LAB_THREADS (default 4) CPU threads; returns the number set."""
    n = n or int(os.environ.get("LAB_THREADS", "4"))
    torch.set_num_threads(n)
    return n


def load_model(adapter_dir: str | Path | None = None, base: str = BASE_MODEL, merge: bool = False):
    """Load tokenizer and model in float32 (bfloat16 matmuls are very slow on most CPUs)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "left"  # batched inference: pad on the left so every prompt ends at -1
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
        if merge:
            model = model.merge_and_unload()
    model.eval()
    return tok, model


def parse_label(text: str, labels: list[str] = LABELS) -> str:
    """First valid label word in the model's reply, or 'invalid'."""
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in labels:
            return word
    return "invalid"


def build_prompts(tok, rows, fmt: str = "label") -> list[str]:
    return [tok.apply_chat_template(to_messages(r, fmt, with_answer=False), tokenize=False,
                                    add_generation_prompt=True) for r in rows]


def _length_batches(tok, prompts: list[str], batch_size: int):
    order = np.argsort([len(tok(p)["input_ids"]) for p in prompts], kind="stable")
    for i in range(0, len(prompts), batch_size):
        idx = order[i: i + batch_size]
        # Always pad on the left, whatever the tokenizer's default: every prompt must end at
        # position -1 (tokenizers reloaded from MLflow or the Hub often default to the right).
        yield idx, tok([prompts[k] for k in idx], return_tensors="pt", padding=True,
                       padding_side="left")


@torch.no_grad()
def generate(tok, model, prompts: list[str], max_new_tokens: int = 4, batch_size: int = 16) -> list[str]:
    outs: list[str] = [""] * len(prompts)
    for idx, enc in _length_batches(tok, prompts, batch_size):
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for k, t in zip(idx, texts, strict=True):
            outs[k] = t
    return outs


def predict_generate(tok, model, rows, batch_size: int = 16, fmt: str = "label",
                     max_new_tokens: int = 4) -> tuple[list[str], list[str]]:
    """Returns (parsed labels, raw replies)."""
    raw = generate(tok, model, build_prompts(tok, rows, fmt), max_new_tokens, batch_size)
    return [parse_label(r) for r in raw], raw


def label_token_ids(tok, labels: list[str] = LABELS) -> list[int]:
    ids = [tok(label, add_special_tokens=False)["input_ids"] for label in labels]
    if any(len(x) != 1 for x in ids):
        raise ValueError(f"every label must be a single token for predict_rank, got {ids}")
    return [x[0] for x in ids]


@torch.no_grad()
def label_logits(tok, model, rows, labels: list[str] = LABELS, batch_size: int = 16) -> np.ndarray:
    """(n_rows, n_labels) next-token logits of each label token right after the prompt."""
    ids = label_token_ids(tok, labels)
    prompts = build_prompts(tok, rows)
    out = np.zeros((len(prompts), len(labels)), dtype=np.float32)
    for idx, enc in _length_batches(tok, prompts, batch_size):
        # logits_to_keep=1: only compute the vocabulary projection for the last position.
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
        out[idx] = logits[:, ids].float().numpy()
    return out


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = np.exp(x - x.max(axis=axis, keepdims=True))
    return z / z.sum(axis=axis, keepdims=True)


def predict_rank(tok, model, rows, labels: list[str] = LABELS, batch_size: int = 16):
    """Returns (predicted labels, (n, n_labels) probabilities renormalised over the labels)."""
    probs = softmax(label_logits(tok, model, rows, labels, batch_size))
    return [labels[k] for k in probs.argmax(1)], probs


def triage_metrics(y_true, y_pred, labels: list[str] = LABELS) -> dict[str, float]:
    y_true, y_pred = list(y_true), list(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "invalid_rate": float(np.mean([p not in labels for p in y_pred])),
    }


def rows_of(df) -> list[dict]:
    return df.to_dict(orient="records")
