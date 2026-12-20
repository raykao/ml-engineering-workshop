"""Transfer learning for Day 34: baselines vs frozen embeddings vs fine-tuning on a small text task."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATASET = "cornell-movie-review-data/rotten_tomatoes"


@dataclass
class TextData:
    train_text: list[str]
    train_y: np.ndarray
    test_text: list[str]
    test_y: np.ndarray


def load_text(n_train: int = 1000, seed: int = 0) -> TextData:
    """A small random training subset (the point of transfer learning) and the full test split."""
    ds = load_dataset(DATASET)
    idx = np.random.default_rng(seed).permutation(len(ds["train"]))[:n_train]
    train = ds["train"].select(idx.tolist())
    return TextData(train["text"], np.array(train["label"]), ds["test"]["text"], np.array(ds["test"]["label"]))


def tfidf_baseline(d: TextData) -> float:
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    clf = LogisticRegression(max_iter=1000).fit(vec.fit_transform(d.train_text), d.train_y)
    return accuracy_score(d.test_y, clf.predict(vec.transform(d.test_text)))


def frozen_embedding_baseline(d: TextData, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> float:
    """Feature extraction: the pretrained encoder is never updated; only a logistic regression is fit."""
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model_name, device="cpu")
    x_train = st.encode(d.train_text, batch_size=64, normalize_embeddings=True)
    x_test = st.encode(d.test_text, batch_size=64, normalize_embeddings=True)
    clf = LogisticRegression(max_iter=1000, C=10).fit(x_train, d.train_y)
    return accuracy_score(d.test_y, clf.predict(x_test))


def trainable_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    return sum(p.numel() for p in model.parameters() if p.requires_grad), total


def set_mode(model, mode: str) -> None:
    """`head`: freeze the encoder (the new pooler and classifier stay trainable). `top2`: also unfreeze
    the last two encoder layers. `full`: everything."""
    base = model.base_model
    for p in base.parameters():
        p.requires_grad = mode == "full"
    if getattr(base, "pooler", None) is not None:
        for p in base.pooler.parameters():
            p.requires_grad = True
    if mode == "top2":
        layers = base.transformer.layer if hasattr(base, "transformer") else base.encoder.layer
        for layer in layers[-2:]:
            for p in layer.parameters():
                p.requires_grad = True


@dataclass
class FinetuneResult:
    mode: str
    trainable: int
    total: int
    test_accuracy: float
    seconds: float


def finetune(
    d: TextData,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    mode: str = "full",
    epochs: int = 2,
    batch_size: int = 16,
    lr: float | None = None,
    max_len: int = 48,
    seed: int = 0,
    revision: str | None = None,
) -> FinetuneResult:
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2, revision=revision)
    set_mode(model, mode)
    trainable, total = trainable_parameters(model)
    lr = lr or {"head": 1e-3, "top2": 1e-4, "full": 5e-5}[mode]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    steps = epochs * int(np.ceil(len(d.train_text) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    gen = np.random.default_rng(seed)
    start = time.perf_counter()
    model.train()
    for _ in range(epochs):
        order = gen.permutation(len(d.train_text))
        for i in range(0, len(order), batch_size):
            ids = order[i : i + batch_size]
            enc = tok([d.train_text[j] for j in ids], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            out = model(**enc, labels=torch.tensor(d.train_y[ids]))
            out.loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
    seconds = time.perf_counter() - start
    acc = evaluate_model(model, tok, d.test_text, d.test_y, max_len)
    return FinetuneResult(mode, trainable, total, acc, seconds)


@torch.no_grad()
def evaluate_model(model, tok, texts: list[str], y: np.ndarray, max_len: int = 48, batch_size: int = 128) -> float:
    model.eval()
    preds = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        preds.append(model(**enc).logits.argmax(-1))
    return float((torch.cat(preds).numpy() == y).mean())


def hub_facts(repo_id: str) -> dict:
    """What to check on a Hub model page before depending on it (needs network access)."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo_id, files_metadata=False)
    card = info.card_data
    return {
        "id": info.id,
        "revision_sha": info.sha,
        "license": getattr(card, "license", None),
        "library": info.library_name,
        "pipeline_tag": info.pipeline_tag,
        "has_safetensors": any(s.rfilename.endswith(".safetensors") for s in (info.siblings or [])),
        "has_pickle_weights": any(s.rfilename.endswith((".bin", ".pt", ".pkl")) for s in (info.siblings or [])),
    }
