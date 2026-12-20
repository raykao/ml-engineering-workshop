"""Synthetic data generation and filtering (Day 82).

Two generators and one filter pipeline:

* ``templated_variants``: rule-based generation (new slot fillers + paraphrase rules) -- cheap,
  controllable, low diversity.
* ``llm_generate``: few-shot prompting of a small local chat model (SmolLM2) with sampling --
  more diverse, much noisier. The same code works with a frontier model behind an API
  (check its terms of service first; see the session text).
* ``filter_candidates``: format -> length -> PII/secrets -> near-duplicate -> label-consistency
  filters, recording why each candidate was rejected.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from labs.week_17.dataprep import issue_text, jaccard, shingles
from labs.week_17.issues import COMPONENTS, DOC_PAGES, LABELS

PARAPHRASES = {
    "It would be great if": ["It'd be nice if", "Could we make it so", "I wish"],
    "Steps to reproduce": ["How to reproduce", "Repro steps", "To reproduce"],
    "Is there a recommended way?": ["What's the right way to do this?", "Any pointers?"],
    "should be": ["needs to be", "is meant to be"],
    "Please document the options.": ["Could you add docs for the options?", "Docs for this would help."],
}
NEW_COMPONENTS = ["GraphQL API", "audit log", "runner controller", "SBOM export", "secret scanner"]

SECRET_PATTERNS = [
    re.compile(r"gh[pousr]_[A-Za-z0-9]{36}"),             # GitHub tokens
    re.compile(r"AKIA[0-9A-Z]{16}"),                     # AWS access key id
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),               # email addresses
]


def templated_variants(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Rewrite real issues with paraphrase rules and swapped components (labels are kept)."""
    rng = random.Random(seed)
    rows = df.to_dict(orient="records")
    out = []
    for _ in range(n):
        r = dict(rng.choice(rows))
        title, body = r["title"], r["body"]
        for src, options in PARAPHRASES.items():
            if src in body:
                body = body.replace(src, rng.choice(options))
        for comp in COMPONENTS:
            if comp in title or comp in body:
                new = rng.choice(NEW_COMPONENTS)
                title, body = title.replace(comp, new), body.replace(comp, new)
                break
        out.append({"title": title, "body": body, "label": r["label"], "source": "templated"})
    return pd.DataFrame(out)


FEW_SHOT_INSTRUCTION = (
    "Write one new, realistic GitHub issue for a developer tool. The issue must be a {label} report. "
    "{hint} Use exactly this format:\nTitle: <one line>\nBody: <two or three sentences>"
)
HINTS = {
    "bug": "Describe something that is broken, with the error or wrong behaviour.",
    "feature": "Ask for a new capability that does not exist yet.",
    "docs": "Point out missing, wrong or outdated documentation.",
    "question": "Ask how to do something or whether something is supported.",
}


def llm_generate(tok, model, label: str, n: int, examples: pd.DataFrame, seed: int = 0,
                 temperature: float = 0.9, max_new_tokens: int = 80, batch_size: int = 8) -> pd.DataFrame:
    """Few-shot generation with sampling. Returns raw candidates (unfiltered)."""
    import torch

    torch.manual_seed(seed)
    shots = examples[examples["label"] == label].sample(2, random_state=seed)
    messages = []
    for r in shots.to_dict(orient="records"):
        messages += [
            {"role": "user", "content": FEW_SHOT_INSTRUCTION.format(label=label, hint=HINTS[label])},
            {"role": "assistant", "content": f"Title: {r['title']}\nBody: {r['body']}"},
        ]
    messages.append({"role": "user", "content": FEW_SHOT_INSTRUCTION.format(label=label, hint=HINTS[label])})
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    texts = []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            k = min(batch_size, n - i)
            enc = tok([prompt] * k, return_tensors="pt", padding=True)
            gen = model.generate(**enc, do_sample=True, temperature=temperature, top_p=0.95,
                                 max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
            texts += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return pd.DataFrame({"raw": texts, "label": label, "source": "llm"})


def parse_issue(raw: str) -> tuple[str, str] | None:
    m = re.search(r"Title:\s*(.+?)\s*\n+\s*Body:\s*(.+)", raw, flags=re.DOTALL)
    if not m:
        return None
    return m.group(1).strip(), m.group(2).strip()


@dataclass
class LabelJudge:
    """A cheap label-consistency checker: TF-IDF + logistic regression trained on real data."""

    pipeline: object

    @classmethod
    def fit(cls, df: pd.DataFrame) -> LabelJudge:
        pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                             LogisticRegression(max_iter=2000))
        pipe.fit(df.apply(issue_text, axis=1), df["label"])
        return cls(pipe)

    def prob_of(self, df: pd.DataFrame) -> np.ndarray:
        proba = self.pipeline.predict_proba(df.apply(issue_text, axis=1))
        classes = list(self.pipeline.classes_)
        return np.array([proba[i, classes.index(lab)] for i, lab in enumerate(df["label"])])


def filter_candidates(cands: pd.DataFrame, reference: pd.DataFrame, judge: LabelJudge,
                      min_words: int = 8, max_words: int = 120, dup_threshold: float = 0.7,
                      min_label_prob: float = 0.5) -> pd.DataFrame:
    """Annotate each candidate with ``reject_reason`` (None = accepted). Order matters: cheap first."""
    cands = cands.copy()
    if "raw" in cands.columns:
        parsed = cands["raw"].map(parse_issue)
        cands["title"] = [p[0] if p else "" for p in parsed]
        cands["body"] = [p[1] if p else "" for p in parsed]
        reasons = ["format" if p is None else None for p in parsed]
    else:
        reasons = [None] * len(cands)
    ref_sh = [shingles(t) for t in reference.apply(issue_text, axis=1)]
    seen: list[set] = []
    for i, r in enumerate(cands.to_dict(orient="records")):
        if reasons[i]:
            continue
        text = issue_text(r)
        n_words = len(text.split())
        sh = shingles(text)
        if not (min_words <= n_words <= max_words):
            reasons[i] = "length"
        elif any(p.search(text) for p in SECRET_PATTERNS):
            reasons[i] = "pii_or_secret"
        elif any(jaccard(sh, s) >= dup_threshold for s in ref_sh + seen):
            reasons[i] = "near_duplicate"
        seen.append(sh)
    cands["reject_reason"] = reasons
    ok = cands["reject_reason"].isna()
    if ok.any():
        probs = judge.prob_of(cands[ok])
        cands.loc[ok, "judge_prob"] = probs
        low = cands.index[ok][probs < min_label_prob]
        cands.loc[low, "reject_reason"] = "label_mismatch"
    return cands


def label_counts(df: pd.DataFrame) -> dict[str, int]:
    return {lab: int((df["label"] == lab).sum()) for lab in LABELS}


__all__ = ["DOC_PAGES", "LabelJudge", "filter_candidates", "label_counts", "llm_generate",
           "parse_issue", "templated_variants"]
