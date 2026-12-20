# %% [markdown]
# # Day 82 — Synthetic data generation and filtering; data licensing
#
# Reference solution for the Day 82 lab:
#
#     uv run python labs/week_17/day_082_synthetic_data.py
#
# 1. Templated generation (paraphrase rules + new components) from the clean training split.
# 2. LLM generation: few-shot SmolLM2-135M-Instruct with sampling, 8 candidates per label.
# 3. The same filter pipeline on both: format, length, PII/secrets, near-duplicate, label consistency.
# 4. Does synthetic data help? Train a TF-IDF classifier on a small real set, then real + synthetic.

# %%
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from labs.week_17.dataprep import issue_text, load_clean_splits
from labs.week_17.synth import (
    LabelJudge,
    filter_candidates,
    label_counts,
    llm_generate,
    templated_variants,
)
from labs.week_17.triage import OUT, load_model, set_threads

LABELS = ["bug", "feature", "docs", "question"]


def reasons(df: pd.DataFrame) -> dict[str, int]:
    return df["reject_reason"].fillna("accepted").value_counts().to_dict()


def tfidf_score(train: pd.DataFrame, eval_df: pd.DataFrame) -> tuple[float, float]:
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
                         LogisticRegression(max_iter=2000))
    pipe.fit(train.apply(issue_text, axis=1), train["label"])
    pred = pipe.predict(eval_df.apply(issue_text, axis=1))
    return accuracy_score(eval_df["label"], pred), f1_score(eval_df["label"], pred, average="macro")


set_threads()
splits = load_clean_splits()
train, eval_df = splits["train"], splits["eval"]
judge = LabelJudge.fit(train)

# %% [markdown]
# ## 1. Templated generation

# %%
print("== 1. Templated generation ==")
tmpl = templated_variants(train, n=200, seed=82)
tmpl_f = filter_candidates(tmpl, train, judge)
print("candidates:", len(tmpl), "| outcome:", reasons(tmpl_f))
ex = tmpl_f[tmpl_f["reject_reason"].isna()].iloc[0]
print("example accepted:", repr(ex["title"]), "->", ex["label"])

# %% [markdown]
# ## 2. LLM generation with a small local model

# %%
print("\n== 2. LLM generation with SmolLM2-135M-Instruct (few-shot, T=0.9) ==")
tok, model = load_model()
t0 = time.time()
llm = pd.concat([llm_generate(tok, model, lab, n=8, examples=train, seed=82, max_new_tokens=64)
                 for lab in LABELS], ignore_index=True)
print(f"generated {len(llm)} candidates in {time.time() - t0:.0f}s")
llm_f = filter_candidates(llm, train, judge)
print("outcome:", reasons(llm_f))
for reason in ["format", "label_mismatch", None]:
    sub = llm_f[llm_f["reject_reason"].isna()] if reason is None else llm_f[llm_f["reject_reason"] == reason]
    if len(sub):
        raw = sub.iloc[0]["raw"].strip().replace("\n", " | ")[:160]
        print(f"  [{reason or 'accepted'}] asked for {sub.iloc[0]['label']}: {raw}")

# %% [markdown]
# ## 3. Does synthetic data help a small-data classifier?
#
# Scenario: you only have 40 labelled issues (10 per label). Comparison A paraphrases rows from the
# *whole* training set, so it smuggles in information the 40-row baseline never saw. Comparison B
# paraphrases only the 40 seed rows, and its filter and judge also see only those 40 rows.

# %%
print("\n== 3. Does synthetic data help a small-data classifier? ==")
small = train.groupby("label").sample(10, random_state=0)
cols = ["title", "body", "label"]
leaky = templated_variants(train, n=200, seed=82)[cols]
seeded = templated_variants(small, n=200, seed=82)
small_judge = LabelJudge.fit(small)
seeded_f = filter_candidates(seeded, small, small_judge, dup_threshold=0.9)
seeded_ok = seeded_f[seeded_f["reject_reason"].isna()][cols]
rows = [("40 real (baseline)", small),
        ("A: + 200 variants of all 723 rows", pd.concat([small, leaky])),
        ("B: + 200 variants of the 40 seeds", pd.concat([small, seeded[cols]])),
        ("B: + filtered variants of the seeds", pd.concat([small, seeded_ok])),
        ("all real (723)", train)]
for name, df in rows:
    acc, f1 = tfidf_score(df, eval_df)
    print(f"  {name:38s} n={len(df):4d}  acc={acc:.3f}  macro-F1={f1:.3f}")
print("B filter outcome:", reasons(seeded_f), "| kept label mix:", label_counts(seeded_ok))

# %%
out = OUT / "data"
out.mkdir(parents=True, exist_ok=True)
pd.concat([tmpl_f, llm_f], ignore_index=True).to_json(out / "synthetic_candidates.jsonl",
                                                      orient="records", lines=True)
print("wrote output/data/synthetic_candidates.jsonl")
