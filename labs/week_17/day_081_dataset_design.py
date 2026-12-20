# %% [markdown]
# # Day 81 — Dataset design: instruction formats, chat templates, deduplication, contamination
#
# Reference solution for the Day 81 lab:
#
#     uv run python labs/week_17/day_081_dataset_design.py
#
# We generate the month's running dataset (synthetic GitHub issues to triage), turn rows into
# chat conversations, render them with SmolLM2's chat template, build an assistant-only loss
# mask by hand, then clean the data: exact dedup, MinHash near-dedup and a contamination check
# between train and test. Runs in well under a minute (it downloads a tokenizer on first use).

# %%
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from labs.week_17.dataprep import (
    IGNORE_INDEX,
    MinHasher,
    contamination_report,
    exact_dedup,
    issue_text,
    jaccard,
    load_clean_splits,
    near_dedup,
    nearest_train_jaccard,
    shingles,
    to_messages,
    to_prompt_completion,
    tokenize_with_assistant_mask,
)
from labs.week_17.issues import load_issues, write_jsonl

OUT = Path(__file__).resolve().parent / "output"
DATA = OUT / "data"
pd.set_option("display.width", 120)

# %% [markdown]
# ## 1. Meet the data

# %%
splits = load_issues()
for name, df in splits.items():
    print(f"{name:5s} {len(df):4d} rows  labels={df['label'].value_counts().to_dict()}")
train, eval_df, test = splits["train"], splits["eval"], splits["test"]
ex = train.iloc[0]
print("\nExample issue:\n" + issue_text(ex) + f"\n-> label={ex['label']}  priority={ex['priority']}")

# %% [markdown]
# ## 2. Instruction formats and the chat template

# %%
msgs = to_messages(ex)
print("\nConversational format (messages):")
for m in msgs:
    print(f"  {m['role']:9s} | {m['content'][:70]!r}")
print("\nPrompt-completion format keys:", list(to_prompt_completion(ex)))

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
rendered = tok.apply_chat_template(msgs, tokenize=False)
print("\nRendered with SmolLM2's chat template (ChatML):\n" + rendered)
no_system = tok.apply_chat_template(msgs[1:], tokenize=False)
print("Without a system message the template injects its default one:\n  "
      + no_system.splitlines()[1])

# %% [markdown]
# ## 3. Assistant-only loss masking

# %%
enc = tokenize_with_assistant_mask(tok, msgs)
n_total = len(enc["input_ids"])
trained_ids = [t for t, lab in zip(enc["input_ids"], enc["labels"], strict=True) if lab != IGNORE_INDEX]
print(f"\n{n_total} tokens in the conversation, {len(trained_ids)} carry loss: {tok.decode(trained_ids)!r}")
print(f"masked fraction = {1 - len(trained_ids) / n_total:.1%}")

# %% [markdown]
# ## 4. Exact and near-duplicate removal on the training split

# %%
train = train.assign(text=train.apply(issue_text, axis=1))
after_exact, dropped_exact = exact_dedup(train)
after_near, pairs = near_dedup(after_exact, threshold=0.7)
planted = train["dup_of"].notna().sum()
removed = len(train) - len(after_near)
print(f"\ntrain rows: {len(train)}  planted duplicates: {planted}")
print(f"exact dedup removed {len(dropped_exact)}; near dedup removed {len(after_exact) - len(after_near)}"
      f" more ({len(pairs)} pairs with Jaccard >= 0.7)")
left = after_near["source_id"].value_counts()
print(f"removed {removed} rows; planted duplicate groups still holding >1 copy: {(left > 1).sum()}"
      f" (of {train.loc[train['dup_of'].notna(), 'source_id'].nunique()})")

i, j, sim = pairs[0]
print(f"\nExample near-duplicate pair (Jaccard {sim:.2f}):")
print("  A:", after_exact.iloc[i]["text"][:110].replace("\n", " "))
print("  B:", after_exact.iloc[j]["text"][:110].replace("\n", " "))

h = MinHasher(num_perm=128)
a, b = shingles(after_exact.iloc[i]["text"]), shingles(after_exact.iloc[j]["text"])
print(f"  exact Jaccard={jaccard(a, b):.3f}  MinHash estimate={h.estimate(h.signature(a), h.signature(b)):.3f}")

# %% [markdown]
# ## 5. Contamination: does test overlap with train?

# %%
test = test.assign(text=test.apply(issue_text, axis=1))
truth = test["contaminated"].to_numpy()
print(f"\ntest rows: {len(test)}  (planted leaks: {truth.sum()})")
for n, thr in ((13, 0.5), (13, 0.8)):
    rep = contamination_report(after_near["text"], test["text"].tolist(), n=n, threshold=thr)
    f = rep["flagged"].to_numpy()
    print(f"  {n}-gram overlap >= {thr}: flagged {f.sum():3d}  true leaks caught {(f & truth).sum():2d}"
          f"  clean items flagged {(f & ~truth).sum():3d}")

test["nearest_train_jaccard"] = nearest_train_jaccard(after_near["text"], test["text"])
for thr in (0.6, 0.7):
    f = test["nearest_train_jaccard"].to_numpy() >= thr
    print(f"  nearest-train Jaccard >= {thr}: flagged {f.sum():3d}  true leaks caught {(f & truth).sum():2d}"
          f"  clean items flagged {(f & ~truth).sum():3d}")

# %% [markdown]
# ## 6. Save the cleaned splits
#
# `load_clean_splits()` packages steps 4-5 (dedup train; drop eval/test items whose nearest
# training issue has Jaccard >= 0.6) so every later lab uses the same splits.

# %%
clean = load_clean_splits()
for name, df in clean.items():
    write_jsonl(df, DATA / f"{name}_clean.jsonl")
print("\nsaved " + "  ".join(f"{k}={len(v)}" for k, v in clean.items()) + " -> labs/week_17/output/data/")
print("contaminated rows left in test:", int(clean["test"]["contaminated"].sum()))
