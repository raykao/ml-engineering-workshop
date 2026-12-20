# %% [markdown]
# # Day 84 — Hands-on: LoRA fine-tune a small open model with TRL
#
# Reference solution for the Day 84 lab (CPU edition of the cloud-GPU recipe in the session):
#
#     uv run python labs/week_17/day_084_lora_finetune.py
#     RETRAIN=1 uv run python labs/week_17/day_084_lora_finetune.py   # ignore the cached adapter
#
# 1. Baseline: zero-shot SmolLM2-135M-Instruct on the clean eval split (generation and ranking).
# 2. Train a LoRA adapter (r=8, all linear layers, 30 steps x 8 examples) with TRL's SFTTrainer.
#    It is cached in labs/week_17/output/adapters/triage-v1 and reused by later labs.
# 3. After: the same two evals with the adapter.
# 4. Context: TF-IDF + logistic regression on the same data.
#
# Timing: this lab is over the usual 2-minute budget. On our heavily shared reference host the two
# evals took ~3 min each and training ~14 min; an idle machine is several times faster. The adapter
# is cached, so later labs (and re-runs of this one) skip training.

# %%
import json
import os
import shutil
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from labs.week_17.dataprep import issue_text, load_clean_splits
from labs.week_17.finetune import ADAPTERS, FinetuneConfig, ensure_adapter
from labs.week_17.triage import (
    OUT,
    load_model,
    predict_generate,
    predict_rank,
    rows_of,
    set_threads,
    triage_metrics,
)


def evaluate(tok, model, rows, y) -> dict:
    t0 = time.time()
    gen_pred, gen_raw = predict_generate(tok, model, rows)
    rank_pred, _ = predict_rank(tok, model, rows)
    return {"generate": triage_metrics(y, gen_pred), "rank": triage_metrics(y, rank_pred),
            "example_replies": gen_raw[:3], "seconds": round(time.time() - t0, 1)}


def show(name: str, m: dict) -> None:
    for mode in ("generate", "rank"):
        r = m[mode]
        print(f"  {name:6s} {mode:8s} accuracy={r['accuracy']:.3f}  macro-F1={r['macro_f1']:.3f}"
              f"  invalid={r['invalid_rate']:.1%}")


set_threads()
splits = load_clean_splits()
rows, y = rows_of(splits["eval"]), list(splits["eval"]["label"])
print(f"eval split: {len(rows)} issues")

# %% [markdown]
# ## 1. Baseline (no fine-tuning)

# %%
print("\n== 1. Baseline (no fine-tuning) ==")
tok, model = load_model()
before = evaluate(tok, model, rows, y)
show("before", before)
print("  sample replies:", [r[:40] for r in before["example_replies"]])
del model

# %% [markdown]
# ## 2. LoRA fine-tune with TRL SFTTrainer (see labs/week_17/finetune.py for the recipe)

# %%
print("\n== 2. LoRA fine-tune with TRL SFTTrainer ==")
if os.environ.get("RETRAIN") == "1":
    shutil.rmtree(ADAPTERS / "triage-v1", ignore_errors=True)
cfg = FinetuneConfig()
print("  config:", {k: getattr(cfg, k) for k in ("r", "lora_alpha", "learning_rate", "max_steps",
                                                   "batch_size", "n_train")})
adapter = ensure_adapter("triage-v1", cfg)
summary = json.loads((adapter / "train_summary.json").read_text())
print(f"  trainable params: {summary['trainable_params']:,} of {summary['total_params']:,}"
      f" | train time {summary['train_seconds']}s")
print("  loss:", [(h["step"], round(h["loss"], 3)) for h in summary["loss_history"]])
print("  adapter files:", sorted(p.name for p in adapter.iterdir() if p.name.startswith("adapter")))
size_mb = (adapter / "adapter_model.safetensors").stat().st_size / 1e6
print(f"  adapter_model.safetensors: {size_mb:.1f} MB (the base model is ~540 MB in float32)")

# %% [markdown]
# ## 3. After fine-tuning

# %%
print("\n== 3. After fine-tuning ==")
tok, model = load_model(adapter)
after = evaluate(tok, model, rows, y)
show("after", after)
print("  sample replies:", after["example_replies"])

# %% [markdown]
# ## 4. For context: a classical baseline on the same data

# %%
print("\n== 4. For context: TF-IDF + logistic regression on all 723 training issues ==")
train = splits["train"]
pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(max_iter=2000))
pipe.fit(train.apply(issue_text, axis=1), train["label"])
tfidf = triage_metrics(y, list(pipe.predict(splits["eval"].apply(issue_text, axis=1))))
print(f"  tfidf           accuracy={tfidf['accuracy']:.3f}  macro-F1={tfidf['macro_f1']:.3f}")

# %%
metrics_dir = OUT / "metrics"
metrics_dir.mkdir(parents=True, exist_ok=True)
(metrics_dir / "day084.json").write_text(json.dumps({"before": before, "after": after, "tfidf": tfidf}, indent=2))
steps = [h["step"] for h in summary["loss_history"]]
losses = [h["loss"] for h in summary["loss_history"]]
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(steps, losses, marker="o")
ax.set(xlabel="step", ylabel="training loss (answer tokens only)", title="triage-v1 LoRA SFT")
fig.tight_layout()
fig.savefig(OUT / "day084_loss.png", dpi=120)
print("\nwrote output/metrics/day084.json and output/day084_loss.png")
