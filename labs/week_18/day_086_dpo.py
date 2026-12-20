# %% [markdown]
# # Day 86 — Preference optimization: RLHF overview, DPO hands-on
#
# Reference solution for the Day 86 lab:
#
#     uv run python labs/week_18/day_086_dpo.py
#
# 1. The two pairwise losses behind preference tuning, from scratch: Bradley-Terry (reward model)
#    and DPO (Direct Preference Optimization).
# 2. Mine preference pairs from the Day 84 SFT (supervised fine-tuning) adapter's own mistakes on
#    training issues it never saw.
# 3. Check our DPO maths against TRL's DPOTrainer on the same pairs before any training.
# 4. Continue training the SFT adapter with DPOTrainer for a few steps on CPU, then re-evaluate.
#
# Timing: ~18 min on our heavily shared reference host (mining ~4 min, DPO ~10 min, two eval
# passes ~1.5 min each). An idle laptop is several times faster.

# %%
import json
import math
import time
from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import torch

from labs.week_17.dataprep import load_clean_splits
from labs.week_17.finetune import FinetuneConfig, ensure_adapter
from labs.week_17.triage import (
    BASE_MODEL,
    load_model,
    predict_rank,
    rows_of,
    set_threads,
    triage_metrics,
)
from labs.week_18.preference import bradley_terry_loss, dpo_loss, mine_pairs, sequence_logps

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
datasets.disable_progress_bars()
set_threads()
torch.manual_seed(0)

# %% [markdown]
# ## 1. Pairwise losses on toy numbers
#
# A reward model scores two answers; Bradley-Terry says P(chosen beats rejected) is
# sigmoid(r_chosen - r_rejected). DPO swaps the reward model for the policy's own log-probability
# ratio against a frozen reference: r(y) = beta * (log pi(y|x) - log pi_ref(y|x)).

# %%
r_c, r_r = torch.tensor([2.0, 0.5, -1.0]), torch.tensor([0.0, 0.5, 1.0])
print(f"Bradley-Terry loss on toy rewards: {bradley_terry_loss(r_c, r_r):.4f}")

logp = torch.tensor([-1.2, -3.0])  # policy == reference at the start of DPO
loss, _, _ = dpo_loss(logp[:1], logp[1:], logp[:1], logp[1:], beta=0.1)
print(f"DPO loss when policy == reference: {loss:.4f}  (log 2 = {math.log(2):.4f})")
for shift in (1.0, 5.0, 20.0):
    loss, rc, rr = dpo_loss(logp[:1] + shift, logp[1:] - shift, logp[:1], logp[1:], beta=0.1)
    print(f"  chosen +{shift:4.1f} nats, rejected -{shift:4.1f}: loss={loss:.4f}  "
          f"reward margin={float(rc - rr):.2f}")

# %% [markdown]
# ## 2. Mine preference pairs from the SFT model's mistakes
#
# The triage-v1 adapter (Day 84) trained on 320 of the 723 clean training issues. Score 160 of
# the other 403 with it. chosen = gold label, rejected = the model's best wrong label.

# %%
splits = load_clean_splits()
cfg = FinetuneConfig()
adapter_dir = ensure_adapter("triage-v1", cfg)
train = splits["train"]
held_out = train.drop(train.sample(n=cfg.n_train, random_state=cfg.seed).index)
pool = held_out.sample(n=160, random_state=0)
tok, sft_model = load_model(adapter_dir)

t0 = time.time()
pool_pred, pool_probs = predict_rank(tok, sft_model, rows_of(pool))
print(f"SFT accuracy on 160 unseen training issues: "
      f"{triage_metrics(pool['label'], pool_pred)['accuracy']:.3f}  ({time.time() - t0:.0f}s)")
pairs = mine_pairs(rows_of(pool), pool_probs)
noisy = (pool["label"] != pool["_clean_label"]).to_numpy()
pairs["noisy_label"] = noisy
print(f"pairs: {len(pairs)}  where SFT was wrong: {pairs.model_was_wrong.sum()}  "
      f"with a noisy gold label: {noisy.sum()}")
print("rejected label when SFT was wrong:",
      pairs[pairs.model_was_wrong].rejected.map(lambda m: m[0]["content"]).value_counts().to_dict())

# Keep every pair the model got wrong, plus its lowest-margin correct pairs, up to 96.
wrong = pairs[pairs.model_was_wrong]
right = pairs[~pairs.model_was_wrong].sort_values("margin")
train_pairs = (wrong if len(wrong) >= 96 else
               pd.concat([wrong, right.head(96 - len(wrong))]))
train_pairs = train_pairs.sample(frac=1.0, random_state=0).reset_index(drop=True)
print(f"training pairs: {len(train_pairs)}  (noisy gold labels among them: "
      f"{int(train_pairs.noisy_label.sum())})")
print("example pair:", json.dumps({k: train_pairs.loc[0, k] for k in ("chosen", "rejected")}))
dpo_data = datasets.Dataset.from_list(
    train_pairs[["prompt", "chosen", "rejected"]].to_dict(orient="records"))

# %% [markdown]
# ## 3. Check the from-scratch maths against TRL before training
#
# At step 0 the policy equals the reference, so the DPO loss is exactly log 2 and the implicit
# rewards are 0. The sequence log-probabilities should match TRL's ``logps/chosen``.

# %%
from peft import PeftModel
from transformers import AutoModelForCausalLM
from trl import DPOConfig, DPOTrainer

check = train_pairs.head(8)
ours_c = [sequence_logps(sft_model, tok, r.prompt, r.chosen) for r in check.itertuples()]
ours_r = [sequence_logps(sft_model, tok, r.prompt, r.rejected) for r in check.itertuples()]
print(f"ours: mean log p(chosen)={np.mean(ours_c):.4f}  mean log p(rejected)={np.mean(ours_r):.4f}")

base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
policy = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=True)
args = DPOConfig(
    output_dir=str(OUT / "dpo-trainer"),
    beta=0.1,
    learning_rate=5e-5,             # TRL's default is 1e-6 (full fine-tuning); LoRA needs more
    lr_scheduler_type="constant",
    max_steps=12,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    max_length=256,
    logging_steps=2,
    save_strategy="no",
    report_to="none",
    seed=0,
    use_cpu=True,
    bf16=False,                     # TRL defaults to bf16=True
    activation_checkpointing=False,  # TRL defaults to True (memory-saving; ~20% slower)
    dataloader_num_workers=0,
    disable_tqdm=True,
)
trainer = DPOTrainer(model=policy, args=args, train_dataset=dpo_data,
                     eval_dataset=dpo_data.select(range(8)), processing_class=tok)
print("adapters inside the trainer's model:", list(trainer.model.peft_config))
step0 = trainer.evaluate()
print(f"TRL : mean log p(chosen)={step0['eval_logps/chosen']:.4f}  "
      f"mean log p(rejected)={step0['eval_logps/rejected']:.4f}")
print(f"TRL step-0 loss={step0['eval_loss']:.4f}  reward margin={step0['eval_rewards/margins']:.4f}")

# %% [markdown]
# ## 4. Train with DPOTrainer, then re-evaluate on the clean eval split

# %%
t0 = time.time()
trainer.train()
dpo_seconds = time.time() - t0
for h in trainer.state.log_history:
    if "loss" in h:
        print(f"  step {h['step']:2d}  loss={h['loss']:.4f}  margin={h['rewards/margins']:.3f}  "
              f"reward accuracy={h['rewards/accuracies']:.2f}")
print(f"DPO training: {dpo_seconds:.0f}s")
dpo_dir = OUT / "adapters" / "triage-dpo"
trainer.model.save_pretrained(str(dpo_dir))
tok.save_pretrained(str(dpo_dir))

rows, y = rows_of(splits["eval"]), list(splits["eval"]["label"])
results = {}
for name, model in (("sft", sft_model), ("sft+dpo", trainer.model.eval())):
    t0 = time.time()
    pred, _ = predict_rank(tok, model, rows)
    results[name] = triage_metrics(y, pred)
    print(f"{name:8s} accuracy={results[name]['accuracy']:.3f}  "
          f"macro-F1={results[name]['macro_f1']:.3f}  ({time.time() - t0:.0f}s)")
    print(pd.crosstab(pd.Series(y, name="gold"), pd.Series(pred, name="predicted")))
results["dpo_seconds"] = round(dpo_seconds, 1)
results["n_pairs"] = len(train_pairs)
(OUT / "day086.json").write_text(json.dumps(results, indent=2))
