# %% [markdown]
# # Day 87 — Merging adapters, model merging, knowledge distillation
#
# Reference solution for the Day 87 lab (run Day 86 first: section 3 uses its DPO adapter):
#
#     uv run python labs/week_18/day_087_merging_distillation.py
#
# 1. merge_and_unload: fold the LoRA update into the base weights; check outputs are unchanged
#    and measure the inference speed-up.
# 2. Task vectors (merged minus base weights): scale them, sparsify them with DARE and TIES-style
#    trimming, and see what that does to triage accuracy.
# 3. Merge two adapters (SFT and SFT+DPO): peft's add_weighted_adapter("cat") equals our own linear
#    merge of task vectors; then SLERP between the two fine-tunes.
# 4. Knowledge distillation: train a tiny TF-IDF classifier on the LLM teacher's soft labels.
#
# Timing: ~15 min on our heavily shared reference host (nine 149-issue evals plus two teacher
# passes); teacher outputs are cached in labs/week_18/output for re-runs.

# %%
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from labs.week_17.dataprep import issue_text, load_clean_splits
from labs.week_17.finetune import FinetuneConfig, ensure_adapter
from labs.week_17.issues import LABELS
from labs.week_17.triage import (
    label_logits,
    load_model,
    rows_of,
    set_threads,
    softmax,
    triage_metrics,
)
from labs.week_18.merging import dare, distillation_loss, linear_merge, slerp, ties_merge

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
set_threads()
torch.manual_seed(0)
splits = load_clean_splits()
ev = splits["eval"]          # all 149 issues: 64-issue samples gave misleading rankings
ev_rows, ev_y = rows_of(ev), list(ev["label"])


def acc(tok, model, rows=ev_rows, y=ev_y) -> float:
    pred = softmax(label_logits(tok, model, rows)).argmax(1)
    return triage_metrics(y, [LABELS[k] for k in pred])["accuracy"]


# %% [markdown]
# ## 1. merge_and_unload: same outputs, plain model, faster inference

# %%
sft_dir = ensure_adapter("triage-v1", FinetuneConfig())
tok, peft_model = load_model(sft_dir)
probe = ev_rows[:16]
t0 = time.perf_counter()
logits_adapter = label_logits(tok, peft_model, probe)
t_adapter = time.perf_counter() - t0

merged = copy.deepcopy(peft_model).merge_and_unload()
t0 = time.perf_counter()
logits_merged = label_logits(tok, merged, probe)
t_merged = time.perf_counter() - t0
print(f"type after merge: {type(merged).__name__}")
print(f"max |logit difference| adapter vs merged: {np.abs(logits_adapter - logits_merged).max():.2e}")
print(f"16 prompts: adapter {t_adapter:.1f}s, merged {t_merged:.1f}s")

# %% [markdown]
# ## 2. Task vectors: tau = W_merged - W_base for every weight LoRA touched

# %%
_, base = load_model()
base_sd = {k: v.clone() for k, v in base.state_dict().items()}
merged_sd = merged.state_dict()
tau = {k: merged_sd[k] - base_sd[k] for k in base_sd if not torch.equal(merged_sd[k], base_sd[k])}
n_params = sum(t.numel() for t in tau.values())
print(f"task vector: {len(tau)} weight matrices, {n_params / 1e6:.1f}M entries "
      f"(the adapter itself has {sum(p.numel() for n, p in peft_model.named_parameters() if 'lora_' in n) / 1e6:.2f}M)")


def apply(task_vector: dict, model=base) -> torch.nn.Module:
    """Load base + task_vector into ``model`` in place and return it."""
    sd = {k: base_sd[k] + task_vector[k] if k in task_vector else base_sd[k] for k in base_sd}
    model.load_state_dict(sd)
    return model


g = torch.Generator().manual_seed(0)
variants = {
    "base (lambda=0)": {},
    "lambda=0.5": {k: 0.5 * v for k, v in tau.items()},
    "lambda=1.0 (= merged)": tau,
    "lambda=1.5": {k: 1.5 * v for k, v in tau.items()},
    "DARE drop 90%": {k: dare(v, 0.9, g) for k, v in tau.items()},
    "TIES trim to top 20%": {k: ties_merge([v], density=0.2) for k, v in tau.items()},
}
results = {}
for name, tv in variants.items():
    t0 = time.time()
    results[name] = acc(tok, apply(tv))
    print(f"  {name:24s} accuracy={results[name]:.3f}  ({time.time() - t0:.0f}s)")

# %% [markdown]
# ## 3. Merging two fine-tunes of the same base: SFT and SFT+DPO

# %%
dpo_dir = OUT / "adapters" / "triage-dpo"
if not (dpo_dir / "adapter_config.json").exists():
    raise SystemExit("Run labs/week_18/day_086_dpo.py first (it saves the triage-dpo adapter).")
_, dpo_peft = load_model(dpo_dir)
dpo_merged_sd = copy.deepcopy(dpo_peft).merge_and_unload().state_dict()
tau_dpo = {k: dpo_merged_sd[k] - base_sd[k] for k in tau}

# peft: concatenate the two adapters' A and B matrices with weights 0.5 / 0.5 (rank 8 + 8 = 16).
peft_model.load_adapter(str(dpo_dir), adapter_name="dpo")
peft_model.add_weighted_adapter(["default", "dpo"], [0.5, 0.5], "half_half", combination_type="cat")
peft_model.set_adapter("half_half")
ours = apply({k: linear_merge([tau[k], tau_dpo[k]], [0.5, 0.5]) for k in tau})
diff = np.abs(label_logits(tok, peft_model, probe) - label_logits(tok, ours, probe)).max()
print(f"peft add_weighted_adapter('cat') vs our linear merge: max |logit diff| = {diff:.2e}")

for t in (0.0, 0.5, 1.0):
    merged_t = {k: slerp(base_sd[k] + tau[k], base_sd[k] + tau_dpo[k], t) - base_sd[k] for k in tau}
    results[f"SLERP t={t}"] = acc(tok, apply(merged_t))
    print(f"  SLERP(SFT, SFT+DPO, t={t}) accuracy={results[f'SLERP t={t}']:.3f}")

# %% [markdown]
# ## 4. Knowledge distillation: LLM teacher -> TF-IDF student
#
# The teacher is the SFT model. It labels 160 training issues it never saw (soft labels = its
# probabilities over the four labels). The student is a linear classifier on TF-IDF features,
# trained with the Hinton loss on those soft labels, on the gold labels, or on a mix.

# %%
cfg = FinetuneConfig()
train = splits["train"]
held_out = train.drop(train.sample(n=cfg.n_train, random_state=cfg.seed).index)
pool = held_out.sample(n=160, random_state=0)
full_eval = splits["eval"]


def cached_logits(name: str, df) -> np.ndarray:
    path = OUT / f"teacher_logits_{name}.npy"
    if not path.exists():
        np.save(path, label_logits(tok, merged, rows_of(df)))   # merged == SFT model, faster
    return np.load(path)


t0 = time.time()
teacher_pool, teacher_eval = cached_logits("pool160", pool), cached_logits("eval", full_eval)
print(f"teacher logits ready ({time.time() - t0:.0f}s)")
teacher_eval_pred = [LABELS[k] for k in teacher_eval.argmax(1)]
print(f"teacher on eval: {triage_metrics(full_eval['label'], teacher_eval_pred)['accuracy']:.3f}")

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
x_pool = torch.tensor(vec.fit_transform(pool.apply(issue_text, axis=1)).toarray(), dtype=torch.float32)
x_eval = torch.tensor(vec.transform(full_eval.apply(issue_text, axis=1)).toarray(), dtype=torch.float32)
y_pool = torch.tensor([LABELS.index(v) for v in pool["label"]])
t_logits = torch.tensor(teacher_pool)


def train_student(alpha: float, temperature: float = 2.0, seed: int = 0) -> list[str]:
    torch.manual_seed(seed)
    student = torch.nn.Linear(x_pool.shape[1], len(LABELS))
    opt = torch.optim.AdamW(student.parameters(), lr=0.05, weight_decay=1e-3)
    for _ in range(300):
        loss = distillation_loss(student(x_pool), t_logits, y_pool, temperature, alpha)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return [LABELS[k] for k in student(x_eval).argmax(1)]


distill = {}
for name, alpha in (("gold labels only (alpha=0)", 0.0), ("mix (alpha=0.5)", 0.5),
                    ("teacher only (alpha=1)", 1.0)):
    pred = train_student(alpha)
    m = triage_metrics(full_eval["label"], pred)
    agree = float(np.mean([p == q for p, q in zip(pred, teacher_eval_pred, strict=True)]))
    distill[name] = {**m, "agreement_with_teacher": agree}
    print(f"  student, {name:27s} accuracy={m['accuracy']:.3f}  macro-F1={m['macro_f1']:.3f}  "
          f"agrees with teacher={agree:.3f}")

(OUT / "day087.json").write_text(json.dumps({"merging": results, "distillation": distill}, indent=2))
