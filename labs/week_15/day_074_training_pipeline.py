# %% [markdown]
# # Day 74 — The LLM training pipeline: pretraining -> SFT -> RLHF / DPO
#
# Conceptual day, small hands-on checks: build an SFT example with prompt masking and confirm our
# loss equals transformers' own; score answers by log-probability; see the reward-model and DPO
# losses behave as the papers say; then run DPO on Week 14's tiny GPT and watch a preference get
# learned (and the price paid for it).
#
#     uv run python labs/week_15/day_074_training_pipeline.py
#
# About 1-2 minutes on CPU.

# %%
import copy
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from labs.week_14.train import CHECKPOINT_DIR, load_char_data, train_or_load
from labs.week_15.llm import MODEL_ID
from labs.week_15.training_pipeline import (
    IGNORE,
    causal_lm_loss,
    dpo_loss,
    reward_model_loss,
    sequence_logprob,
    sft_example,
)

torch.manual_seed(0)
torch.set_num_threads(4)

# %% [markdown]
# ## Step 1 — An SFT example: the prompt is context, only the response is scored

# %%
tok = AutoTokenizer.from_pretrained(MODEL_ID)
lm = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
msgs = [{"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "What does a load balancer do?"}]
answer = "It spreads incoming requests across several servers so no single one is overloaded."
prompt_ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=False)
full_ids = tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer}], return_dict=False)
assert full_ids[: len(prompt_ids)] == prompt_ids, "template prefix property"
ids, labels = sft_example(prompt_ids, full_ids[len(prompt_ids):])
n_scored = int((labels != IGNORE).sum())
print(f"SFT example: {len(ids)} tokens, {len(prompt_ids)} masked prompt tokens, {n_scored} scored")
print("scored text:", repr(tok.decode(labels[labels != IGNORE])))
with torch.no_grad():
    out = lm(input_ids=ids[None], labels=labels[None])
    ours = causal_lm_loss(out.logits, labels[None])
    unmasked = causal_lm_loss(out.logits, ids[None])
print(f"loss (transformers, labels=) {out.loss:.4f} | ours {ours:.4f} | "
      f"if the prompt were scored too {unmasked:.4f}")

# %% [markdown]
# ## Step 2 — Log-probability of a whole answer: the quantity RLHF and DPO push around

# %%
def answer_logprob(question: str, reply: str) -> float:
    p = tok.apply_chat_template([{"role": "user", "content": question}],
                                add_generation_prompt=True, return_dict=False)
    f = tok.apply_chat_template([{"role": "user", "content": question},
                                 {"role": "assistant", "content": reply}], return_dict=False)
    i, lab = sft_example(p, f[len(p):])
    with torch.no_grad():
        return float(sequence_logprob(lm(input_ids=i[None]).logits, lab[None])[0])


q = "What is the capital of France?"
for reply in ["The capital of France is Paris.", "The capital of France is Lyon.",
              "Paris.", "I don't know."]:
    print(f"log p({reply!r:36s} | {q!r}) = {answer_logprob(q, reply):7.2f}")

# %% [markdown]
# ## Step 3 — The two preference losses, by the numbers

# %%
r_w, r_l = torch.tensor([2.0, 0.5, -1.0]), torch.tensor([0.0, 0.5, 1.0])
print(f"\nreward-model loss per pair (r_chosen - r_rejected = 2, 0, -2): "
      f"{[round(reward_model_loss(a[None], b[None]).item(), 4) for a, b in zip(r_w, r_l)]}")
lp = torch.tensor([-20.0])
print(f"DPO loss when policy == reference: {dpo_loss(lp, lp - 3, lp, lp - 3)[0].item():.4f} "
      f"(ln 2 = {math.log(2):.4f})")
loss, margin = dpo_loss(lp + 2, lp - 3 - 2, lp, lp - 3, beta=0.1)
print(f"policy raised chosen by 2 nats and lowered rejected by 2: margin {margin.item():.2f}, "
      f"loss {loss.item():.4f}")

# %% [markdown]
# ## Step 4 — DPO on the tiny GPT: teach it to SHOUT
#
# Preference pairs built automatically from Shakespeare: same prompt, chosen = the true
# continuation in CAPITALS, rejected = the true continuation as written. A frozen copy of the
# model is the reference. We track the DPO loss, the implicit-reward margin, how often the
# chosen answer wins, the share of capital letters the model now generates, and how much worse
# it has become at predicting ordinary Shakespeare (the "alignment tax").

# %%
policy, vocab = train_or_load(CHECKPOINT_DIR, verbose=False)
reference = copy.deepcopy(policy).eval()
for p in reference.parameters():
    p.requires_grad_(False)
data = load_char_data()
P, R = 24, 24                                   # prompt and response lengths (48 <= block_size 64)
gen = torch.Generator().manual_seed(0)


def preference_batch(n: int, source: torch.Tensor):
    starts = torch.randint(0, len(source) - P - R, (n,), generator=gen)
    prompts = [source[s:s + P].tolist() for s in starts]
    resp = [vocab.decode(source[s + P:s + P + R].tolist()) for s in starts]
    chosen = [torch.tensor(p + vocab.encode(r.upper())) for p, r in zip(prompts, resp)]
    rejected = [torch.tensor(p + vocab.encode(r)) for p, r in zip(prompts, resp)]
    labels = lambda xs: torch.stack([torch.cat([torch.full((P,), IGNORE), x[P:]]) for x in xs])
    return torch.stack(chosen), labels(chosen), torch.stack(rejected), labels(rejected)


def logps(model, ids, labels):
    logits, _ = model(ids)
    return sequence_logprob(logits, labels)


@torch.no_grad()
def caps_share(model, n: int = 8) -> float:
    model.eval()
    g = torch.Generator().manual_seed(1)
    starts = torch.randint(0, len(data.val) - P, (n,), generator=g)
    prompts = torch.stack([data.val[s:s + P] for s in starts])
    out = model.generate(prompts, 40, temperature=0.8, generator=g)[:, P:]
    text = "".join(vocab.decode(row.tolist()) for row in out)
    letters = [c for c in text if c.isalpha()]
    return sum(c.isupper() for c in letters) / max(1, len(letters)), text[:40]


@torch.no_grad()
def val_loss(model) -> float:
    model.eval()
    g = torch.Generator().manual_seed(2)
    s = torch.randint(0, len(data.val) - 65, (64,), generator=g)
    x = torch.stack([data.val[i:i + 64] for i in s])
    y = torch.stack([data.val[i + 1:i + 65] for i in s])
    return model(x, y)[1].item()


share0, sample0 = caps_share(policy)
print(f"\nbefore DPO: capital letters in samples {share0:.0%}, val loss {val_loss(policy):.3f}")
print(f"  sample: {sample0!r}")
opt = torch.optim.AdamW(policy.parameters(), lr=5e-5, weight_decay=0.0)
for step in range(1, 81):
    policy.train()
    cw, lw, cl, ll = preference_batch(32, data.train)
    with torch.no_grad():
        ref_w, ref_l = logps(reference, cw, lw), logps(reference, cl, ll)
    loss, margin = dpo_loss(logps(policy, cw, lw), logps(policy, cl, ll), ref_w, ref_l, beta=0.1)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step in (1, 10, 20, 40, 80):
        share, _ = caps_share(policy)
        print(f"step {step:3d}: DPO loss {loss.item():.4f}, mean margin {margin.mean():6.2f}, "
              f"chosen wins {(margin > 0).float().mean():4.0%}, caps share {share:4.0%}, "
              f"val loss {val_loss(policy):.3f}")
share1, sample1 = caps_share(policy)
print(f"after DPO sample: {sample1!r}")
