"""Preference optimisation from scratch: Bradley-Terry reward loss, DPO loss, sequence log-probs.

These are the few lines of maths behind TRL's ``DPOTrainer`` (loss_type="sigmoid"). The Day 86
lab checks them against TRL's own numbers, then uses TRL to train.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from labs.week_17.dataprep import to_messages
from labs.week_17.issues import LABELS


def bradley_terry_loss(reward_chosen: torch.Tensor, reward_rejected: torch.Tensor) -> torch.Tensor:
    """Reward-model loss: -log sigmoid(r_chosen - r_rejected), averaged over pairs."""
    return -F.logsigmoid(reward_chosen - reward_rejected).mean()


def dpo_loss(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor,
             ref_chosen: torch.Tensor, ref_rejected: torch.Tensor, beta: float = 0.1):
    """Direct Preference Optimization loss (Rafailov et al. 2023) from sequence log-probabilities.

    Returns (mean loss, chosen implicit rewards, rejected implicit rewards). The implicit reward
    of a completion is beta * (log pi(y|x) - log pi_ref(y|x)).
    """
    chosen_rewards = beta * (policy_chosen - ref_chosen)
    rejected_rewards = beta * (policy_rejected - ref_rejected)
    loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
    return loss, chosen_rewards.detach(), rejected_rewards.detach()


def _prompt_and_full(tok, prompt: list[dict], completion: list[dict]) -> tuple[list[int], list[int]]:
    p = tok.apply_chat_template(prompt, add_generation_prompt=True, tokenize=False)
    f = tok.apply_chat_template(prompt + completion, tokenize=False)
    if not f.startswith(p):
        raise ValueError("chat template does not render the prompt as a prefix of prompt+completion")
    p_ids = tok(p, add_special_tokens=False)["input_ids"]
    f_ids = tok(f, add_special_tokens=False)["input_ids"]
    if f_ids[: len(p_ids)] != p_ids:
        raise ValueError("prompt tokens are not a prefix of prompt+completion tokens")
    return p_ids, f_ids


@torch.no_grad()
def sequence_logps(model, tok, prompt: list[dict], completion: list[dict]) -> float:
    """Sum of log p(token) over the completion tokens only, as DPO uses it."""
    p_ids, f_ids = _prompt_and_full(tok, prompt, completion)
    ids = torch.tensor([f_ids])
    logits = model(input_ids=ids).logits[0, :-1].float()
    logps = torch.log_softmax(logits, -1).gather(-1, ids[0, 1:, None])[:, 0]
    return float(logps[len(p_ids) - 1:].sum())


def mine_pairs(rows: list[dict], probs: np.ndarray, labels: list[str] = LABELS) -> pd.DataFrame:
    """Turn a model's label probabilities into preference pairs.

    chosen = the gold label; rejected = the model's highest-scoring wrong label (its prediction
    when it is wrong, its runner-up when it is right). Hard negatives teach the most.
    """
    out = []
    for row, p in zip(rows, probs, strict=True):
        gold = labels.index(row["label"])
        masked = p.copy()
        masked[gold] = -np.inf
        neg = int(masked.argmax())
        msgs = to_messages(row)
        out.append({
            "prompt": msgs[:-1],
            "chosen": [{"role": "assistant", "content": labels[gold]}],
            "rejected": [{"role": "assistant", "content": labels[neg]}],
            "model_was_wrong": bool(p.argmax() != gold),
            "margin": float(p[gold] - p[neg]),
            "issue_id": row["issue_id"],
        })
    return pd.DataFrame(out)
