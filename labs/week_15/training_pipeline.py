"""The losses behind the LLM training pipeline (Day 74): SFT, reward modelling, RLHF, DPO.

Each function is a few lines on purpose -- the ideas are small, the engineering around them is not.
Month 5 uses TRL (Hugging Face's library) to run these at scale.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE = -100  # PyTorch cross_entropy's default ignore_index; HF uses the same convention


def sft_example(prompt_ids: list[int], response_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Supervised fine-tuning (SFT): train on the whole sequence, but only *score* the response.
    Prompt positions get label -100 so they contribute nothing to the loss."""
    ids = torch.tensor(prompt_ids + response_ids)
    labels = torch.tensor([IGNORE] * len(prompt_ids) + response_ids)
    return ids, labels


def causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Next-token cross-entropy: position t predicts label t+1; -100 labels are skipped."""
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1),
                           ignore_index=IGNORE)


def sequence_logprob(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Sum of log p(token) over the scored (non -100) tokens of each sequence -> shape (B,)."""
    logp = logits[:, :-1].log_softmax(-1)
    tgt = labels[:, 1:]
    mask = tgt != IGNORE
    picked = logp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (picked * mask).sum(-1)


def reward_model_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> torch.Tensor:
    """Bradley-Terry pairwise loss used to train RLHF reward models (InstructGPT eq. 1):
    -log sigmoid(r(x, y_w) - r(x, y_l)). Minimised by scoring the preferred answer higher."""
    return -F.logsigmoid(r_chosen - r_rejected).mean()


def kl_shaped_reward(reward: torch.Tensor, logp_policy: torch.Tensor, logp_ref: torch.Tensor,
                     beta: float) -> torch.Tensor:
    """The quantity RLHF's PPO stage maximises: reward-model score minus beta x (an estimate of)
    the KL divergence from the SFT model, so the policy can't drift into reward-hacking gibberish."""
    return reward - beta * (logp_policy - logp_ref)


def dpo_loss(pi_chosen: torch.Tensor, pi_rejected: torch.Tensor, ref_chosen: torch.Tensor,
             ref_rejected: torch.Tensor, beta: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct Preference Optimization (Rafailov et al. 2023, arXiv 2305.18290), eq. 7.

    Inputs are summed log-probs of whole responses. The implicit reward of a response is
    beta x (log pi - log pi_ref); the loss is Bradley-Terry on the difference of implicit rewards.
    Returns (loss, reward margin per pair). With pi == pi_ref the loss is exactly ln 2.
    """
    margin = beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected))
    return -F.logsigmoid(margin).mean(), margin.detach()
