"""A tiny mixture-of-experts (MoE) feed-forward layer with top-k routing (Day 72).

Each token is sent by a learned router to ``k`` of ``E`` expert MLPs; their outputs are mixed
with the renormalised router probabilities. A Switch-Transformer-style auxiliary loss
(Fedus et al., 2021, arXiv 2101.03961) pushes the router to spread tokens evenly.
Written for clarity: real implementations group tokens by expert instead of looping.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Expert(nn.Module):
    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.up = nn.Linear(d_model, d_hidden)
        self.down = nn.Linear(d_hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(x)))


class MoE(nn.Module):
    def __init__(self, d_model: int, d_hidden: int, num_experts: int = 8, k: int = 2):
        super().__init__()
        assert 1 <= k <= num_experts
        self.k, self.num_experts = k, num_experts
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList(Expert(d_model, d_hidden) for _ in range(num_experts))
        self.last_aux_loss = torch.tensor(0.0)
        self.last_counts = torch.zeros(num_experts, dtype=torch.long)

    def route(self, x: torch.Tensor):
        """Return (top-k expert indices, their mixing weights, full router probabilities)."""
        probs = self.router(x).softmax(dim=-1)                      # (N, E)
        weights, idx = probs.topk(self.k, dim=-1)                   # (N, k)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return idx, weights, probs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])                             # (N, d)
        idx, weights, probs = self.route(flat)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token, slot = (idx == e).nonzero(as_tuple=True)
            if token.numel():
                out[token] += weights[token, slot, None] * expert(flat[token])
        counts = torch.bincount(idx.flatten(), minlength=self.num_experts)
        self.last_counts = counts.detach()
        self.last_aux_loss = load_balancing_loss(probs, idx, self.num_experts)
        return out.reshape(shape)

    def total_and_active_params(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        per_expert = sum(p.numel() for p in self.experts[0].parameters())
        return total, total - (self.num_experts - self.k) * per_expert


def load_balancing_loss(probs: torch.Tensor, idx: torch.Tensor, num_experts: int) -> torch.Tensor:
    """E * sum_e f_e * P_e, where f_e = fraction of routed slots that went to expert e and
    P_e = mean router probability for e. Equals 1.0 when routing is perfectly uniform and grows
    to E when everything goes to one expert."""
    f = torch.bincount(idx.flatten(), minlength=num_experts).float() / idx.numel()
    p = probs.mean(dim=0)
    return num_experts * (f * p).sum()
