"""Model merging and knowledge distillation, from scratch.

Merging works on **task vectors**: tau = W_finetuned - W_base, one tensor per weight matrix.
These functions take and return plain ``torch.Tensor`` objects so they can be applied to any
state dict, and they mirror what mergekit and ``peft``'s ``add_weighted_adapter`` do.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def linear_merge(task_vectors: list[torch.Tensor], weights: list[float]) -> torch.Tensor:
    """Task arithmetic: sum_i w_i * tau_i."""
    return sum(w * t for w, t in zip(weights, task_vectors, strict=True))


def slerp(a: torch.Tensor, b: torch.Tensor, t: float, eps: float = 1e-8) -> torch.Tensor:
    """Spherical linear interpolation between two weight tensors (treated as flat vectors).

    Interpolates along the arc between a and b rather than the straight line, which keeps the
    norm from shrinking when a and b point in different directions. Falls back to linear
    interpolation when they are (almost) parallel.
    """
    va, vb = a.flatten().double(), b.flatten().double()
    na, nb = va / (va.norm() + eps), vb / (vb.norm() + eps)
    dot = torch.clamp(na @ nb, -1.0, 1.0)
    if dot.abs() > 0.9995:
        out = (1 - t) * va + t * vb
    else:
        theta = torch.arccos(dot)
        out = (torch.sin((1 - t) * theta) * va + torch.sin(t * theta) * vb) / torch.sin(theta)
    return out.reshape(a.shape).to(a.dtype)


def trim(tv: torch.Tensor, density: float) -> torch.Tensor:
    """Keep the top ``density`` fraction of entries by magnitude; zero the rest (TIES step 1)."""
    if density >= 1.0:
        return tv.clone()
    k = max(1, round(density * tv.numel()))
    threshold = tv.abs().flatten().kthvalue(tv.numel() - k + 1).values
    return torch.where(tv.abs() >= threshold, tv, torch.zeros_like(tv))


def ties_merge(task_vectors: list[torch.Tensor], density: float = 0.2,
               weights: list[float] | None = None) -> torch.Tensor:
    """TIES-Merging (Yadav et al. 2023): trim, elect sign, disjoint mean."""
    weights = weights or [1.0] * len(task_vectors)
    trimmed = torch.stack([w * trim(t, density) for w, t in zip(weights, task_vectors, strict=True)])
    elected = torch.sign(trimmed.sum(dim=0))                       # majority sign by total mass
    agree = (torch.sign(trimmed) == elected) & (trimmed != 0)
    total = (trimmed * agree).sum(dim=0)
    count = agree.sum(dim=0).clamp(min=1)
    return total / count


def dare(tv: torch.Tensor, drop_rate: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """DARE (Yu et al. 2024): drop each delta with probability p, rescale survivors by 1/(1-p)."""
    if drop_rate <= 0:
        return tv.clone()
    keep = torch.rand(tv.shape, generator=generator) >= drop_rate
    return torch.where(keep, tv / (1 - drop_rate), torch.zeros_like(tv))


def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                      labels: torch.Tensor | None = None, temperature: float = 2.0,
                      alpha: float = 0.5) -> torch.Tensor:
    """Hinton et al. (2015) logit distillation.

    alpha * T^2 * KL(teacher_T || student_T) + (1 - alpha) * cross-entropy(student, labels).
    The T^2 factor keeps the soft-target gradients on the same scale as the hard-label ones.
    """
    t = temperature
    soft = F.kl_div(F.log_softmax(student_logits / t, -1), F.log_softmax(teacher_logits / t, -1),
                    log_target=True, reduction="batchmean") * t * t
    if labels is None or alpha >= 1.0:
        return soft
    return alpha * soft + (1 - alpha) * F.cross_entropy(student_logits, labels)
