"""Scaling laws and compute budgets (Day 69).

Training compute for a dense transformer: C ≈ 6·N·D floating-point operations
(N = parameters, D = training tokens; 2·N per token for the forward pass, 4·N for the backward).

Chinchilla (Hoffmann et al., 2022, arXiv:2203.15556): for a fixed C, loss is minimised with N and
D growing in roughly equal proportion, about 20 tokens per parameter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Hoffmann et al. (2022), Approach 3 parametric fit: L(N, D) = E + A / N^alpha + B / D^beta
CHINCHILLA_FIT = {"E": 1.69, "A": 406.4, "B": 410.7, "alpha": 0.34, "beta": 0.28}
# Kaplan et al. (2020, arXiv:2001.08361) single-variable power laws (non-embedding N, nats/token)
KAPLAN = {"N_c": 8.8e13, "alpha_N": 0.076, "D_c": 5.4e13, "alpha_D": 0.095}

TOKENS_PER_PARAM = 20.0
PFLOP_DAY = 1e15 * 86_400  # one petaFLOP/s sustained for a day = 8.64e19 FLOPs


def training_flops(n_params: float, n_tokens: float) -> float:
    return 6.0 * n_params * n_tokens


def chinchilla_optimal(compute: float, tokens_per_param: float = TOKENS_PER_PARAM) -> tuple[float, float]:
    """(N, D) with D = r·N and 6·N·D = C, so N = sqrt(C / (6r))."""
    n = math.sqrt(compute / (6.0 * tokens_per_param))
    return n, tokens_per_param * n


def chinchilla_loss(n_params: float, n_tokens: float, fit: dict | None = None) -> float:
    f = fit or CHINCHILLA_FIT
    return f["E"] + f["A"] / n_params ** f["alpha"] + f["B"] / n_tokens ** f["beta"]


def parametric_optimum(compute: float, fit: dict | None = None) -> tuple[float, float]:
    """Minimise L(N, D) subject to 6ND = C, in closed form (Hoffmann et al., eq. 4)."""
    f = fit or CHINCHILLA_FIT
    a, b = f["alpha"], f["beta"]
    g = (a * f["A"] / (b * f["B"])) ** (1 / (a + b))
    n = g * (compute / 6) ** (b / (a + b))
    return n, compute / (6 * n)


def kaplan_loss_n(n_params: float) -> float:
    """Kaplan et al.: loss of a model of N non-embedding params trained to convergence."""
    return (KAPLAN["N_c"] / n_params) ** KAPLAN["alpha_N"]


def gpu_hours(compute: float, peak_flops: float, mfu: float) -> float:
    """Wall-clock GPU-hours at a given model FLOPs utilisation (MFU)."""
    return compute / (peak_flops * mfu) / 3600


@dataclass(frozen=True)
class TrainingRun:
    name: str
    params: float
    tokens: float
    reported_flops: float | None = None  # as stated in the paper, when it states one

    @property
    def flops(self) -> float:
        return training_flops(self.params, self.tokens)

    @property
    def tokens_per_param(self) -> float:
        return self.tokens / self.params


# Published (params, training tokens). Sources: GPT-3 (Brown et al. 2020, Table D.1: 3.14e23),
# Gopher (Rae et al. 2021), Chinchilla (Hoffmann et al. 2022), Llama 2 (Touvron et al. 2023),
# Llama 3 (Llama Team, AI @ Meta, 2024: 405B on 15.6T tokens, 3.8e25 FLOPs).
REFERENCE_RUNS = [
    TrainingRun("GPT-3 175B", 175e9, 300e9, 3.14e23),
    TrainingRun("Gopher 280B", 280e9, 300e9),
    TrainingRun("Chinchilla 70B", 70e9, 1.4e12),
    TrainingRun("Llama 2 7B", 7e9, 2e12),
    TrainingRun("Llama 3 8B", 8e9, 15e12),
    TrainingRun("Llama 3.1 405B", 405e9, 15.6e12, 3.8e25),
]
