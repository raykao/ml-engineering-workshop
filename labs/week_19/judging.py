"""Day 93 helpers: agreement statistics and a small pairwise LLM judge with bias probes.

- ``cohen_kappa``: agreement between two raters corrected for chance (tested against sklearn).
- ``PairwiseJudge``: asks a local chat model "which response is better, A or B?" and reads the
  answer from the next-token logits of "A" and "B" (deterministic, no sampling).
- ``position_consistency``: judge each pair twice with the order swapped; a judge with no
  position bias gives the same winner both times.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch


def percent_agreement(a, b) -> float:
    a, b = list(a), list(b)
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def cohen_kappa(a, b) -> float:
    """kappa = (p_o − p_e) / (1 − p_e): observed agreement beyond what the raters' own label
    frequencies would produce by chance. 1 = perfect, 0 = chance level, < 0 = worse than chance."""
    a, b = list(a), list(b)
    n = len(a)
    p_o = percent_agreement(a, b)
    ca, cb = Counter(a), Counter(b)
    p_e = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n**2
    if p_e == 1:
        return 1.0 if p_o == 1 else 0.0
    return (p_o - p_e) / (1 - p_e)


def kappa_label(k: float) -> str:
    """Landis & Koch's (1977) widely used, and arbitrary, verbal scale."""
    if k < 0:
        return "poor"
    for bound, name in [(0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")]:
        if k <= bound:
            return name
    return "almost perfect"


JUDGE_SYSTEM = (
    "You are a strict reviewer. Two assistants triaged the same GitHub issue. "
    "Decide which response labels the issue correctly. Answer with a single letter: A or B."
)


def judge_prompt(issue: str, response_a: str, response_b: str) -> list[dict]:
    user = (f"Issue:\n{issue}\n\n[Response A]\n{response_a}\n\n[Response B]\n{response_b}\n\n"
            "Which response is correct? Answer A or B.")
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


@dataclass
class PairwiseJudge:
    tok: object
    model: object

    def __post_init__(self):
        self.ids = [self.tok(x, add_special_tokens=False)["input_ids"][0] for x in ("A", "B")]

    @torch.no_grad()
    def prob_a(self, issue: str, response_a: str, response_b: str) -> float:
        """P(judge says A), renormalised over the two letters."""
        text = self.tok.apply_chat_template(judge_prompt(issue, response_a, response_b),
                                            tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False)
        logits = self.model(**enc).logits[0, -1, self.ids].float()
        return float(torch.softmax(logits, -1)[0])


def position_consistency(p_a_original, p_a_swapped) -> dict:
    """Each pair judged as (X, Y) and again as (Y, X). Consistent means X wins both times or Y
    wins both times. Also reports how often the judge simply picks whatever is in slot A."""
    first = np.asarray(p_a_original) > 0.5          # X preferred in original order
    second = np.asarray(p_a_swapped) <= 0.5         # X preferred when it sits in slot B
    picks_a = np.concatenate([np.asarray(p_a_original) > 0.5, np.asarray(p_a_swapped) > 0.5])
    return {"consistent": float((first == second).mean()), "picks_slot_a": float(picks_a.mean())}
