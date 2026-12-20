"""Parity testing: is the exported model *the same model*?

"Same" for floating point never means bit-identical. This module makes the tolerance policy
explicit and reports more than a single max-difference number, because a tree model can differ by a
lot on a handful of rows (a float32 rounding flips one split) without changing a single decision.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import roc_auc_score


@dataclass
class ParityReport:
    n: int
    max_abs: float
    mean_abs: float
    p99_abs: float
    frac_over_atol: float  # share of rows whose |difference| exceeds ``atol``
    label_agreement: float  # share of rows given the same 0/1 decision at ``threshold``
    auc_delta: float | None  # AUC(candidate) - AUC(reference) when labels are supplied
    passed: bool
    reason: str

    def as_dict(self) -> dict:
        return asdict(self)


def compare_probabilities(
    reference,
    candidate,
    *,
    atol: float = 1e-5,
    max_frac_over_atol: float = 0.0,
    min_label_agreement: float = 1.0,
    threshold: float = 0.5,
    y_true=None,
    max_auc_drop: float | None = None,
) -> ParityReport:
    """Compare two probability vectors under an explicit tolerance policy.

    ``passed`` needs ALL of: share of rows beyond ``atol`` <= ``max_frac_over_atol``; label
    agreement >= ``min_label_agreement``; and (when ``y_true`` and ``max_auc_drop`` are given)
    AUC not lower than the reference by more than ``max_auc_drop``.
    """
    a = np.asarray(reference, dtype=np.float64).reshape(-1)
    b = np.asarray(candidate, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("NaN or infinity in a probability vector")
    diff = np.abs(a - b)
    agreement = float(np.mean((a >= threshold) == (b >= threshold)))
    frac = float(np.mean(diff > atol))
    auc_delta = None
    if y_true is not None:
        auc_delta = float(roc_auc_score(y_true, b) - roc_auc_score(y_true, a))

    reasons = []
    if frac > max_frac_over_atol:
        reasons.append(
            f"{frac:.2%} of rows differ by more than {atol:g} (allowed {max_frac_over_atol:.2%})"
        )
    if agreement < min_label_agreement:
        reasons.append(f"label agreement {agreement:.4f} < {min_label_agreement}")
    if auc_delta is not None and max_auc_drop is not None and auc_delta < -max_auc_drop:
        reasons.append(f"AUC dropped by {-auc_delta:.5f} (allowed {max_auc_drop})")
    return ParityReport(
        n=len(a),
        max_abs=float(diff.max()),
        mean_abs=float(diff.mean()),
        p99_abs=float(np.percentile(diff, 99)),
        frac_over_atol=frac,
        label_agreement=agreement,
        auc_delta=auc_delta,
        passed=not reasons,
        reason="; ".join(reasons) or "ok",
    )
