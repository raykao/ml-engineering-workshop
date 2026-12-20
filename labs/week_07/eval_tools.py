"""Evaluation tools for Day 35: bootstrap intervals, slice metrics, calibration, robustness, errors."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score


def bootstrap_ci(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y: np.ndarray,
    p: np.ndarray,
    n_boot: int = 500,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """(point estimate, lower, upper). Resamples rows; skips resamples where `metric` is undefined."""
    rng = np.random.default_rng(seed)
    point = metric(y, p)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        try:
            stats.append(metric(y[idx], p[idx]))
        except ValueError:  # e.g. only one class in the resample
            continue
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def slice_metrics(df: pd.DataFrame, y: np.ndarray, p: np.ndarray, by: list[str], min_n: int = 100) -> pd.DataFrame:
    """AUC (with 95% bootstrap interval), failure rate and mean prediction for every value of every column."""
    overall = roc_auc_score(y, p)
    rows = []
    for col in by:
        for value, idx in df.groupby(col).indices.items():
            if len(idx) < min_n or len(set(y[idx])) < 2:
                continue
            auc, lo, hi = bootstrap_ci(roc_auc_score, y[idx], p[idx], n_boot=300)
            rows.append(
                {
                    "slice": f"{col}={value}",
                    "n": len(idx),
                    "actual_rate": y[idx].mean(),
                    "mean_pred": p[idx].mean(),
                    "auc": auc,
                    "ci_low": lo,
                    "ci_high": hi,
                    "significantly_worse": bool(hi < overall),
                }
            )
    return pd.DataFrame(rows).sort_values("auc").reset_index(drop=True)


def reliability_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    edges = np.linspace(0, 1, bins + 1)
    ids = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = [
        {"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(m.sum()), "mean_pred": p[m].mean(), "actual": y[m].mean()}
        for b in range(bins)
        if (m := ids == b).any()
    ]
    return pd.DataFrame(rows)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """ECE: size-weighted average gap between predicted probability and observed frequency per bin."""
    t = reliability_table(y, p, bins)
    return float((t.n * (t.mean_pred - t.actual).abs()).sum() / t.n.sum())


def tabular_robustness(
    score: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    seed: int = 0,
) -> pd.DataFrame:
    """AUC after perturbing a copy of the test features the way production data actually breaks."""
    rng = np.random.default_rng(seed)
    num = [i for i, n in enumerate(feature_names) if n.startswith("num__")]
    cases: dict[str, np.ndarray] = {"clean": x}
    for sigma in (0.25, 0.5, 1.0):
        noisy = x.copy()
        noisy[:, num] += rng.normal(0, sigma, size=(len(x), len(num))).astype(np.float32)
        cases[f"gaussian noise on numeric features, sigma={sigma}"] = noisy
    broken = x.copy()
    broken[:, feature_names.index("num__cache_hit")] = 0.0  # imputed value after the cache telemetry breaks
    broken[:, feature_names.index("num__missingindicator_cache_hit")] = 0.0
    cases["cache_hit telemetry lost (imputed, indicator off)"] = broken
    zeroed = x.copy()
    zeroed[:, feature_names.index("num__author_recent_failures")] = 0.0
    cases["author_recent_failures column zeroed"] = zeroed
    table = pd.DataFrame([{"case": name, "auc": roc_auc_score(y, score(xp))} for name, xp in cases.items()])
    table["delta"] = table.auc - table.auc.iloc[0]
    return table


def perturb_images(x: torch.Tensor, kind: str, level: float, seed: int = 0) -> torch.Tensor:
    """Perturbations of standardized images: noise (sigma), brightness (additive shift), occlude (patch px)."""
    if kind == "noise":
        gen = torch.Generator().manual_seed(seed)
        return x + level * torch.randn(x.shape, generator=gen)
    if kind == "brightness":
        return x + level
    if kind == "occlude":
        out = x.clone()
        k = int(level)
        out[:, :, 14 - k // 2 : 14 + k // 2, 14 - k // 2 : 14 + k // 2] = x.min()
        return out
    raise ValueError(kind)


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> pd.DataFrame:
    rows = []
    for c, name in enumerate(classes):
        hit = (y_pred[y_true == c] == c).astype(float)
        _, lo, hi = bootstrap_ci(lambda _y, p: float(p.mean()), hit, hit, n_boot=300)
        rows.append({"class": name, "n": len(hit), "recall": hit.mean(), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows).sort_values("recall").reset_index(drop=True)


def top_confusions(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str], k: int = 5) -> pd.DataFrame:
    n = len(classes)
    m = np.zeros((n, n), dtype=int)
    np.add.at(m, (y_true, y_pred), 1)
    np.fill_diagonal(m, 0)
    order = np.dstack(np.unravel_index(np.argsort(-m, axis=None), m.shape))[0][:k]
    return pd.DataFrame([{"true": classes[i], "predicted": classes[j], "count": int(m[i, j])} for i, j in order])


def to_markdown(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """Minimal pipe table so the report needs no extra dependency."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = [format(v, floatfmt) if isinstance(v, float | np.floating) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
