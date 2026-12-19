"""Evaluation toolkit for binary classifiers (Day 12 onwards).

The centrepiece is ``evaluate()``: give it labels and predicted probabilities and it returns a
metrics dictionary (with bootstrap confidence intervals), optionally saves diagnostic plots, and
``to_markdown()`` turns the result into an eval report you can paste into a pull request.

Threshold selection is cost-based: describe what a false positive and a false negative cost in
your scenario with ``CostModel`` and let ``choose_threshold()`` find the cheapest operating point.
Always choose the threshold on validation data and *report* on test data.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class CostModel:
    """Cost (in any unit, e.g. dollars) of each outcome for a single run."""

    fp: float  # flagged as risky, but would have passed
    fn: float  # not flagged, and it failed
    tp: float = 0.0  # flagged, and it would have failed
    tn: float = 0.0  # not flagged, and it passed

    def bayes_threshold(self) -> float:
        """Optimal threshold for *calibrated* probabilities: flag when p * benefit > (1-p) * cost.

        Flag a run when the expected cost of flagging is lower than not flagging:
        p*tp + (1-p)*fp < p*fn + (1-p)*tn  <=>  p > (fp - tn) / ((fp - tn) + (fn - tp)).
        """
        return (self.fp - self.tn) / ((self.fp - self.tn) + (self.fn - self.tp))


def confusion_counts(y_true, y_prob, threshold: float = 0.5) -> dict[str, int]:
    """Return tn, fp, fn, tp when flagging every probability >= ``threshold``."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def expected_cost(y_true, y_prob, threshold: float, costs: CostModel) -> float:
    """Average cost per run of operating at ``threshold``."""
    c = confusion_counts(y_true, y_prob, threshold)
    total = c["tp"] * costs.tp + c["fp"] * costs.fp + c["fn"] * costs.fn + c["tn"] * costs.tn
    return total / len(np.asarray(y_true))


def cost_curve(
    y_true, y_prob, costs: CostModel, thresholds: np.ndarray | None = None
) -> pd.DataFrame:
    """Expected cost per run, precision, recall and flag rate for a sweep of thresholds."""
    if thresholds is None:
        thresholds = np.round(np.linspace(0.01, 0.99, 99), 2)
    y_true = np.asarray(y_true)
    rows = []
    for t in thresholds:
        c = confusion_counts(y_true, y_prob, t)
        flagged = c["tp"] + c["fp"]
        rows.append({
            "threshold": float(t),
            "cost_per_run": expected_cost(y_true, y_prob, t, costs),
            "precision": c["tp"] / flagged if flagged else np.nan,
            "recall": c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else np.nan,
            "flag_rate": flagged / len(y_true),
        })
    return pd.DataFrame(rows)


def choose_threshold(
    y_true, y_prob, costs: CostModel, thresholds: np.ndarray | None = None
) -> tuple[float, float]:
    """Return (threshold, cost_per_run) minimising expected cost on the given data."""
    curve = cost_curve(y_true, y_prob, costs, thresholds)
    best = curve.loc[curve["cost_per_run"].idxmin()]
    return float(best["threshold"]), float(best["cost_per_run"])


def bootstrap_ci(
    y_true,
    y_prob,
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = 1_000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile bootstrap confidence interval for ``metric(y, p)``.

    Resamples rows with replacement (the Day 9 bootstrap), skipping resamples that contain only
    one class (ranking metrics are undefined there).
    """
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():
            continue
        stats.append(metric(y_true[idx], y_prob[idx]))
    lo, hi = np.percentile(stats, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(metric(y_true, y_prob)), float(lo), float(hi)


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    """Threshold-free and threshold-dependent metrics in one flat dictionary."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "n": len(y_true),
        "base_rate": float(y_true.mean()),
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-15, 1 - 1e-15), labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "flag_rate": float(y_pred.mean()),
        **confusion_counts(y_true, y_prob, threshold),
    }


def save_plots(y_true, y_prob, threshold: float, out_dir: Path, name: str,
               costs: CostModel | None = None) -> list[Path]:
    """Save ROC, precision-recall, calibration and (optionally) cost-curve plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    n_panels = 5 if costs else 4
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4.5))

    RocCurveDisplay.from_predictions(y_true, y_prob, ax=axes[0], name=name, plot_chance_level=True)
    axes[0].set_title("ROC curve")
    PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=axes[1], name=name,
                                            plot_chance_level=True)
    axes[1].set_title("Precision-recall curve")

    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
    axes[2].plot([0, 1], [0, 1], "k--", label="perfectly calibrated")
    axes[2].plot(mean_pred, frac_pos, "o-", label=name)
    axes[2].set_xlabel("mean predicted probability")
    axes[2].set_ylabel("observed failure rate")
    axes[2].set_title("Reliability diagram")
    axes[2].legend()

    ConfusionMatrixDisplay.from_predictions(y_true, (y_prob >= threshold).astype(int),
                                            ax=axes[3], colorbar=False,
                                            display_labels=["pass", "fail"])
    axes[3].set_title(f"Confusion matrix @ {threshold:.2f}")

    if costs:
        curve = cost_curve(y_true, y_prob, costs)
        axes[4].plot(curve["threshold"], curve["cost_per_run"])
        axes[4].axvline(threshold, color="r", ls="--", label=f"chosen {threshold:.2f}")
        axes[4].set_xlabel("threshold")
        axes[4].set_ylabel("expected cost per run")
        axes[4].set_title("Cost curve")
        axes[4].legend()

    fig.tight_layout()
    path = out_dir / f"{name}_eval.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return [path]


def evaluate(
    y_true,
    y_prob,
    *,
    threshold: float = 0.5,
    costs: CostModel | None = None,
    name: str = "model",
    out_dir: Path | None = None,
    n_boot: int = 1_000,
    seed: int = 0,
) -> dict:
    """Evaluate predicted probabilities and return a report dictionary.

    The report contains ``metrics`` (see ``compute_metrics``), 95% bootstrap confidence
    intervals for ROC-AUC, average precision and (if ``costs``) cost per run, plus the paths of
    any saved plots. Pass a threshold chosen on *validation* data; this function never tunes it.
    """
    metrics = compute_metrics(y_true, y_prob, threshold)
    ci = {
        "roc_auc": bootstrap_ci(y_true, y_prob, roc_auc_score, n_boot=n_boot, seed=seed),
        "average_precision": bootstrap_ci(y_true, y_prob, average_precision_score,
                                          n_boot=n_boot, seed=seed),
    }
    if costs:
        metrics["cost_per_run"] = expected_cost(y_true, y_prob, threshold, costs)
        ci["cost_per_run"] = bootstrap_ci(
            y_true, y_prob, lambda y, p: expected_cost(y, p, threshold, costs),
            n_boot=n_boot, seed=seed,
        )
    plots = save_plots(y_true, y_prob, threshold, out_dir, name, costs) if out_dir else []
    return {
        "name": name,
        "metrics": metrics,
        "ci": ci,
        "costs": asdict(costs) if costs else None,
        "plots": [str(p) for p in plots],
    }


def to_markdown(reports: list[dict], title: str = "Evaluation report") -> str:
    """Render one or more ``evaluate()`` results as a Markdown comparison table."""
    def fmt_ci(r, key):
        if key not in r["ci"]:
            return f"{r['metrics'].get(key, float('nan')):.3f}"
        point, lo, hi = r["ci"][key]
        return f"{point:.3f} [{lo:.3f}, {hi:.3f}]"

    lines = [f"## {title}", ""]
    first = reports[0]["metrics"]
    lines.append(f"Evaluated on n = {first['n']:,} examples, base failure rate "
                 f"{first['base_rate']:.1%}. Intervals are 95% bootstrap CIs.")
    if reports[0]["costs"]:
        c = reports[0]["costs"]
        lines.append(f"Cost model: FP = {c['fp']}, FN = {c['fn']}, TP = {c['tp']}, TN = {c['tn']}.")
    header = ("| Model | ROC-AUC | Avg precision | Log loss | Brier | Threshold | Precision "
              "| Recall | F1 | Flag rate | Cost / run |")
    lines += ["", header, "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in reports:
        m = r["metrics"]
        cost = fmt_ci(r, "cost_per_run") if "cost_per_run" in m else "n/a"
        lines.append(
            f"| {r['name']} | {fmt_ci(r, 'roc_auc')} | {fmt_ci(r, 'average_precision')} "
            f"| {m['log_loss']:.3f} | {m['brier']:.3f} | {m['threshold']:.2f} "
            f"| {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} "
            f"| {m['flag_rate']:.1%} | {cost} |"
        )
    plots = [p for r in reports for p in r["plots"]]
    if plots:
        lines += ["", "Plots: " + ", ".join(f"`{Path(p).name}`" for p in plots)]
    return "\n".join(lines) + "\n"
