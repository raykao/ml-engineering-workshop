"""Continuous-training building blocks for Day 54.

* ``decide``: a retraining *trigger policy* (schedule, drift, performance) with guards.
* ``evaluate_gate``: a champion/challenger promotion gate built on paired bootstraps.
* ``register`` / ``promote`` / ``rollback``: the MLflow Model Registry *alias* workflow.
* ``bucket`` / ``assign_arm`` / ``srm_check``: deterministic A/B assignment and a sample-ratio check.
* ``ShadowRunner``: serve the champion, silently score the challenger on the same traffic.

Nothing here retrains by itself; ``retrain.py`` wires the pieces into a runnable job.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from scipy import stats
from sklearn.metrics import brier_score_loss

from labs.week_11.evalkit import auc, paired_bootstrap, slice_report

CHAMPION, CHALLENGER, PREVIOUS = "champion", "challenger", "previous-champion"
SKOPS_TRUSTED = {
    "logreg": ["numpy.dtype"],
    "hgb": ["numpy.dtype", "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"],
}


# --------------------------------------------------------------------------- triggers
@dataclass(frozen=True)
class Signals:
    """What the monitoring job knows today. ``None`` means "not measurable yet"."""

    model_age_days: float
    max_feature_psi: float
    score_psi: float
    labelled_rows_since_training: int
    recent_auc: float | None
    training_auc: float
    days_since_last_retrain: float


@dataclass(frozen=True)
class Policy:
    max_age_days: float = 30
    psi_alert: float = 0.25
    auc_drop: float = 0.03
    min_labelled_rows: int = 2000
    cooldown_days: float = 3


@dataclass
class Decision:
    retrain: bool
    reasons: list[str] = field(default_factory=list)
    blocked_by: list[str] = field(default_factory=list)


def decide(signals: Signals, policy: Policy = Policy()) -> Decision:
    """Why retrain, and why not. Guards *block* a trigger; they never create one."""
    reasons = []
    if signals.model_age_days >= policy.max_age_days:
        reasons.append(f"schedule: model is {signals.model_age_days:.0f} days old")
    if signals.max_feature_psi >= policy.psi_alert:
        reasons.append(f"data drift: max feature PSI {signals.max_feature_psi:.2f}")
    if signals.score_psi >= policy.psi_alert:
        reasons.append(f"prediction drift: score PSI {signals.score_psi:.2f}")
    if (
        signals.recent_auc is not None
        and signals.training_auc - signals.recent_auc >= policy.auc_drop
    ):
        reasons.append(f"performance: AUC fell {signals.training_auc - signals.recent_auc:.3f}")

    blocked = []
    if reasons and signals.labelled_rows_since_training < policy.min_labelled_rows:
        blocked.append(
            f"only {signals.labelled_rows_since_training} labelled rows (need {policy.min_labelled_rows})"
        )
    if reasons and signals.days_since_last_retrain < policy.cooldown_days:
        blocked.append(f"cooldown: retrained {signals.days_since_last_retrain:.1f} days ago")
    return Decision(retrain=bool(reasons) and not blocked, reasons=reasons, blocked_by=blocked)


# --------------------------------------------------------------------------- promotion gate
def _neg_brier(y: np.ndarray, p: np.ndarray) -> float:
    return -float(brier_score_loss(y, p))


@dataclass
class GateDecision:
    promote: bool
    reasons: list[str]
    auc_delta: object
    brier_improvement: object
    slice_failures: list[str]


def evaluate_gate(
    y: np.ndarray,
    p_champion: np.ndarray,
    p_challenger: np.ndarray,
    slices: pd.DataFrame | None = None,
    slice_columns: tuple[str, ...] = ("runner_os", "language"),
    auc_tolerance: float = 0.005,
    slice_tolerance: float = 0.03,
    min_slice_n: int = 200,
    n_boot: int = 500,
) -> GateDecision:
    """Promote only if the challenger is (1) not meaningfully worse on AUC, (2) *significantly*
    better on AUC or Brier score, and (3) not much worse on any slice big enough to measure.

    Brier score is the mean squared error of the probabilities, so it rewards calibration as well as
    ranking. A retrain on fresh data often fixes calibration while ranking stays flat.
    """
    auc_delta = paired_bootstrap(y, p_champion, p_challenger, auc, n_boot=n_boot)
    brier = paired_bootstrap(y, p_champion, p_challenger, _neg_brier, n_boot=n_boot)
    reasons = []
    non_inferior = auc_delta.ci_low > -auc_tolerance
    if not non_inferior:
        reasons.append(
            f"AUC may be worse: delta CI low {auc_delta.ci_low:+.4f} <= -{auc_tolerance}"
        )
    improved = auc_delta.ci_low > 0 or brier.ci_low > 0
    if not improved:
        reasons.append("no significant improvement on AUC or Brier score")

    slice_failures = []
    if slices is not None:
        for col in slice_columns:
            champ = slice_report(slices, y, p_champion, col, min_n=min_slice_n, n_boot=50)
            chall = slice_report(slices, y, p_challenger, col, min_n=min_slice_n, n_boot=50)
            merged = champ.merge(chall, on=col, suffixes=("_champion", "_challenger")).dropna(
                subset=["metric_champion", "metric_challenger"]
            )
            for _, row in merged.iterrows():
                drop = row["metric_champion"] - row["metric_challenger"]
                if drop > slice_tolerance:
                    slice_failures.append(f"{col}={row[col]}: AUC down {drop:.3f}")
    if slice_failures:
        reasons.append("slice regressions: " + "; ".join(slice_failures))
    ok = non_inferior and improved and not slice_failures
    if ok:
        reasons.append("non-inferior on AUC, significantly better, no slice regression")
    return GateDecision(ok, reasons, auc_delta, brier, slice_failures)


# --------------------------------------------------------------------------- registry
def register(
    name: str,
    pipeline,
    family: str,
    X_example: pd.DataFrame,
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
) -> str:
    """Log a fitted pipeline in a run and register it as a new version. Returns the version."""
    with mlflow.start_run(run_name=f"train-{family}") as run:
        mlflow.log_metrics(metrics)
        info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=infer_signature(X_example, pipeline.predict_proba(X_example)),
            pyfunc_predict_fn="predict_proba",
            skops_trusted_types=SKOPS_TRUSTED[family],
        )
    version = mlflow.register_model(
        info.model_uri, name, tags={"run_id": run.info.run_id, **(tags or {})}
    )
    return str(version.version)


def alias_version(client: MlflowClient, name: str, alias: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def promote(client: MlflowClient, name: str, version: str) -> None:
    """Point ``champion`` at ``version``; remember the old champion so rollback is one call."""
    old = alias_version(client, name, CHAMPION)
    if old is not None and old != version:
        client.set_registered_model_alias(name, PREVIOUS, old)
    client.set_registered_model_alias(name, CHAMPION, version)
    if alias_version(client, name, CHALLENGER) == version:
        client.delete_registered_model_alias(name, CHALLENGER)


def rollback(client: MlflowClient, name: str) -> str:
    previous = alias_version(client, name, PREVIOUS)
    if previous is None:
        raise RuntimeError(f"{name} has no {PREVIOUS!r} alias to roll back to")
    current = alias_version(client, name, CHAMPION)
    client.set_registered_model_alias(name, CHAMPION, previous)
    if current is not None:
        client.set_registered_model_alias(name, PREVIOUS, current)  # rolling back twice undoes it
    return previous


# --------------------------------------------------------------------------- A/B testing
def bucket(unit_id: str | int, salt: str, buckets: int = 10_000) -> int:
    """Stable bucket in [0, buckets): the same unit and experiment always land in the same bucket.

    The salt (experiment name) decorrelates experiments, so being in B of one test says nothing
    about being in B of another.
    """
    digest = hashlib.sha256(f"{salt}:{unit_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % buckets


def assign_arm(unit_id: str | int, salt: str, treatment_share: float = 0.5) -> str:
    return "B" if bucket(unit_id, salt) < treatment_share * 10_000 else "A"


def srm_check(counts: dict[str, int], expected_share: dict[str, float], alpha: float = 0.001):
    """Sample-ratio-mismatch test: did arms get the traffic split we configured?

    A tiny p-value means assignment or logging is broken (bots, redirects, a crashing arm), and
    every downstream metric is suspect. The conventional alpha is deliberately strict (0.001).
    """
    arms = sorted(counts)
    observed = np.array([counts[a] for a in arms], dtype=float)
    expected = np.array([expected_share[a] for a in arms]) * observed.sum()
    result = stats.chisquare(observed, expected)
    return {"p_value": float(result.pvalue), "mismatch": bool(result.pvalue < alpha)}


def two_proportion_ztest(
    successes_a: int, n_a: int, successes_b: int, n_b: int
) -> dict[str, float]:
    p_a, p_b = successes_a / n_a, successes_b / n_b
    pooled = (successes_a + successes_b) / (n_a + n_b)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (p_b - p_a) / se
    return {"rate_a": p_a, "rate_b": p_b, "diff": p_b - p_a, "z": float(z),
            "p_value": float(2 * stats.norm.sf(abs(z)))}  # fmt: skip


# --------------------------------------------------------------------------- shadow mode
@dataclass
class ShadowRecord:
    champion: np.ndarray
    challenger: np.ndarray | None
    challenger_error: str | None
    challenger_ms: float | None


class ShadowRunner:
    """Return the champion's answer; score the challenger on the same input and log both.

    The challenger must never affect the response: its failures are caught and recorded.
    In a real service the shadow call runs off the request path (a background task or a
    mirrored request); here it is sequential for clarity.
    """

    def __init__(self, champion: Callable[[pd.DataFrame], np.ndarray], challenger):
        self.champion, self.challenger = champion, challenger
        self.log: list[ShadowRecord] = []

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        answer = np.asarray(self.champion(frame))
        start = time.perf_counter()
        try:
            shadow = np.asarray(self.challenger(frame))
            self.log.append(
                ShadowRecord(answer, shadow, None, (time.perf_counter() - start) * 1000)
            )
        except Exception as exc:  # noqa: BLE001 - the shadow path must never break serving
            self.log.append(ShadowRecord(answer, None, repr(exc), None))
        return answer

    def agreement(self, threshold: float) -> dict[str, float]:
        """Offline summary of the shadow log: how often would the challenger have decided differently?"""
        pairs = [(r.champion, r.challenger) for r in self.log if r.challenger is not None]
        champ = np.concatenate([a for a, _ in pairs])
        chall = np.concatenate([b for _, b in pairs])
        return {
            "n_scored": len(champ),
            "n_challenger_errors": sum(r.challenger is None for r in self.log),
            "decision_agreement": float(np.mean((champ >= threshold) == (chall >= threshold))),
            "spearman": float(stats.spearmanr(champ, chall).statistic),
            "mean_abs_diff": float(np.mean(np.abs(champ - chall))),
        }
