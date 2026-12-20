"""The release gate: judge a candidate bundle against ``evals.yaml``.

    python -m labs.week_12.eval_gate --bundle labs/week_12/output/run/bundle \
        --reference labs/week_12/output/run/parity_reference.npy --report gate.json

The gate evaluates the *artifact that would ship* (the ONNX file, through ONNX Runtime), not the
training-time scikit-learn object, so it also catches export bugs. Every check reports the value, the
requirement and a one-line reason; the exit code is 1 if any check fails, which is what stops a
workflow before the image is built.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from labs.week_09.features import frame_to_onnx_feed
from labs.week_09.onnx_tools import positive_probability
from labs.week_09.parity import compare_probabilities
from labs.week_09.servable import Splits, get_splits
from labs.week_10.payloads import frame_to_payloads
from labs.week_10.service.runtime import BundleError, ModelRuntime
from labs.week_11.behavioral import default_suite
from labs.week_11.evalkit import auc, bootstrap_ci, paired_bootstrap, recall_at, slice_report
from labs.week_12.spec import EvalSpec, load_spec


@dataclass
class CheckResult:
    name: str
    passed: bool
    value: str
    requirement: str
    detail: str = ""


@dataclass
class GateReport:
    passed: bool
    checks: list[CheckResult] = field(default_factory=list)
    bundle: str = ""

    def failures(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def to_markdown(self) -> str:
        lines = [
            f"### Release gate: {'PASS' if self.passed else 'FAIL'}",
            "",
            "| Check | Result | Value | Requirement |",
            "| --- | --- | --- | --- |",
        ]
        for c in self.checks:
            mark = "pass" if c.passed else "**FAIL**"
            lines.append(f"| {c.name} | {mark} | {c.value} | {c.requirement} |")
        for c in self.failures():
            lines += ["", f"- **{c.name}**: {c.detail or c.value}"]
        return "\n".join(lines) + "\n"


def _score(rt: ModelRuntime, frame: pd.DataFrame) -> np.ndarray:
    return positive_probability(rt.session.run(None, frame_to_onnx_feed(frame)))


def _single_row_p95_ms(rt: ModelRuntime, rows: list[dict], n: int = 200) -> float:
    for row in rows[:20]:  # warm-up: first calls pay for lazy initialisation
        rt.predict_proba([row])
    times = []
    for row in rows[:n]:
        start = time.perf_counter()
        rt.predict_proba([row])
        times.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(times, 95))


def evaluate_candidate(
    bundle: Path | str,
    spec: EvalSpec | None = None,
    *,
    splits: Splits | None = None,
    reference_scores: np.ndarray | None = None,
    champion_bundle: Path | str | None = None,
    n_boot: int = 500,
) -> GateReport:
    spec = spec or load_spec()
    bundle = Path(bundle)
    report = GateReport(passed=False, bundle=str(bundle))

    def add(name: str, passed: bool, value: str, requirement: str, detail: str = "") -> None:
        report.checks.append(CheckResult(name, bool(passed), value, requirement, detail))

    try:
        rt = ModelRuntime(bundle)  # verifies SHA256SUMS before loading anything
    except (BundleError, OSError, ValueError, KeyError) as exc:
        add("integrity", False, type(exc).__name__, "bundle verifies and loads", str(exc))
        return report
    add("integrity", True, "checksums verified", "bundle verifies and loads")

    contract_ok = rt.name == spec.name and abs(rt.threshold - spec.threshold) < 1e-9
    add(
        "manifest contract",
        contract_ok,
        f"{rt.name} @ threshold {rt.threshold}",
        f"{spec.name} @ threshold {spec.threshold}",
        "the manifest and evals.yaml disagree about what is being shipped",
    )

    size_mb = (bundle / "model.onnx").stat().st_size / 1e6
    add(
        "artifact size",
        size_mb <= spec.artifact.max_size_mb,
        f"{size_mb:.3f} MB",
        f"<= {spec.artifact.max_size_mb} MB",
    )

    splits = splits or get_splits()
    y, test_raw = splits.y_test, splits.test_raw
    p = _score(rt, test_raw)

    q = spec.quality
    point, lo, hi = bootstrap_ci(y, p, auc, n_boot=n_boot)
    add("AUC", point >= q.roc_auc_min, f"{point:.4f}", f">= {q.roc_auc_min}")
    add(
        "AUC lower bound (95% CI)",
        lo >= q.roc_auc_ci_low_min,
        f"[{lo:.4f}, {hi:.4f}]",
        f"low >= {q.roc_auc_ci_low_min}",
    )
    recall = recall_at(spec.threshold)(y, p)
    add(
        "recall at threshold",
        recall >= q.recall_at_threshold_min,
        f"{recall:.3f}",
        f">= {q.recall_at_threshold_min}",
    )
    heuristic = np.log1p(test_raw["lines_added"] + test_raw["lines_deleted"]).to_numpy()
    baseline_auc = auc(y, heuristic)
    add(
        "beats heuristic baseline",
        point - baseline_auc >= q.baseline_auc_margin,
        f"{point:.4f} vs {baseline_auc:.4f}",
        f"margin >= {q.baseline_auc_margin}",
    )

    for column in spec.slices.columns:
        table = slice_report(test_raw, y, p, column, min_n=spec.slices.min_n, n_boot=50)
        judged = table.dropna(subset=["metric"])
        worst = judged.loc[judged["vs_overall"].idxmin()]
        add(
            f"slice: {column}",
            worst["vs_overall"] >= -spec.slices.max_auc_below_overall,
            f"worst {worst[column]} {worst['metric']:.3f} ({worst['vs_overall']:+.3f}, n={worst['n']})",
            f"no slice more than {spec.slices.max_auc_below_overall} AUC below overall",
        )

    suite = default_suite(
        lambda df: _score(rt, df), test_raw.head(500), float(splits.y_train.mean())
    )
    failed = [r.name for r in suite if not r.passed]
    add(
        "behavioural tests",
        not failed,
        f"{len(suite) - len(failed)}/{len(suite)} pass",
        "all pass",
        "failing: " + "; ".join(failed),
    )

    if reference_scores is None:
        add("parity vs training pipeline", False, "no reference", "reference scores supplied")
    else:
        par = compare_probabilities(
            reference_scores,
            p,
            atol=spec.parity.max_abs_diff,
            min_label_agreement=spec.parity.min_label_agreement,
            threshold=spec.threshold,
        )
        add(
            "parity vs training pipeline",
            par.passed,
            f"max |diff| {par.max_abs:.2e}, agreement {par.label_agreement:.4f}",
            f"<= {spec.parity.max_abs_diff}, agreement >= {spec.parity.min_label_agreement}",
            par.reason,
        )

    p95 = _single_row_p95_ms(rt, frame_to_payloads(test_raw.head(300)))
    add(
        "single-row p95 latency",
        p95 <= spec.latency.single_row_p95_ms_max,
        f"{p95:.2f} ms",
        f"<= {spec.latency.single_row_p95_ms_max} ms",
    )

    if champion_bundle is not None:
        champ = ModelRuntime(Path(champion_bundle))
        delta = paired_bootstrap(y, _score(champ, test_raw), p, auc, n_boot=n_boot)
        add(
            "non-inferior to champion",
            delta.ci_low > -q.champion_noninferiority_margin,
            f"delta {delta.delta:+.4f} [{delta.ci_low:+.4f}, {delta.ci_high:+.4f}]",
            f"CI low > -{q.champion_noninferiority_margin}",
        )

    report.passed = all(c.passed for c in report.checks)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--spec", default=None)
    parser.add_argument("--reference", default=None, help=".npy of the training pipeline's scores")
    parser.add_argument("--champion", default=None, help="bundle of the model currently serving")
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    reference = np.load(args.reference) if args.reference else None
    report = evaluate_candidate(
        args.bundle,
        load_spec(args.spec) if args.spec else None,
        reference_scores=reference,
        champion_bundle=args.champion,
    )
    print(report.to_markdown())
    if args.report:
        Path(args.report).write_text(report.to_json())
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as fh:
            fh.write(report.to_markdown())
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a") as fh:
            fh.write(f"passed={'true' if report.passed else 'false'}\n")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
