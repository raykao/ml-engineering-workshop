"""Monitoring for the capstone: read the service's prediction log, compare it with a reference window.

    python -m labs.week_12.monitor --log predictions.jsonl --bundle labs/week_12/output/run/bundle

Labels for CI runs arrive hours later (or never, for cancelled runs), so the first line of defence is
*label-free*: the score distribution and the flag rate. Thresholds come from ``evals.yaml``.
Feature-level drift is available too when the log carries features (``log_inputs=True``).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from labs.common.make_ci_dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from labs.week_11.drift import drift_table, ks, psi
from labs.week_12.spec import EvalSpec, load_spec


@dataclass
class Alert:
    severity: str  # "watch" or "alert"
    signal: str
    message: str


@dataclass
class MonitorReport:
    n_rows: int
    score_psi: float | None = None
    score_ks_p: float | None = None
    flag_rate_ref: float | None = None
    flag_rate_cur: float | None = None
    alerts: list[Alert] = field(default_factory=list)
    features: pd.DataFrame | None = None

    @property
    def status(self) -> str:
        if any(a.severity == "alert" for a in self.alerts):
            return "ALERT"
        return "watch" if self.alerts else "ok"


def read_prediction_log(path: Path | str) -> pd.DataFrame:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows)


def check_window(
    reference_scores: np.ndarray,
    log: pd.DataFrame,
    spec: EvalSpec | None = None,
    *,
    reference_features: pd.DataFrame | None = None,
) -> MonitorReport:
    spec = spec or load_spec()
    d = spec.drift
    report = MonitorReport(n_rows=len(log))
    if len(log) < d.min_window_rows:
        # A PSI on a few dozen rows is mostly noise; say so instead of paging someone.
        report.alerts.append(
            Alert("watch", "window", f"only {len(log)} rows (< {d.min_window_rows}); not judged")
        )
        return report

    current = log["probability"].to_numpy(dtype=float)
    report.score_psi = psi(reference_scores, current)
    report.score_ks_p = ks(reference_scores, current)[1]
    report.flag_rate_ref = float((reference_scores >= spec.threshold).mean())
    report.flag_rate_cur = float((current >= spec.threshold).mean())

    if report.score_psi >= d.psi_alert:
        report.alerts.append(
            Alert("alert", "score PSI", f"{report.score_psi:.3f} >= {d.psi_alert}")
        )
    elif report.score_psi >= d.psi_watch:
        report.alerts.append(
            Alert("watch", "score PSI", f"{report.score_psi:.3f} >= {d.psi_watch}")
        )

    change = abs(report.flag_rate_cur - report.flag_rate_ref)
    if change > d.max_flag_rate_change:
        report.alerts.append(
            Alert(
                "alert",
                "flag rate",
                f"{report.flag_rate_ref:.3f} -> {report.flag_rate_cur:.3f} (|change| > {d.max_flag_rate_change})",
            )
        )

    if reference_features is not None and "features" in log.columns:
        cur = pd.DataFrame(list(log["features"].dropna()))
        if len(cur) >= d.min_window_rows:
            report.features = drift_table(
                reference_features, cur, NUMERIC_FEATURES, CATEGORICAL_FEATURES
            )
            for _, r in report.features.iterrows():
                if r["psi"] >= d.psi_alert:
                    report.alerts.append(
                        Alert("alert", f"feature {r['feature']}", f"PSI {r['psi']:.3f}")
                    )
    return report


def render(report: MonitorReport) -> str:
    lines = [f"monitor status: {report.status}  (rows={report.n_rows})"]
    if report.score_psi is not None:
        lines.append(f"  score PSI {report.score_psi:.3f}, KS p={report.score_ks_p:.2g}")
        lines.append(f"  flag rate {report.flag_rate_ref:.3f} -> {report.flag_rate_cur:.3f}")
    for a in report.alerts:
        lines.append(f"  [{a.severity}] {a.signal}: {a.message}")
    return "\n".join(lines)


def main() -> int:
    from labs.week_09.features import frame_to_onnx_feed
    from labs.week_09.onnx_tools import positive_probability
    from labs.week_09.servable import get_splits
    from labs.week_10.service.runtime import ModelRuntime

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", required=True)
    parser.add_argument("--bundle", required=True)
    args = parser.parse_args()

    rt = ModelRuntime(Path(args.bundle))
    splits = get_splits()
    reference = positive_probability(rt.session.run(None, frame_to_onnx_feed(splits.test_raw)))
    report = check_window(reference, read_prediction_log(args.log))
    print(render(report))
    return 1 if report.status == "ALERT" else 0


if __name__ == "__main__":
    sys.exit(main())
