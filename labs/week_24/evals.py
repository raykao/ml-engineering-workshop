"""Capstone evals: classification metrics, bootstrap intervals and the spec-driven gate.

A *report* is a JSON dict with one sub-dict per spec section, e.g.
``{"quality": {"accuracy": 0.9, ...}, "regression": {...}, "packaging": {...}}``.
The *spec* (spec/eval_spec.yaml) says, per section, which metrics must clear which bound.
``check`` turns the pair into rows of pass/fail; ``main`` is the CLI that CI runs:

    uv run python -m labs.week_24.evals --report r.json --spec labs/week_24/spec/eval_spec.yaml \
        --sections quality regression --production prod.json --markdown gate.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

from labs.week_04 import gate as m1_gate
from labs.week_21.llm_evals import LABELS

SPEC_PATH = Path(__file__).resolve().parent / "spec" / "eval_spec.yaml"


def classification_metrics(
    y_true: list[str], y_pred: list[str | None], labels: list[str] = LABELS
) -> dict:
    """Accuracy, macro-F1, per-class precision/recall/F1 and the confusion matrix.

    ``None`` predictions (unparseable output) count as wrong for every class and lower
    ``format_compliance``.
    """
    n = len(y_true)
    per_class = {}
    for c in labels:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[c] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    confusion = {t: {p: 0 for p in [*labels, "invalid"]} for t in labels}
    for t, p in zip(y_true, y_pred):
        confusion[t][p if p in labels else "invalid"] += 1
    return {
        "n": n,
        "accuracy": sum(t == p for t, p in zip(y_true, y_pred)) / n,
        "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
        "min_class_recall": min(v["recall"] for v in per_class.values()),
        "format_compliance": sum(p in labels for p in y_pred) / n,
        "per_class": per_class,
        "confusion": confusion,
    }


def bootstrap_ci(correct: list[bool], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval for accuracy (mean of 0/1 outcomes)."""
    x = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap_delta(
    correct_a: list[bool], correct_b: list[bool], n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Accuracy(b) - accuracy(a) on the same items, with a 95% paired bootstrap interval."""
    a, b = np.asarray(correct_a, float), np.asarray(correct_b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n_boot, len(a)))
    deltas = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(b.mean() - a.mean()), float(lo), float(hi)


def load_spec(path: str | Path = SPEC_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


@dataclass
class Check:
    section: str
    metric: str
    value: float
    bound: str  # e.g. ">= 0.85"
    passed: bool


def _bounds(section_spec: dict):
    """Yield (metric, op, threshold). ``{metric: {min|max: x}}`` or ``max_<metric>: x``."""
    for key, rule in section_spec.items():
        if isinstance(rule, dict):
            for op in ("min", "max"):
                if op in rule:
                    yield key, op, float(rule[op])
        elif key.startswith(("min_", "max_")):
            yield key[4:], key[:3], float(rule)


def check(
    report: dict,
    spec: dict,
    sections: list[str],
    production: dict | None = None,
) -> list[Check]:
    """Absolute bounds for each requested section; non-inferiority if a production report is
    given. A metric missing from the report fails (NaN compares False)."""
    rows: list[Check] = []
    for section in sections:
        if section == "non_inferiority":
            continue
        values = report.get(section, {})
        for metric, op, thr in _bounds(spec[section]):
            v = float(values.get(metric, math.nan))
            ok = v >= thr if op == "min" else v <= thr
            rows.append(Check(section, metric, v, f"{'>=' if op == 'min' else '<='} {thr:g}", ok))
    if production is not None and "non_inferiority" in sections:
        gate_rows = m1_gate.compare(
            report.get("quality", {}), production["quality"], spec["non_inferiority"]
        )
        for g in gate_rows:
            sign = "-" if g.direction == "higher" else "+"
            rows.append(
                Check(
                    "non_inferiority",
                    g.metric,
                    g.candidate,
                    f"vs prod {g.reference:.3f} {sign}{g.tolerance:g}",
                    g.passed,
                )
            )
    return rows


def passed(rows: list[Check]) -> bool:
    return bool(rows) and all(r.passed for r in rows)


def render_markdown(rows: list[Check], title: str = "Capstone eval gate") -> str:
    lines = [
        f"### {title}: {'PASS' if passed(rows) else 'FAIL'}",
        "",
        "| section | metric | value | bound | result |",
        "| --- | --- | ---: | --- | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r.section} | {r.metric} | {r.value:.4g} | {r.bound} | "
            f"{'pass' if r.passed else '**FAIL**'} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", required=True, type=Path)
    ap.add_argument("--spec", default=SPEC_PATH, type=Path)
    ap.add_argument("--sections", nargs="+", default=["quality", "regression"])
    ap.add_argument("--production", type=Path, help="report of the model in production")
    ap.add_argument("--markdown", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--title", default="Capstone eval gate")
    args = ap.parse_args(argv)
    report = json.loads(args.report.read_text())
    production = json.loads(args.production.read_text()) if args.production else None
    sections = args.sections + (["non_inferiority"] if production else [])
    rows = check(report, load_spec(args.spec), sections, production)
    md = render_markdown(rows, args.title)
    print(md)
    if args.markdown:
        args.markdown.write_text(md)
    if args.json:
        args.json.write_text(
            json.dumps({"passed": passed(rows), "checks": [asdict(r) for r in rows]}, indent=2)
        )
    return 0 if passed(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
