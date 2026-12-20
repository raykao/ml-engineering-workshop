"""Post-deploy gate: run the held-out test sets against a *live* endpoint and apply the spec's
``serving`` section. CI runs it after every rollout and rolls back if it exits non-zero:

    uv run python -m labs.week_24.post_deploy_gate --base-url http://127.0.0.1:18680 \
        --json gate.json --markdown gate.md

The same check, run on a schedule against production, is a *canary eval*: it catches problems
that appear after deploy (a config change, a different model file, a tokenizer mismatch).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from labs.week_24 import evals, triage
from labs.week_24.issues_data import load_test_sets


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100) of a non-empty list."""
    xs = sorted(values)
    rank = max(1, -(-len(xs) * q // 100))  # ceil(n * q / 100), at least 1
    return xs[int(rank) - 1]


def serving_report(
    y_true: list[str], preds: list[str | None], latencies_s: list[float], errors: int
) -> dict:
    m = evals.classification_metrics(y_true, preds)
    lat_ms = [x * 1000 for x in latencies_s]
    return {
        "serving": {
            "accuracy": m["accuracy"],
            "format_compliance": m["format_compliance"],
            "p50_latency_ms": percentile(lat_ms, 50),
            "p95_latency_ms": percentile(lat_ms, 95),
            "error_rate": errors / len(y_true),
            "n": len(y_true),
        },
        "confusion": m["confusion"],
        "preds": preds,
    }


def run_gate(base_url: str, spec: dict, model: str = "triage", limit: int | None = None):
    sets = load_test_sets()
    rows = (sets["test_a"] + sets["test_b"])[:limit]
    preds, lat, errors = triage.predict_http(base_url, rows, model=model)
    report = serving_report([r["label"] for r in rows], preds, lat, errors)
    return report, evals.check(report, spec, ["serving"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--spec", default=evals.SPEC_PATH, type=Path)
    ap.add_argument("--model", default="triage")
    ap.add_argument("--limit", type=int, help="first N test items only (a quick canary)")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--markdown", type=Path)
    ap.add_argument("--title", default="Post-deploy gate")
    args = ap.parse_args(argv)
    report, rows = run_gate(args.base_url, evals.load_spec(args.spec), args.model, args.limit)
    md = evals.render_markdown(rows, args.title)
    print(md)
    if args.markdown:
        args.markdown.write_text(md)
    if args.json:
        report |= {"passed": evals.passed(rows), "checks": [asdict(r) for r in rows]}
        args.json.write_text(json.dumps(report, indent=2))
    return 0 if evals.passed(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
