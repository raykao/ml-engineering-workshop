"""CI eval gate: compare candidate metrics with the committed baseline; exit 1 on regression.

    uv run python -m labs.week_04.ci.check_gate \
        --candidate labs/week_04/output/ci/metrics.json \
        --baseline labs/week_04/ci/baseline_metrics.json \
        --report labs/week_04/output/ci/gate.md

The Markdown table is also appended to $GITHUB_STEP_SUMMARY when that variable is set.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from labs.week_04.gate import DEFAULT_RULES, all_passed, compare, render_markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail if candidate metrics regress.")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--rules", type=Path, help="JSON {metric: {direction, tolerance}}")
    parser.add_argument("--report", type=Path, help="write the Markdown table here")
    args = parser.parse_args(argv)

    candidate = json.loads(args.candidate.read_text())
    baseline = json.loads(args.baseline.read_text())
    rules = json.loads(args.rules.read_text()) if args.rules else DEFAULT_RULES

    rows = compare(candidate, baseline, rules)
    markdown = render_markdown(rows, title="Eval gate")
    print(markdown)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(markdown)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(markdown + "\n")

    if not all_passed(rows):
        failed = ", ".join(r.metric for r in rows if not r.passed)
        print(f"::error title=Eval gate failed::regression beyond tolerance in: {failed}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
