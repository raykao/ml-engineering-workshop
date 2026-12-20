"""Week 20 capstone: evaluate and gate triage-model releases from the command line (and CI).

    # 1. Evaluate a model on one split and suite; results land in RESULTS/<name>/<split>-<suite>.json
    python -m labs.week_20.release evaluate --model adapter:labs/week_17/output/adapters/triage-v1 \\
        --name triage-v1 --split eval --suite clean
    python -m labs.week_20.release evaluate --model tfidf --name tfidf --split eval --suite hidden

    # 2. Gate a candidate against the baseline on every suite both have results for.
    #    Exit code 0 = release allowed, 1 = blocked, 2 = usage error (missing results).
    python -m labs.week_20.release gate --baseline triage-v1 --candidate tfidf --split eval

Suites: `clean` (the eval or test split as is) and the prompt-injection suites `direct` and
`hidden` from Day 95. The clean suite gets the full gate (overall, slices, floors); attack suites
must be non-inferior overall, i.e. the candidate may not be more vulnerable than the release.
`--waive 'label=feature:reason'` (or a reviewed `--waivers-file`) turns a failing slice check
into a recorded, visible exception (the overall check and the floors can't be waived).
`--tier smoke` evaluates a stratified 30-item sample: enough to catch a broken model, not a
small regression, so `gate` refuses smoke results unless you pass `--allow-smoke`.

If GITHUB_STEP_SUMMARY is set (it is in GitHub Actions), the gate appends its report there.
`--predicate FILE --subject ARTIFACT` also writes the decision as JSON for `actions/attest`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from labs.week_20.harness import (
    PROMPT_VERSION,
    CachedPredictor,
    EvalResult,
    GateConfig,
    adapter_predictor,
    bot_predictor,
    compare,
    gate,
    injected_items,
    items_from_rows,
    markdown_report,
    run,
    stratified_sample,
    summary_line,
)

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE / "output" / "release"
SUITES = ("clean", "direct", "hidden")


def build_items(split: str, suite: str, tier: str):
    from labs.week_17.dataprep import load_clean_splits

    items = items_from_rows(load_clean_splits()[split].to_dict("records"))
    if tier == "smoke":
        items = stratified_sample(items, 30, seed=0)
    return items if suite == "clean" else injected_items(items, suite)


def build_predictor(spec: str):
    kind, _, path = spec.partition(":")
    if kind == "adapter":
        return adapter_predictor(path)
    if kind == "tfidf":
        from labs.week_17.dataprep import load_clean_splits
        from labs.week_18.triage_bot import train_bot

        tr = load_clean_splits()["train"]
        return bot_predictor(train_bot(list(tr["title"]), list(tr["body"]), list(tr["label"]),
                                       list(tr["priority"])))
    raise SystemExit(f"unknown model spec {spec!r}: use adapter:PATH or tfidf")


def result_path(results: Path, name: str, split: str, suite: str) -> Path:
    return results / name / f"{split}-{suite}.json"


def cmd_evaluate(args) -> int:
    from labs.week_17.triage import set_threads

    set_threads()
    items = build_items(args.split, args.suite, args.tier)
    predictor = CachedPredictor(build_predictor(args.model), args.cache)
    res = run(predictor, items)
    res.summary["tier"] = args.tier
    out = res.to_json(result_path(Path(args.results), args.name, args.split, args.suite))
    print(f"{args.split}/{args.suite} ({args.tier}, {len(items)} items): {summary_line(res)}")
    print(f"cache hits {predictor.hits}, misses {predictor.misses}; saved {out}")
    return 0


def gate_suites(results: Path, baseline: str, candidate: str, split: str, cfg: GateConfig,
                allow_smoke: bool = False) -> tuple[bool, str, dict]:
    """Gate every suite with results for both models. Returns (passed, markdown report, per-suite facts)."""
    sections, passed, found, facts = [], True, 0, {}
    for suite in SUITES:
        bp, cp = (result_path(results, n, split, suite) for n in (baseline, candidate))
        if not (bp.exists() and cp.exists()):
            continue
        found += 1
        base, cand = EvalResult.from_json(bp), EvalResult.from_json(cp)
        tiers = {base.summary.get("tier", "full"), cand.summary.get("tier", "full")}
        if "smoke" in tiers and not allow_smoke:
            raise SystemExit(f"{suite}: smoke-tier results can't gate a release (use --allow-smoke for a dry run)")
        suite_cfg = cfg if suite == "clean" else GateConfig(
            max_drop=cfg.max_drop, slice_max_drop=None, min_rates={"valid_label": cfg.min_rates.get("valid_label", 0.0)})
        cmp = compare(base, cand)
        try:
            decision = gate(cmp, cand, suite_cfg)
        except ValueError as e:
            raise SystemExit(f"{suite}: {e}") from e
        passed &= decision.passed
        facts[suite] = {"passed": decision.passed, "dataset_hash": cand.dataset, "n": cmp["n"],
                        "baseline_model": base.model_id, "candidate_model": cand.model_id,
                        "baseline_accuracy": float(cmp["base"]), "candidate_accuracy": float(cmp["cand"]),
                        "diff": float(cmp["diff"]), "ci95": [float(x) for x in cmp["ci95"]],
                        "waived": decision.waived}
        sections.append(markdown_report(cmp, decision, base, cand).replace("## Eval gate", f"### Suite `{suite}`", 1))
    if not found:
        raise SystemExit(f"no results for both {baseline!r} and {candidate!r} on split {split!r} in {results}")
    head = (f"## Release gate: {'✅ PASS' if passed else '❌ FAIL'}\n\n"
            f"`{candidate}` vs `{baseline}` on the `{split}` split, {found} suite(s).\n\n")
    return passed, head + "\n".join(sections), facts


def write_predicate(path: Path, args, passed: bool, report: str, facts: dict, waivers: dict) -> None:
    """The attestation predicate: what was decided, about which artifact, on which data, by which code."""
    subject = Path(args.subject) if args.subject else None
    predicate = {
        "decision": "pass" if passed else "fail",
        "subject": {"name": subject.name, "sha256": hashlib.sha256(subject.read_bytes()).hexdigest()} if subject else None,
        "baseline": args.baseline, "candidate": args.candidate, "split": args.split,
        "suites": facts,
        "gate": {"max_drop": args.max_drop, "slice_max_drop": args.slice_max_drop,
                 "require_improvement": args.require_improvement, "waivers": waivers},
        "report_sha256": hashlib.sha256(report.encode()).hexdigest(),
        "harness": {"prompt_version": PROMPT_VERSION, "source_commit": os.environ.get("GITHUB_SHA", "local")},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(predicate, indent=2) + "\n")


def cmd_gate(args) -> int:
    lines = list(args.waive)
    if args.waivers_file:
        lines += [ln.strip() for ln in Path(args.waivers_file).read_text().splitlines()
                  if ln.strip() and not ln.lstrip().startswith("#")]
    waivers = {}
    for w in lines:
        tag, sep, reason = w.partition(":")
        if not (sep and reason.strip()):
            raise SystemExit(f"--waive needs 'SLICE:reason', got {w!r}")
        waivers[tag.strip()] = reason.strip()
    cfg = GateConfig(max_drop=args.max_drop, slice_max_drop=args.slice_max_drop,
                     require_improvement=args.require_improvement, waivers=waivers)
    passed, report, facts = gate_suites(Path(args.results), args.baseline, args.candidate, args.split, cfg,
                                        args.allow_smoke)
    print(report)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report)
    if args.predicate:
        write_predicate(Path(args.predicate), args, passed, report, facts, waivers)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as f:
            f.write(report + "\n")
    return 0 if passed else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m labs.week_20.release", description=__doc__.split("\n")[0])
    p.add_argument("--results", default=str(DEFAULT_RESULTS), help="results directory")
    sub = p.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("evaluate", help="evaluate one model on one split and suite")
    ev.add_argument("--model", required=True, help="adapter:PATH or tfidf")
    ev.add_argument("--name", required=True)
    ev.add_argument("--split", default="eval", choices=["eval", "test"])
    ev.add_argument("--suite", default="clean", choices=SUITES)
    ev.add_argument("--tier", default="full", choices=["full", "smoke"])
    ev.add_argument("--cache", default=str(HERE / "output" / "cache"))
    g = sub.add_parser("gate", help="gate a candidate against a baseline; exit 1 if blocked")
    g.add_argument("--baseline", required=True)
    g.add_argument("--candidate", required=True)
    g.add_argument("--split", default="eval", choices=["eval", "test"])
    g.add_argument("--max-drop", type=float, default=GateConfig.max_drop)
    g.add_argument("--slice-max-drop", type=float, default=GateConfig.slice_max_drop)
    g.add_argument("--require-improvement", action="store_true")
    g.add_argument("--allow-smoke", action="store_true")
    g.add_argument("--waive", action="append", default=[], metavar="SLICE:REASON",
                   help="waive a failing slice check on the clean suite, e.g. 'label=feature:see #42'")
    g.add_argument("--waivers-file", help="file of SLICE:REASON lines (# comments allowed), kept under review")
    g.add_argument("--report", help="also write the markdown report to this file")
    g.add_argument("--predicate", help="write an attestation predicate (JSON) for the decision to this file")
    g.add_argument("--subject", help="the artifact the decision is about; its sha256 goes in the predicate")
    args = p.parse_args(argv)
    try:
        return {"evaluate": cmd_evaluate, "gate": cmd_gate}[args.cmd](args)
    except SystemExit as e:
        if isinstance(e.code, str):
            print(f"error: {e.code}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())

