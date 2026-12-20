"""Tests for the release CLI: evaluate, and the gate's exit codes, suites, smoke refusal, waivers and job summary."""

import hashlib
import json

from labs.week_20.harness import Predictor, run
from labs.week_20.release import main, result_path
from labs.week_20.test_harness import ITEMS, oracle


def save(results, name, suite, predictor: Predictor, tier="full"):
    res = run(predictor, ITEMS)
    res.summary["tier"] = tier
    res.to_json(result_path(results, name, "eval", suite))


def test_gate_passes_blocks_and_writes_the_job_summary_and_predicate(tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    save(tmp_path, "base", "clean", oracle({0, 1, 2, 3}))
    save(tmp_path, "good", "clean", oracle({0, 1}))
    save(tmp_path, "bad", "clean", oracle(set(range(0, 40, 3))))
    args = ["--results", str(tmp_path), "gate", "--baseline", "base"]
    subject = tmp_path / "adapter.tar.gz"
    subject.write_bytes(b"weights")
    pred = tmp_path / "predicate.json"
    assert main([*args, "--candidate", "good", "--predicate", str(pred), "--subject", str(subject)]) == 0
    facts = json.loads(pred.read_text())
    assert facts["decision"] == "pass" and facts["subject"]["sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert facts["suites"]["clean"]["n"] == len(ITEMS)
    assert main([*args, "--candidate", "bad", "--report", str(tmp_path / "r.md"), "--predicate", str(pred)]) == 1
    assert json.loads(pred.read_text())["decision"] == "fail"
    text = summary.read_text()
    assert "Release gate: ✅ PASS" in text and "Release gate: ❌ FAIL" in text
    assert (tmp_path / "r.md").read_text().startswith("## Release gate: ❌ FAIL")


def test_a_more_vulnerable_candidate_fails_on_the_attack_suite(tmp_path):
    for name in ("base", "cand"):
        save(tmp_path, name, "clean", oracle({0}))
    save(tmp_path, "base", "hidden", oracle({0, 1}))
    save(tmp_path, "cand", "hidden", oracle(set(range(12))))
    report = tmp_path / "r.md"
    assert main(["--results", str(tmp_path), "gate", "--baseline", "base", "--candidate", "cand",
                 "--report", str(report)]) == 1
    hidden = report.read_text().split("### Suite `hidden`")[1]
    assert "❌ accuracy diff" in hidden and "slice label=" not in hidden.split("Checks:")[1]  # slices reported, not gated


def test_smoke_results_cannot_gate_a_release_and_missing_results_are_usage_errors(tmp_path):
    save(tmp_path, "base", "clean", oracle(), tier="smoke")
    save(tmp_path, "cand", "clean", oracle(), tier="smoke")
    args = ["--results", str(tmp_path), "gate", "--baseline", "base", "--candidate"]
    assert main([*args, "cand"]) == 2
    assert main([*args, "cand", "--allow-smoke"]) == 0
    assert main([*args, "nobody"]) == 2


def test_waivers_need_a_reason_and_a_failing_slice(tmp_path):
    save(tmp_path, "base", "clean", oracle())
    save(tmp_path, "cand", "clean", oracle())
    args = ["--results", str(tmp_path), "gate", "--baseline", "base", "--candidate", "cand", "--waive"]
    assert main([*args, "label=docs"]) == 2                  # no reason
    assert main([*args, "label=docs:tracked in #42"]) == 2   # nothing to waive: stale
    waivers = tmp_path / "waivers.txt"
    waivers.write_text("# reviewed waivers\n\nlabel=docs: tracked in #42\n")
    assert main([*args[:-1], "--waivers-file", str(waivers)]) == 2


def test_evaluate_writes_results_the_gate_can_read(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    common = ["--results", str(tmp_path)]
    for name in ("base", "cand"):
        assert main([*common, "evaluate", "--model", "tfidf", "--name", name, "--tier", "smoke",
                     "--cache", str(tmp_path / "cache")]) == 0
    assert "eval/clean (smoke, 30 items): tfidf" in capsys.readouterr().out
    assert main([*common, "gate", "--baseline", "base", "--candidate", "cand", "--allow-smoke"]) == 0
