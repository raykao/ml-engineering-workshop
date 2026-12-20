import json

import pytest

from labs.week_24 import evals

SPEC = {
    "quality": {"accuracy": {"min": 0.8}, "format_compliance": {"min": 0.9}},
    "packaging": {"max_file_mib": 150, "max_accuracy_drop_vs_hf": 0.025},
    "non_inferiority": {"accuracy": {"direction": "higher", "tolerance": 0.02}},
}


def test_classification_metrics_known_answer():
    y = ["bug", "bug", "feature", "docs"]
    p = ["bug", "feature", "feature", None]
    m = evals.classification_metrics(y, p, labels=["bug", "feature", "question", "docs"])
    assert m["accuracy"] == 0.5
    assert m["format_compliance"] == 0.75
    assert m["per_class"]["bug"] == pytest.approx(
        {"precision": 1.0, "recall": 0.5, "f1": 2 / 3, "support": 2}
    )
    assert m["per_class"]["feature"]["precision"] == 0.5
    assert m["confusion"]["docs"]["invalid"] == 1
    assert m["min_class_recall"] == 0.0  # docs recall 0 (question has no support: recall 0)


def test_bootstrap_intervals():
    lo, hi = evals.bootstrap_ci([True] * 70 + [False] * 10)
    assert lo < 70 / 80 < hi and hi - lo < 0.2
    assert evals.bootstrap_ci([True] * 10) == (1.0, 1.0)
    delta, dlo, dhi = evals.paired_bootstrap_delta([False] * 10, [True] * 10)
    assert (delta, dlo, dhi) == (1.0, 1.0, 1.0)


def test_check_bounds_both_spellings_and_missing_metric_fails():
    report = {"quality": {"accuracy": 0.85}, "packaging": {"file_mib": 100.6,
              "accuracy_drop_vs_hf": 0.03}}  # fmt: skip
    rows = {(r.section, r.metric): r for r in evals.check(report, SPEC, ["quality", "packaging"])}
    assert rows[("quality", "accuracy")].passed
    assert not rows[("quality", "format_compliance")].passed  # missing -> NaN -> fail
    assert rows[("packaging", "file_mib")].passed
    assert not rows[("packaging", "accuracy_drop_vs_hf")].passed
    assert not evals.passed(list(rows.values()))
    assert not evals.passed([])  # no checks is not a pass


def test_non_inferiority_against_production():
    prod = {"quality": {"accuracy": 0.90}}
    ok = evals.check({"quality": {"accuracy": 0.885}}, SPEC, ["non_inferiority"], prod)
    bad = evals.check({"quality": {"accuracy": 0.87}}, SPEC, ["non_inferiority"], prod)
    assert evals.passed(ok) and not evals.passed(bad)


def test_cli_exit_code_and_outputs(output_dir):
    spec = output_dir / "spec.yaml"
    spec.write_text(json.dumps(SPEC))  # JSON is valid YAML
    report = output_dir / "r.json"
    report.write_text(json.dumps({"quality": {"accuracy": 0.9, "format_compliance": 1.0}}))
    args = ["--report", str(report), "--spec", str(spec), "--sections", "quality"]
    assert evals.main([*args, "--markdown", str(output_dir / "g.md")]) == 0
    assert "PASS" in (output_dir / "g.md").read_text()
    report.write_text(json.dumps({"quality": {"accuracy": 0.5, "format_compliance": 1.0}}))
    assert evals.main([*args, "--json", str(output_dir / "g.json")]) == 1
    assert json.loads((output_dir / "g.json").read_text())["passed"] is False


def test_real_spec_parses_into_bounds():
    spec = evals.load_spec()
    for section in ("quality", "regression", "packaging", "serving"):
        assert list(evals._bounds(spec[section])), section
