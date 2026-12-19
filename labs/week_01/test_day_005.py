import pytest

from labs.common.data import load_ci_runs
from labs.week_01.day_005_week_review import (
    TEMPLATE,
    bundle_markdown,
    eda_facts,
    render_eda_report,
    section_headings,
)


def test_bundle_markdown_keeps_order_and_marks_sources(tmp_path):
    (tmp_path / "day-001.md").write_text("# Day 1\n\nalpha\n")
    (tmp_path / "day-002.md").write_text("# Day 2\n\nbeta\n")
    bundle = bundle_markdown(sorted(tmp_path.glob("*.md")), "Week 1", root=tmp_path)
    assert bundle.startswith("# Week 1\n")
    assert bundle.index("<!-- Source: day-001.md -->") < bundle.index("<!-- Source: day-002.md -->")
    assert "alpha" in bundle and "beta" in bundle


def test_section_headings_ignores_code_blocks():
    md = "## A\n```text\n## not a heading\n```\n## B\n### C\n"
    assert section_headings(md) == ["A", "B"]


def test_reference_report_follows_template_and_flags_the_leak():
    facts = eda_facts(load_ci_runs())
    assert facts["failure_rate"] == pytest.approx(0.22, abs=0.01)
    assert facts["duration_accuracy"] > 0.9 > facts["best_honest_accuracy"]
    report = render_eda_report(facts)
    assert section_headings(report) == section_headings(TEMPLATE.read_text())
    assert "only known after the run finishes" in report
