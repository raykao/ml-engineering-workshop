"""The capstone's backbone: the spec, the pipeline and the gate, on one shared candidate."""

import shutil

import numpy as np
import pytest
from pydantic import ValidationError

from labs.week_12.candidates import build_candidate
from labs.week_12.eval_gate import evaluate_candidate
from labs.week_12.pipeline import data_fingerprint, train_and_package
from labs.week_12.spec import DEFAULT_SPEC, EvalSpec, load_spec


@pytest.fixture(scope="module")
def spec():
    return load_spec()


@pytest.fixture(scope="module")
def candidate(tmp_path_factory):
    return train_and_package(tmp_path_factory.mktemp("capstone"))


def reference(c):
    return c.pipeline.predict_proba(c.splits.X_test)[:, 1]


def test_spec_loads_and_rejects_unknown_keys(spec, tmp_path):
    assert spec.threshold == 0.2
    bad = tmp_path / "evals.yaml"
    bad.write_text(DEFAULT_SPEC.read_text() + "\nsurprise: 1\n")
    with pytest.raises(ValidationError):
        load_spec(bad)
    assert EvalSpec.model_fields["quality"].is_required()


def test_pipeline_writes_a_complete_bundle(candidate):
    names = {p.name for p in candidate.bundle.iterdir()}
    assert names == {"model.onnx", "manifest.json", "MODEL_CARD.md", "SHA256SUMS"}
    assert candidate.run_id
    assert 0.70 < candidate.metrics["roc_auc"] < 0.73


def test_pipeline_is_reproducible(candidate, tmp_path):
    again = train_and_package(tmp_path)
    assert again.metrics == candidate.metrics
    assert np.allclose(reference(again), reference(candidate))


def test_gate_passes_the_reference_model(candidate, spec):
    report = evaluate_candidate(
        candidate.bundle, spec, splits=candidate.splits, reference_scores=reference(candidate)
    )
    assert report.passed, report.to_markdown()
    assert {c.name for c in report.checks} >= {"integrity", "AUC", "parity vs training pipeline"}


def test_gate_stops_a_model_that_learned_nothing(tmp_path, candidate, spec):
    bundle, ref = build_candidate("shuffled", tmp_path / "b", candidate.splits, spec)
    report = evaluate_candidate(bundle, spec, splits=candidate.splits, reference_scores=ref)
    failed = {c.name for c in report.failures()}
    assert not report.passed
    assert {"AUC", "beats heuristic baseline"} <= failed


def test_gate_stops_a_tampered_bundle(tmp_path, candidate, spec):
    copy = tmp_path / "bundle"
    shutil.copytree(candidate.bundle, copy)
    with open(copy / "model.onnx", "ab") as fh:
        fh.write(b"\x00")
    report = evaluate_candidate(copy, spec, splits=candidate.splits)
    assert [c.name for c in report.checks] == ["integrity"]
    assert not report.passed


def test_gate_requires_parity_evidence(candidate, spec):
    report = evaluate_candidate(candidate.bundle, spec, splits=candidate.splits)
    assert "parity vs training pipeline" in {c.name for c in report.failures()}


def test_gate_enforces_budgets_from_the_spec(candidate, spec):
    tight = spec.model_copy(deep=True)
    tight.latency.single_row_p95_ms_max = 0.0001
    tight.artifact.max_size_mb = 0.0001
    report = evaluate_candidate(
        candidate.bundle, tight, splits=candidate.splits, reference_scores=reference(candidate)
    )
    assert {"single-row p95 latency", "artifact size"} <= {c.name for c in report.failures()}


def test_data_fingerprint_changes_with_data(candidate):
    a = candidate.splits.train_raw
    assert data_fingerprint(a) == data_fingerprint(a.copy())
    changed = a.copy()
    changed.iloc[0, changed.columns.get_loc("files_changed")] += 1
    assert data_fingerprint(a) != data_fingerprint(changed)
