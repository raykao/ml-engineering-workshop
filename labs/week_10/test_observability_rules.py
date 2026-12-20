"""The alert rules must only reference metrics the service exports, with thresholds from slo.py."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from prometheus_client.parser import text_string_to_metric_families

from labs.week_10.service.observability import Observability
from labs.week_10.slo import SRE_WORKBOOK_POLICY, error_budget_fraction

RULES = Path(__file__).parent / "k8s" / "prometheusrule.yaml"
SLO = 0.999


@pytest.fixture(scope="module")
def doc():
    return yaml.safe_load(RULES.read_text())


def _rules(doc):
    return [r for g in doc["spec"]["groups"] for r in g["rules"]]


def _exported_names() -> set[str]:
    obs = Observability(model_name="m", model_version="1", model_sha256="0" * 64)
    obs.record_predictions(request_id="r", threshold=0.5, records=[{"a": 1}], probabilities=[0.7])
    obs.http_requests.labels("/v1/predict", "POST", "2xx").inc()
    obs.http_duration.labels("/v1/predict", "POST").observe(0.01)
    text = obs.metrics_payload().decode()
    return {s.name for fam in text_string_to_metric_families(text) for s in fam.samples}


def test_rules_use_only_exported_or_recorded_metrics(doc):
    exported = _exported_names()
    recorded = {r["record"] for r in _rules(doc) if "record" in r}
    for rule in _rules(doc):
        expr = re.sub(r"\{[^}]*\}", "", rule["expr"])  # drop label matchers
        names = set(re.findall(r"[a-zA-Z_:][a-zA-Z0-9_:]*", expr))
        used = {n for n in names if "_" in n and n not in {"abs"}}
        used -= {"offset"}
        unknown = {n for n in used if n not in exported and n not in recorded}
        assert not unknown, f"{rule.get('alert') or rule['record']} uses unknown metrics {unknown}"


def test_burn_rate_thresholds_match_the_policy_table(doc):
    budget = error_budget_fraction(SLO)
    alerts = {r["alert"]: r["expr"] for r in _rules(doc) if "alert" in r}
    policy = {(long, short): burn for long, short, burn, _ in SRE_WORKBOOK_POLICY}
    for alert, long, short in (
        ("FailurePredictorErrorBudgetFastBurn", "1h", "5m"),
        ("FailurePredictorErrorBudgetSlowBurn", "6h", "30m"),
    ):
        burn = policy[(long, short)]
        assert f"rate{long}" in alerts[alert] and f"rate{short}" in alerts[alert]
        assert f"{burn:g} * {budget:g}" in alerts[alert]


@pytest.mark.skipif(shutil.which("promtool") is None, reason="promtool is not installed")
def test_promtool_accepts_the_rules(doc, tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump({"groups": doc["spec"]["groups"]}))
    done = subprocess.run(
        ["promtool", "check", "rules", str(path)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr
