"""Monitor, manifests, workflow and rubric: structural invariants that need no cluster or network."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from labs.week_12 import rubric
from labs.week_12.monitor import check_window
from labs.week_12.spec import load_spec

HERE = Path(__file__).parent


def window(scores):
    return pd.DataFrame({"probability": scores})


def test_monitor_quiet_on_same_distribution():
    rng = np.random.default_rng(0)
    ref = rng.beta(2, 5, 4000)
    report = check_window(ref, window(rng.beta(2, 5, 1000)))
    assert report.status == "ok"


def test_monitor_alerts_on_shifted_scores():
    rng = np.random.default_rng(0)
    report = check_window(rng.beta(2, 5, 4000), window(rng.beta(5, 2, 1000)))
    assert report.status == "ALERT"
    assert {a.signal for a in report.alerts} >= {"score PSI", "flag rate"}


def test_monitor_refuses_to_judge_tiny_windows():
    rng = np.random.default_rng(0)
    report = check_window(rng.beta(2, 5, 4000), window(rng.beta(5, 2, 50)))
    assert report.status == "watch"
    assert report.score_psi is None


def manifests():
    docs = []
    for path in (HERE / "k8s").glob("*.yaml"):
        if path.name != "kustomization.yaml":
            docs += [d for d in yaml.safe_load_all(path.read_text()) if d]
    return docs


def test_every_manifest_is_listed_in_the_kustomization():
    kustomization = yaml.safe_load((HERE / "k8s" / "kustomization.yaml").read_text())
    on_disk = {p.name for p in (HERE / "k8s").glob("*.yaml")} - {"kustomization.yaml"}
    assert set(kustomization["resources"]) == on_disk


def test_deployment_is_hardened_and_probed():
    (deploy,) = [d for d in manifests() if d["kind"] == "Deployment"]
    spec = deploy["spec"]["template"]["spec"]
    (c,) = spec["containers"]
    assert spec["automountServiceAccountToken"] is False
    assert c["securityContext"]["runAsNonRoot"] is True
    assert c["securityContext"]["readOnlyRootFilesystem"] is True
    assert c["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert c["readinessProbe"]["httpGet"]["path"] == "/readyz"
    assert c["livenessProbe"]["httpGet"]["path"] == "/healthz"
    assert {"cpu", "memory"} <= set(c["resources"]["requests"])
    assert deploy["spec"]["strategy"]["rollingUpdate"]["maxUnavailable"] == 0


def test_hpa_and_pdb_target_the_deployment():
    by_kind = {d["kind"]: d for d in manifests()}
    assert (
        by_kind["HorizontalPodAutoscaler"]["spec"]["scaleTargetRef"]["name"] == "failure-predictor"
    )
    hpa = by_kind["HorizontalPodAutoscaler"]["spec"]
    assert hpa["minReplicas"] >= 2 and hpa["maxReplicas"] > hpa["minReplicas"]
    assert by_kind["PodDisruptionBudget"]["spec"]["minAvailable"] == 1


@pytest.fixture(scope="module")
def workflow():
    return yaml.safe_load((HERE / "workflows" / "ci-cd.yml").read_text())


def test_workflow_gates_before_building(workflow):
    jobs = workflow["jobs"]
    gate_steps = [s.get("run", "") for s in jobs["train-and-gate"]["steps"]]
    assert any("labs.week_12.eval_gate" in s for s in gate_steps)
    assert jobs["build-and-attest"]["needs"] == "train-and-gate"
    assert "build-and-attest" in jobs["deploy"]["needs"]


def test_workflow_permissions_are_least_privilege(workflow):
    assert workflow["permissions"] == {"contents": "read"}
    elevated = {
        n for n, j in workflow["jobs"].items() if "permissions" in j and len(j["permissions"]) > 1
    }
    assert elevated == {"build-and-attest"}
    assert workflow["jobs"]["build-and-attest"]["permissions"]["attestations"] == "write"


def test_workflow_attests_and_verifies_by_digest(workflow):
    steps = workflow["jobs"]["build-and-attest"]["steps"]
    attest = [s for s in steps if s.get("uses", "").startswith("actions/attest@")]
    assert attest and "digest" in attest[0]["with"]["subject-digest"]
    deploy_runs = " ".join(s.get("run", "") for s in workflow["jobs"]["deploy"]["steps"])
    assert "gh attestation verify" in deploy_runs
    assert workflow["jobs"]["deploy"]["environment"] == "production"


def test_rubric_weights_and_scoring():
    assert sum(d.weight for d in rubric.RUBRIC) == 100
    all_threes = dict.fromkeys((d.key for d in rubric.RUBRIC), 3)
    assert rubric.score(all_threes)["score"] == 100
    no_monitoring = {**all_threes, "monitoring": 0}
    result = rubric.score(no_monitoring)
    assert result["score"] >= rubric.PASS_SCORE and not result["passed"]
    assert result["blockers"] == ["monitoring"]
    with pytest.raises(ValueError):
        rubric.score({**all_threes, "evals_first": 4})


def test_reference_implementation_contains_every_rubric_artifact():
    assert all(rubric.reference_artifacts().values())
    assert load_spec().name == "build-failure-predictor"
