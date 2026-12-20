from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def test_prometheusrule_matches_rule_file():
    rules = yaml.safe_load((HERE / "monitoring" / "rules.yml").read_text())
    crd = yaml.safe_load((HERE / "monitoring" / "prometheusrule.yaml").read_text())
    assert crd["apiVersion"] == "monitoring.coreos.com/v1" and crd["kind"] == "PrometheusRule"
    assert crd["spec"] == rules


def test_every_alert_has_severity_and_summary():
    rules = yaml.safe_load((HERE / "monitoring" / "rules.yml").read_text())
    alerts = [r for g in rules["groups"] for r in g["rules"] if "alert" in r]
    assert len(alerts) >= 4
    for a in alerts:
        assert a["labels"]["severity"] in {"page", "ticket"}, a["alert"]
        assert a["annotations"]["summary"], a["alert"]


def test_deploy_manifest_pins_model_by_placeholder_only():
    docs = list(yaml.safe_load_all((HERE / "deploy" / "triage-server.yaml").read_text()))
    deploy = next(d for d in docs if d["kind"] == "Deployment")
    pod = deploy["spec"]["template"]["spec"]
    assert pod["volumes"][0]["image"]["reference"] == "MODEL_IMAGE"  # JSON-patch path index 0
    server = pod["containers"][0]
    assert {"startupProbe", "readinessProbe", "livenessProbe"} <= server.keys()
    assert "/models/model.gguf" in server["args"] and "--metrics" in server["args"]
