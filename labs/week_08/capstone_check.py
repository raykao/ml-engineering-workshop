"""Day 40 capstone: an executable acceptance check for the local path.

    uv run python labs/week_08/capstone_check.py

It runs the whole local pipeline against a throwaway SQLite registry and prints PASS/FAIL per criterion:

1. train, track and register a model; the gate promotes the first version to ``champion``;
2. an impossible floor blocks the second version and leaves ``champion`` alone;
3. the champion loads in a process where the repository cannot be imported and scores raw rows;
4. the bundle's resource keys are unique and the job parameters parse with the training script;
5. both workflows pin their actions, use OIDC and never mention a stored Databricks token.

The Databricks steps (``bundle validate/deploy/run``) are not executed here: they need a workspace.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from labs.week_08.train_register import parse_args, train_and_register

HERE = Path(__file__).parent
REPO = HERE.parents[1]
WORK = HERE / "output" / "capstone"


def static_checks() -> dict[str, bool]:
    """Checks on the bundle and workflow files that need no workspace."""
    resources = yaml.safe_load((HERE / "bundle" / "resources" / "ci_failure_net.yml").read_text())["resources"]
    keys = [key for kind in resources.values() for key in kind]
    tasks = {t["task_key"]: t for t in resources["jobs"]["train_ci_failure_net"]["tasks"]}
    raw = tasks["train_register"]["spark_python_task"]["parameters"]
    params = [re.sub(r"\$\{[^}]+\}", "x", p.replace("${var.min_auc}", "0.7")) for p in raw]
    try:
        parse_args(params[1:])
        parses = True
    except SystemExit:
        parses = False

    workflows = [(HERE / "workflows" / n).read_text() for n in ("databricks-validate.yml", "databricks-deploy.yml")]
    return {
        "bundle resource keys are unique across types": len(keys) == len(set(keys)),
        "job parameters parse with train_register": parses,
        "workflows pin actions (no @main)": not any(re.search(r"uses: [^\s@]+@(main|master)\b", w) for w in workflows),
        "workflows use OIDC, no stored token": all("github-oidc" in w and "DATABRICKS_TOKEN" not in w for w in workflows),
    }


def isolated_serve(uri: str) -> bool:
    proc = subprocess.run(
        [sys.executable, str(HERE / "serve_check.py"), "--isolate", "--tracking-uri", uri,
         "--model-uri", "models:/ci_failure_net@champion", "--csv", str(REPO / "labs" / "data" / "ci_runs.csv"),
         "--rows", "3"],
        cwd=WORK, capture_output=True, text=True, timeout=300, check=False,
    )
    return proc.returncode == 0 and "repo importable before load: False" in proc.stdout and "/code/labs" in proc.stdout


def main() -> int:
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    uri = f"sqlite:///{WORK / 'mlflow.db'}"

    first = train_and_register(experiment="capstone", epochs=8, tracking_uri=uri)
    second = train_and_register(experiment="capstone", epochs=2, tracking_uri=uri, min_auc=0.99)
    results = {
        "first version passes the gate and becomes champion": first["gate"]["passed"] and first["aliases"].get("champion") == 1,
        "impossible floor blocks v2; champion unchanged": (not second["gate"]["passed"])
        and second["aliases"] == {"candidate": 2, "champion": 1},
        "champion loads with the repo un-importable and scores raw rows": isolated_serve(uri),
        **static_checks(),
    }
    for name, ok in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print(f"val AUC {first['metrics']['val_auc']:.4f}   test AUC {first['metrics']['test_auc']:.4f} "
          f"(logistic regression {first['metrics']['baseline_logreg_test_auc']:.4f})")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
