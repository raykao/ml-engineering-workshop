import json
import tomllib
from pathlib import Path

from labs.week_01.day_002_workstation import in_virtualenv, package_versions

TEMPLATE = Path(__file__).resolve().parent / "ml_lab_template"


def test_package_versions_reports_missing_packages_as_none():
    versions = package_versions(["numpy", "definitely-not-a-real-package-xyz"])
    assert versions["numpy"] is not None
    assert versions["definitely-not-a-real-package-xyz"] is None


def test_tests_run_inside_the_uv_virtualenv():
    assert in_virtualenv()


def test_template_config_files_parse():
    devcontainer = json.loads((TEMPLATE / ".devcontainer" / "devcontainer.json").read_text())
    assert "uv sync" in devcontainer["postCreateCommand"]
    pyproject = tomllib.loads((TEMPLATE / "pyproject.snippet.toml").read_text())
    assert pyproject["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests"]
