"""Glue that lets the same code run on a laptop and on Databricks (Days 36-40).

Rules this module encodes:

* Detect Databricks from the environment, never from a flag you have to remember to flip.
* Locally, MLflow uses a SQLite file; on Databricks it uses the workspace tracking server and the
  Unity Catalog model registry (``databricks-uc``).
* Models in Unity Catalog have three-level names, ``<catalog>.<schema>.<model>``; locally they
  are plain names.
* A Databricks "source" notebook is an ordinary ``.py`` file whose first line is a marker and whose
  cells are separated by a marker line. ``run_notebook_source`` runs one locally.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import mlflow

OUT = Path(__file__).resolve().parent / "output"
NOTEBOOK_HEADER = "# Databricks notebook source"
CELL_SEPARATOR = "# COMMAND ----------"
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def on_databricks() -> bool:
    """True inside a Databricks notebook, job or serverless task (the runtime sets this variable)."""
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


@dataclass(frozen=True)
class MlflowTarget:
    tracking_uri: str
    registry_uri: str
    experiment: str

    @property
    def is_databricks(self) -> bool:
        return self.tracking_uri == "databricks"


def configure_mlflow(experiment: str, tracking_uri: str | None = None) -> MlflowTarget:
    """Point MLflow at the right backend and select ``experiment``.

    On Databricks the experiment must be an absolute workspace path such as
    ``/Users/<you>/ci-failure``; locally any name works.
    """
    if on_databricks():
        tracking_uri, registry_uri = "databricks", "databricks-uc"
    else:
        tracking_uri = tracking_uri or f"sqlite:///{OUT / 'mlflow.db'}"
        registry_uri = tracking_uri
        OUT.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(registry_uri)
    if tracking_uri.startswith("sqlite:///") and mlflow.get_experiment_by_name(experiment) is None:
        # keep local artifacts next to the SQLite file instead of a stray ./mlruns in whatever the cwd is
        db_dir = Path(tracking_uri.removeprefix("sqlite:///")).resolve().parent
        mlflow.create_experiment(experiment, artifact_location=(db_dir / "artifacts" / experiment).as_uri())
    mlflow.set_experiment(experiment)
    return MlflowTarget(tracking_uri, registry_uri, experiment)


def qualified_model_name(model: str, catalog: str | None, schema: str | None, target: MlflowTarget) -> str:
    """``catalog.schema.model`` for Unity Catalog; the bare name for a local registry."""
    if not target.is_databricks:
        return model
    if not (catalog and schema):
        raise ValueError("Unity Catalog needs a catalog and a schema: pass --catalog and --schema")
    for part in (catalog, schema, model):
        if not _NAME.match(part):
            raise ValueError(f"{part!r} is not a valid Unity Catalog identifier here (letters, digits, underscore)")
    return f"{catalog}.{schema}.{model}"


def split_notebook_source(text: str) -> list[str]:
    """Split Databricks source format into cells. Raises if the header is missing."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != NOTEBOOK_HEADER:
        raise ValueError(f"not a Databricks source notebook: the first line must be {NOTEBOOK_HEADER!r}")
    cells: list[list[str]] = [[]]
    for line in lines[1:]:
        if line.strip() == CELL_SEPARATOR:
            cells.append([])
        else:
            cells[-1].append(line)
    return ["\n".join(c).strip("\n") for c in cells if "".join(c).strip()]


def is_magic_cell(cell: str) -> bool:
    """A cell made of ``# MAGIC`` lines is %md/%sql/%pip: it is not Python and does not run locally."""
    lines = [ln for ln in cell.splitlines() if ln.strip()]
    return bool(lines) and all(ln.startswith("# MAGIC") for ln in lines)


def run_notebook_source(path: str | Path, namespace: dict | None = None) -> dict:
    """Execute a Databricks source notebook locally, cell by cell, skipping magic cells."""
    ns = {"__name__": "__notebook__"} if namespace is None else namespace
    for i, cell in enumerate(split_notebook_source(Path(path).read_text())):
        if is_magic_cell(cell):
            continue
        exec(compile(cell, f"{path}[cell {i}]", "exec"), ns)  # noqa: S102 - running our own lab code
    return ns
