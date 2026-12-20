"""Tests for Days 36-40: the Databricks glue, data prep, Delta tables, registry gate, DDP and the bundle files."""

from __future__ import annotations

import json
import py_compile
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from labs.week_08 import lakehouse
from labs.week_08.data_prep import ROLLING, add_rolling_fail_rate, clean, validate
from labs.week_08.dbx import (
    MlflowTarget,
    is_magic_cell,
    on_databricks,
    qualified_model_name,
    run_notebook_source,
    split_notebook_source,
)
from labs.week_08.parallelism_math import (
    memory_table,
    ring_allreduce_gb,
    tensor_pipeline_per_gpu_gb,
)
from labs.week_08.train_register import Gate, decide_promotion, parse_args

HERE = Path(__file__).parent
REPO = HERE.parents[1]


def frame(failed_by_repo: dict[str, list[int]]) -> pd.DataFrame:
    rows = []
    t = pd.Timestamp("2026-01-01")
    n = 0
    for repo, labels in failed_by_repo.items():
        for label in labels:
            rows.append({"run_id": n, "timestamp": t + pd.Timedelta(minutes=n), "repo": repo, "failed": label,
                         "lines_added": 1, "lines_deleted": 1, "hour_of_day": 3})
            n += 1
    return pd.DataFrame(rows)


# --- Databricks glue ------------------------------------------------------------------------------


def test_on_databricks_follows_the_runtime_variable(monkeypatch):
    monkeypatch.delenv("DATABRICKS_RUNTIME_VERSION", raising=False)
    assert not on_databricks()
    monkeypatch.setenv("DATABRICKS_RUNTIME_VERSION", "client.4.0")
    assert on_databricks()


def test_unity_catalog_names_are_three_level_only_on_databricks():
    uc = MlflowTarget("databricks", "databricks-uc", "/Users/me/x")
    local = MlflowTarget("sqlite:///x.db", "sqlite:///x.db", "x")
    assert qualified_model_name("m", "main", "ml", uc) == "main.ml.m"
    assert qualified_model_name("m", None, None, local) == "m"
    with pytest.raises(ValueError, match="catalog and a schema"):
        qualified_model_name("m", None, "ml", uc)
    with pytest.raises(ValueError, match="not a valid"):
        qualified_model_name("m", "main", "bad-name", uc)


def test_source_notebook_parsing():
    text = "# Databricks notebook source\n# MAGIC %md\n# MAGIC hi\n\n# COMMAND ----------\n\nx = 1\n"
    cells = split_notebook_source(text)
    assert [is_magic_cell(c) for c in cells] == [True, False]
    with pytest.raises(ValueError, match="not a Databricks source notebook"):
        split_notebook_source("x = 1\n")


def test_hello_notebook_runs_locally(capsys):
    run_notebook_source(HERE / "notebooks" / "day_036_hello_databricks.py")
    out = capsys.readouterr().out
    assert "on Databricks : False" in out
    assert "spark available: False" in out


# --- Data prep ------------------------------------------------------------------------------------


def test_validate_and_clean_remove_exactly_the_violations():
    df = frame({"a": [0, 1, 0, 1, 0]})
    bad = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    bad.loc[1, "lines_added"] = -5
    bad.loc[2, "hour_of_day"] = 99
    assert validate(bad)["duplicate_run_id"] == 1
    assert validate(bad)["negative_lines"] == 1
    assert validate(bad)["bad_hour"] == 1
    assert set(validate(clean(bad)).values()) == {0}
    assert len(clean(bad)) == 3


def test_rolling_failure_rate_never_sees_the_current_label():
    df = frame({"a": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1], "b": [0] * 8})
    out = add_rolling_fail_rate(df, window=3, min_history=2).set_index("run_id")
    a = out[out["repo"] == "a"]
    assert a[ROLLING].iloc[:2].isna().all()  # fewer than 2 earlier runs
    assert a[ROLLING].iloc[2] == 1.0  # mean of runs 0-1
    assert a[ROLLING].iloc[5] == 1.0  # window of 3 = runs 2-4, all failures
    assert a[ROLLING].iloc[6] == pytest.approx(2 / 3)  # runs 3-5: 1, 1, 0
    assert out[out["repo"] == "b"][ROLLING].dropna().eq(0).all()  # repos do not mix

    flipped = df.copy()
    flipped.loc[flipped.index[-1], "failed"] = 1 - flipped["failed"].iloc[-1]
    same = add_rolling_fail_rate(flipped, window=3, min_history=2)[ROLLING]
    np.testing.assert_array_equal(same.to_numpy(), add_rolling_fail_rate(df, window=3, min_history=2)[ROLLING].to_numpy())


def test_spark_twin_compiles_and_uses_the_same_window():
    path = HERE / "spark" / "data_prep_spark.py"
    py_compile.compile(str(path), doraise=True, cfile=str(HERE / "output" / "spark_check.pyc"))
    source = path.read_text()
    assert "rowsBetween(-window, -1)" in source  # the current row is excluded, as in pandas shift(1)
    assert 'partitionBy("repo")' in source


# --- Delta Lake (delta-rs) ------------------------------------------------------------------------


def test_delta_versions_time_travel_merge_and_schema_enforcement(tmp_path):
    path = tmp_path / "t"
    df = pd.DataFrame({"run_id": [1, 2, 3], "failed": [0, 1, 0]})
    lakehouse.write_table(df, path)
    lakehouse.write_table(pd.DataFrame({"run_id": [4], "failed": [1]}), path, mode="append")
    assert len(lakehouse.read_table(path)) == 4
    assert len(lakehouse.read_table(path, version=0)) == 3  # time travel
    assert lakehouse.log_files(path) == ["00000000000000000000.json", "00000000000000000001.json"]

    metrics = lakehouse.upsert(path, pd.DataFrame({"run_id": [2, 9], "failed": [0, 1]}), key="run_id")
    assert (metrics["num_target_rows_updated"], metrics["num_target_rows_inserted"]) == (1, 1)
    now = lakehouse.read_table(path).set_index("run_id")["failed"]
    assert now[2] == 0 and now[9] == 1

    with pytest.raises(Exception, match="cast|Cast|schema|type"):
        lakehouse.write_table(pd.DataFrame({"run_id": ["x"], "failed": [1]}), path, mode="append")

    lakehouse.restore(path, 0)
    assert len(lakehouse.read_table(path)) == 3
    assert list(lakehouse.history(path)["version"]) == [0, 1, 2, 3]  # restore is a new commit, not a rewind


# --- Promotion gate -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("candidate", "champion", "expected"),
    [
        (0.60, None, False),  # below the floor
        (0.70, None, True),  # first model that clears the floor
        (0.70, 0.71, False),  # regression beyond tolerance
        (0.708, 0.71, True),  # within tolerance
        (0.75, 0.71, True),  # improvement
    ],
)
def test_decide_promotion(candidate, champion, expected):
    gate = decide_promotion(candidate, champion, min_auc=0.68, max_regression=0.005)
    assert isinstance(gate, Gate)
    assert gate.passed is expected


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    """Train twice into a throwaway SQLite registry: the first passes the gate, the second must not."""
    from labs.week_08.train_register import train_and_register

    root = tmp_path_factory.mktemp("registry")
    uri = f"sqlite:///{root / 'mlflow.db'}"
    first = train_and_register(experiment="t", epochs=2, tracking_uri=uri)
    second = train_and_register(experiment="t", epochs=2, tracking_uri=uri, min_auc=0.99)
    return root, uri, first, second


def test_gate_promotes_then_blocks(registry):
    _, _, first, second = registry
    assert first["gate"]["passed"] and first["aliases"] == {"candidate": 1, "champion": 1}
    assert not second["gate"]["passed"]
    assert second["aliases"] == {"candidate": 2, "champion": 1}  # champion unchanged
    assert first["metrics"]["val_auc"] > 0.65


def test_registered_model_is_self_contained(registry, tmp_path):
    """Load by alias in a fresh process in which the course repository cannot be imported."""
    _, uri, _, _ = registry
    csv = REPO / "labs" / "data" / "ci_runs.csv"
    proc = subprocess.run(
        [sys.executable, str(HERE / "serve_check.py"), "--isolate", "--tracking-uri", uri,
         "--model-uri", "models:/ci_failure_net@champion", "--csv", str(csv), "--rows", "3"],
        cwd=tmp_path, capture_output=True, text=True, timeout=240, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "repo importable before load: False" in proc.stdout
    assert "/code/labs" in proc.stdout  # imported from the copy inside the model artifact
    probs = [float(s) for s in re.findall(r"^\s*(0\.\d+)\s*$", proc.stdout, flags=re.MULTILINE)]
    assert len(probs) == 3 and all(0 < p < 1 for p in probs)


# --- Distributed training -------------------------------------------------------------------------


def torchrun(script: str, port: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", f"--master_port={port}",
         str(HERE / script)],
        cwd=REPO, capture_output=True, text=True, timeout=280, check=False,
    )


def test_ddp_averages_gradients_across_two_processes():
    result_file = HERE / "output" / "ddp_result_world2.json"
    result_file.unlink(missing_ok=True)
    proc = torchrun("ddp_train.py", 18213)
    assert proc.returncode == 0, proc.stderr[-2000:]
    r = json.loads(result_file.read_text())
    g = r["gradient_check"]
    assert r["world_size"] == 2 and r["backend"] == "gloo"
    assert g["per_rank_vs_each_other"] > 1e-3  # the two ranks really did compute different gradients
    assert g["ddp_vs_mean_of_rank_grads"] < 1e-6  # ...and DDP's gradient is their mean
    assert g["ddp_vs_single_process_full_batch"] < 1e-5  # ...which equals the one-process full-batch gradient
    assert r["training"]["weights_identical_across_ranks"]
    assert r["training"]["val_auc"] > 0.65


def test_fsdp2_shards_parameters_across_ranks():
    proc = torchrun("fsdp_demo.py", 18214)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "DTensor" in proc.stdout
    held = int(re.search(r"held by rank 0\s*:\s*([\d,]+)", proc.stdout).group(1).replace(",", ""))
    total = int(re.search(r"params in the model\s*:\s*([\d,]+)", proc.stdout).group(1).replace(",", ""))
    assert 0.45 < held / total < 0.55
    assert re.search(r"max\|sharded - plain\| = (0\.00e\+00|\d\.\d+e-\d+)", proc.stdout)


def test_memory_math():
    table = memory_table((7,), n_gpus=8).iloc[0]
    assert table["unsharded GB"] == 112.0  # 7e9 params x 16 bytes
    assert table["ZeRO-1"] == "38"  # 2 + 2 + 12/8 bytes per param: only the optimizer state and master copy shard
    assert table["ZeRO-3"] == "14"  # 112 / 8
    assert ring_allreduce_gb(1e9, 2, 2) == pytest.approx(2.0)  # 2 * (2-1)/2 * 2 GB
    assert tensor_pipeline_per_gpu_gb(70e9, 8, 4) == pytest.approx(70e9 / 32 * 16 / 1e9)


# --- Bundle and workflow files --------------------------------------------------------------------


def test_bundle_job_parameters_are_accepted_by_the_training_script():
    cfg = yaml.safe_load((HERE / "bundle" / "resources" / "ci_failure_net.yml").read_text())
    tasks = {t["task_key"]: t for t in cfg["resources"]["jobs"]["train_ci_failure_net"]["tasks"]}
    assert tasks["train_register"]["depends_on"] == [{"task_key": "build_silver"}]
    params = [re.sub(r"\$\{[^}]+\}", "x", p) for p in tasks["train_register"]["spark_python_task"]["parameters"]]
    assert params[0] == "train"
    ns = parse_args([*params[1:-2], "--min-auc", "0.7"])
    assert ns.model_name == "x" and ns.source_table.endswith(".ci_runs_silver")
    entry = (HERE / tasks["train_register"]["spark_python_task"]["python_file"].removeprefix("../../")).resolve()
    assert entry.exists()


def test_bundle_resource_keys_are_unique_across_types():
    cfg = yaml.safe_load((HERE / "bundle" / "resources" / "ci_failure_net.yml").read_text())["resources"]
    keys = [k for kind in cfg.values() for k in kind]
    assert len(keys) == len(set(keys))  # the CLI rejects duplicates even across resource types


@pytest.mark.parametrize("name", ["databricks-validate.yml", "databricks-deploy.yml"])
def test_workflows_pin_actions_and_use_oidc(name):
    text = (HERE / "workflows" / name).read_text()
    wf = yaml.safe_load(text)
    assert wf["permissions"]["id-token"] == "write"
    assert not re.search(r"uses: [^\s@]+@(main|master)\b", text)  # no moving branches
    assert "DATABRICKS_TOKEN" not in text  # OIDC, not a stored secret
    assert "databricks/setup-cli@v" in text
