"""The custom lm-evaluation-harness tasks stay registered and in sync with the triage labels."""

from __future__ import annotations

from pathlib import Path

import yaml

from labs.week_17.issues import LABELS

TASK_DIR = Path(__file__).resolve().parent / "lm_eval_tasks"


def _load(name: str) -> dict:
    return yaml.safe_load((TASK_DIR / "issue_triage" / f"{name}.yaml").read_text())


def test_custom_tasks_are_registered():
    from lm_eval.tasks import TaskManager

    tm = TaskManager(include_path=str(TASK_DIR))
    assert {"issue_triage_mc", "issue_triage_gen"} <= set(tm.all_tasks)


def test_task_configs_match_the_triage_labels():
    mc, gen = _load("issue_triage_mc"), _load("issue_triage_gen")
    assert mc["doc_to_choice"] == LABELS
    assert mc["doc_to_text"] == gen["doc_to_text"]
    regex = gen["filter_list"][0]["filter"][1]["regex_pattern"]
    assert all(label in regex for label in LABELS)
