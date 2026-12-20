"""Day 94: the issue-triage eval as an Inspect task, plus the eval-split export it shares with
Day 92's lm-eval tasks.

    uv run python -m labs.week_19.inspect_triage          # write output/issue_triage_eval.jsonl
    uv run inspect eval labs/week_19/inspect_triage.py --model mockllm/model --limit 5
    uv run inspect eval labs/week_19/inspect_triage.py \\
        --model hf/local -M model_path=labs/week_19/output/merged-triage-v1 -M do_sample=false

Inspect's Hugging Face provider samples by default (`do_sample=True`), so pass
`-M do_sample=false` for a greedy, repeatable eval. It loads a full model from `model_path`,
so a LoRA adapter must be merged first (`merge_and_unload`, Day 87).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, grouped, scorer, stderr
from inspect_ai.solver import TaskState, generate, system_message

from labs.week_17.dataprep import SYSTEM_PROMPT

EVAL_JSONL = Path(__file__).resolve().parent / "output" / "issue_triage_eval.jsonl"
LABEL_RE = re.compile(r"\b(bug|feature|docs|question)\b")


def export_eval_split(path: Path = EVAL_JSONL) -> Path:
    """Write the decontaminated eval split (Day 81) as JSON Lines: title, body, label, priority."""
    from labs.week_17.dataprep import load_clean_splits

    path.parent.mkdir(parents=True, exist_ok=True)
    rows = load_clean_splits()["eval"].to_dict("records")
    path.write_text("".join(json.dumps({k: r[k] for k in ("title", "body", "label", "priority")}) + "\n"
                            for r in rows))
    return path


def load_samples(path: Path = EVAL_JSONL) -> list[Sample]:
    if not path.exists():
        export_eval_split(path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [Sample(id=i, input=f"Title: {r['title']}\n\n{r['body']}", target=r["label"],
                   metadata={"label": r["label"], "priority": r["priority"]})
            for i, r in enumerate(rows)]


@scorer(metrics=[accuracy(), stderr(), grouped(accuracy(), "label")])
def first_label():
    """Correct when the first label word in the reply equals the target."""

    async def score(state: TaskState, target: Target) -> Score:
        reply = state.output.completion
        m = LABEL_RE.search(reply.lower())
        answer = m.group(1) if m else "invalid"
        return Score(value=CORRECT if answer == target.text else INCORRECT,
                     answer=answer, explanation=reply)

    return score


@task
def issue_triage(path: str = str(EVAL_JSONL)) -> Task:
    return Task(
        dataset=MemoryDataset(load_samples(Path(path)), name="issue_triage_eval"),
        solver=[system_message(SYSTEM_PROMPT), generate()],
        scorer=first_label(),
        config=GenerateConfig(max_tokens=4),
    )


if __name__ == "__main__":
    print(f"wrote {export_eval_split()}")
