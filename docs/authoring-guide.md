# Authoring guide

This guide defines how every session in the workshop is written. Use it when you extend the course
(for example, when writing the daily content for Months 2–6), so the voice, structure and lab
conventions stay consistent.

## Audience

The learner is a **GitHub Solutions Engineer and former Microsoft Global Black Belt (GBB) in Cloud
Native / Core Infrastructure**. Assume they:

- Are fluent in Kubernetes, containers, networking, Azure, Infrastructure as Code (IaC), CI/CD and
  GitHub Actions. Do **not** explain these. Use them as anchors for analogies.
- Can read and write Python at a working level, but may not know the scientific Python stack
  (NumPy, pandas, scikit-learn, PyTorch).
- Are **new to machine learning (ML)**: math, vocabulary and workflow need explaining from first
  principles, without condescension.
- Want to *ship* models, not just run notebooks. Every concept should connect to how it shows up in
  a production system.

## Voice and reading level

- Professional, conversational, direct. Write like a senior engineer explaining things to a peer
  from another discipline.
- Short paragraphs. Prefer concrete examples over abstract definitions.
- **Spell out every acronym on first use in every session file**, e.g. "Area Under the Curve (AUC)".
  Each session should stand on its own.
- Use infrastructure analogies where they genuinely clarify, and say where the analogy breaks.
  Examples: a training run is like a build; model weights are like a compiled binary; the MLflow
  Model Registry is like a container registry with movable tags (aliases); data drift is like
  configuration drift.
- Math: intuition first, then notation, then code. Use LaTeX sparingly (`$...$` inline, `$$...$$`
  display; GitHub renders both). Always follow an equation with a plain-English reading of it.
- **Bold** every new ML term on first use. Every such term must have an entry in
  [GLOSSARY.md](../GLOSSARY.md).

## Session structure (2 hours)

Each session is one Markdown file named `day-NNN-short-slug.md` (`NNN` is the global course day,
zero-padded to three digits) inside `course/month-MM-*/week-WW-*/`. Use exactly these sections:

```markdown
# Day N — Title

> **Month M · Week W · Session N of 120** · ~2 hours
> **Prerequisites:** Day X (what you need from it)
> **You will leave with:** one-sentence concrete outcome

## Learning objectives
3–5 bullets, each starting with a verb (Explain, Implement, Compare, Diagnose…).

## Session plan
| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from the previous session |
| 0:10–0:50 | Learn | Concept reading (this document) |
| 0:50–1:45 | Build | Hands-on lab |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)
2–4 recall questions about the previous session (answers in a collapsed <details> block).

## Learn (40 min)
The "academic" content: concepts, intuition, math, diagrams (Mermaid is fine), infra analogies,
and "In production" call-outs that link the concept to real systems.

## Build (55 min)
Step-by-step lab. Numbered steps, exact commands, expected output, and "What just happened?"
explanations. Link to the reference solution under `labs/`.

## Reflect (15 min)
### Check your understanding
4–6 questions mixing recall and application, answers in a collapsed <details> block.
### Journal prompt
One prompt for the learner's learning journal.
### Study with NotebookLM
Sources to add to the week's NotebookLM notebook, plus 2–3 prompts to run. (Google renamed
NotebookLM to Gemini Notebook in July 2026; the course keeps the familiar name, as Day 5 explains.)

## Stretch goals (optional)
1–3 extras for days with spare energy.

## Further reading
3–6 high-quality, stable links (official docs, seminal papers, well-known free books/courses).

## New terms
Comma-separated list of the terms this session introduces (all present in GLOSSARY.md).
```

Fridays (Days 5, 10, 15, …) follow the same shape, but **Learn** is a short consolidation and
**Build** is a week project or review challenge.

## Lab conventions

- Reference labs live in `labs/week_WW/` (underscores, so they are importable Python packages; each
  folder has an `__init__.py`).
- Labs are Python scripts in **percent format** (`# %%` cell markers). They run top to bottom as a
  script (`uv run python labs/week_01/day_003_numpy.py`) *and* cell by cell as an interactive
  notebook in VS Code or Jupyter. Name them `day_NNN_slug.py`.
- The repository is an installable package (`uv sync` installs it in editable mode), so labs can
  `from labs.common.data import load_ci_runs` from any working directory.
- The running dataset for Months 1–3 is synthetic GitHub Actions CI runs. Load it with
  `labs.common.data.load_ci_runs()`. See [make_ci_dataset.py](../labs/common/make_ci_dataset.py)
  for its columns and its deliberate traps (leakage, imbalance, missing values, interactions,
  drift).
- Labs must run on a laptop CPU in under about 2 minutes, and must be verified by actually running
  them.
- Put reusable lab code in small functions and cover it with `pytest` tests named
  `labs/week_WW/test_*.py`. Run them with `uv run pytest`.
- Write generated files (plots, MLflow runs, models) under `labs/week_WW/output/` (git-ignored),
  never the repository root.
- The learner builds their own portfolio repository (`ml-lab`, created on Day 2) alongside the
  course. The labs here are the **reference solutions** they can compare against.

## Links

- Use relative links inside the repository.
- External links should point to official documentation, papers (arXiv) or established free
  resources, and must resolve at the time of writing.
