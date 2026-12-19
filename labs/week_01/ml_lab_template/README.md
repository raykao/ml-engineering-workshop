# `ml-lab` template (reference files for Day 2)

These are the reference versions of the files you create in your own `ml-lab` portfolio
repository on [Day 2](../../../course/month-01-foundations/week-01-orientation-and-tooling/day-002-your-ml-workstation.md).
Compare against them; don't just copy them. The Day 2 session walks through each one.

| File in this folder | Where it goes in `ml-lab` | What it does |
| --- | --- | --- |
| [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) | `.devcontainer/devcontainer.json` | Reproducible dev environment for VS Code Dev Containers and GitHub Codespaces |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | `.github/workflows/ci.yml` | CI: `uv sync --locked`, `ruff check`, `pytest` |
| [`pyproject.snippet.toml`](pyproject.snippet.toml) | merge into `pyproject.toml` | What `pyproject.toml` should look like after `uv add`, plus ruff and pytest config |
| [`journal/TEMPLATE.md`](journal/TEMPLATE.md) | `journal/TEMPLATE.md` | Daily learning-journal template (copy to `journal/day-NNN.md` each session) |
| [`notebooks/day_002_hello.py`](notebooks/day_002_hello.py) | `notebooks/day_002_hello.py` | Your first percent-format notebook |
| [`tests/test_smoke.py`](tests/test_smoke.py) | `tests/test_smoke.py` | First tests, so CI has something to run |

Final layout of `ml-lab` after Day 2:

```text
ml-lab/
├── .devcontainer/devcontainer.json
├── .github/workflows/ci.yml
├── .gitignore            # created by uv init
├── .python-version       # created by uv init
├── README.md
├── journal/
│   ├── TEMPLATE.md
│   └── day-002.md
├── notebooks/
│   └── day_002_hello.py
├── pyproject.toml
├── src/ml_lab/__init__.py   # created by uv init --package
├── tests/test_smoke.py
└── uv.lock
```

The `.github/workflows/ci.yml` here does not run in *this* course repository: GitHub only runs
workflows from the repository root's `.github/workflows/`. It was validated with
[actionlint](https://github.com/rhysd/actionlint) and by running the same commands locally in a
freshly `uv init`-ed project.
