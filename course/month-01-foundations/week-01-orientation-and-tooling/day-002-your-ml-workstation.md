# Day 2 — Your ML workstation

> **Month 1 · Week 1 · Session 2 of 120** · ~2 hours
> **Prerequisites:** Day 1 (uv installed, course cloned, first model run)
> **You will leave with:** your own `ml-lab` GitHub repository with a locked Python environment, a dev container, a registered Jupyter kernel, a percent-format notebook, a learning journal and a green continuous integration (CI) check.

## Learning objectives

- **Explain** why Python environments are harder for machine learning (ML) than for typical services: native libraries, platform-specific wheels and graphics processing unit (GPU) builds.
- **Use** `uv` to install Python, create a project, add dependencies, lock them and run code reproducibly.
- **Compare** notebooks and scripts, and use percent-format scripts to get the benefits of both.
- **Configure** a dev container and a GitHub Actions workflow that rebuild the same environment anywhere.
- **Diagnose** "which Python is this?" problems with a short checklist.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 1 |
| 0:10–0:50 | Learn | Environments and native dependencies, uv, kernels, notebooks vs scripts, dev containers |
| 0:50–1:45 | Build | Create `ml-lab`: uv project, tests, notebook, kernel, dev container, CI, journal |
| 1:45–2:00 | Reflect | Check your understanding + first journal entry + NotebookLM |

## Warm-up (10 min)

1. What are the two parts of a trained model, and which one is like a compiled binary?
2. Name the eight stages of the model lifecycle in order.
3. Yesterday's model scored 78.8% accuracy. Why was that much less impressive than it sounds?
4. Give one way the "training is a build" analogy breaks.

<details>
<summary>Answers</summary>

1. **Architecture** (the shape of the function, usually generic code) and **weights** (the numbers
   training chose). The weights are the opaque, shippable artifact, like a binary.
2. Problem framing → data → training → evaluation → packaging → serving → monitoring → retraining.
3. Always predicting "pass" scores 77.8% because only ~22% of runs fail (class imbalance). The
   model caught only 93 of 886 failures.
4. Any of: behaviour is driven by data rather than code ("data is code"); training is
   nondeterministic unless you engineer reproducibility; models degrade silently as the world
   drifts, even though the artifact never changes.

</details>

## Learn (40 min)

### Why ML environments are harder

For a typical Go or Node.js service, "the environment" is a language runtime plus some pure
source dependencies, and you ship it in a container. Python ML environments have more layers, and
the lower layers are where things break.

```mermaid
flowchart TB
  A["Your code: notebooks, scripts, tests"] --> B["Python packages: pandas, scikit-learn, PyTorch"]
  B --> C["Native libraries inside wheels: OpenBLAS, MKL, libgomp, cuDNN"]
  C --> D["Python interpreter: CPython 3.12"]
  D --> E["OS and C runtime: glibc, macOS, Windows"]
  E --> F["Hardware drivers: NVIDIA driver + CUDA, Apple Metal"]
```

Most of the scientific Python stack is a thin Python layer over compiled C, C++, Fortran or CUDA
code. NumPy's matrix multiply runs a **BLAS (Basic Linear Algebra Subprograms)** library such as
OpenBLAS or Intel MKL (Math Kernel Library). PyTorch bundles hundreds of megabytes of compiled kernels. That code arrives
as a **wheel** (`.whl`), a pre-built binary package whose filename says exactly what it's built for:

```text
numpy-2.5.5-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
      │      │     │      │                                 └ CPU architecture
      │      │     │      └ minimum glibc version (Linux)
      │      │     └ Python ABI (application binary interface): CPython 3.12
      │      └ Python version tag
      └ package version
```

The lockfile you'll generate today lists 65 different NumPy 2.5.5 wheels: one per combination of
Python version, operating system (OS) and central processing unit (CPU). If no wheel matches your platform, pip or uv falls back to compiling from
source, which needs a C compiler and headers you probably don't have, and that's where most
"`pip install` failed with 300 lines of C errors" stories come from.

GPU builds add another axis. A PyTorch wheel is compiled against a specific CUDA (Compute Unified
Device Architecture, NVIDIA's GPU programming platform) version, and that has to be compatible with
the NVIDIA driver on the host. CUDA wheels are several gigabytes and live on separate package indexes.
You'll deal with that in Month 2. Today, notice the shape of the problem: **an ML environment is
a stack of binary compatibility contracts**, and the Python-level version numbers are only the top
layer.

**In production:** this is why ML container images are huge (5–15 GB for GPU images is common), why
they're slow to pull (Day 112 covers cold starts), and why "the same `requirements.txt`" on a
laptop and a GPU node can produce different numerical results: different BLAS libraries or CUDA
kernels sum floating-point numbers in different orders. Differences in the 6th decimal place are
normal; differences in the 2nd mean something is wrong.

### Virtual environments in one paragraph

A **virtual environment** is a directory (by convention `.venv/`) containing a link to a Python
interpreter and its own `site-packages` folder. Activating it, or running through `uv run`, puts
it first on the import path so each project gets its own package versions. The infra analogy is a
container's filesystem layer for Python packages only. Where it breaks: a venv does **not** isolate
the OS libraries, the C runtime or the GPU driver. Two venvs on the same machine share all of
those. That's what dev containers are for (below).

### uv: one tool for the whole Python toolchain

[uv](https://docs.astral.sh/uv/) is a fast Python package and project manager written in Rust. It
replaces a pile of older tools: `pyenv` (installing Pythons), `virtualenv`/`venv`, `pip`,
`pip-tools` (locking) and `pipx` (running tools). The commands you'll use constantly:

| Command | What it does | Infra analogy |
| --- | --- | --- |
| `uv python install 3.12` | Download a standalone CPython build | `nvm install`, `tfenv install` |
| `uv init --package ml-lab` | Create a project with `pyproject.toml`, `src/` layout and `git init` | `go mod init`, `cargo new` |
| `uv add pandas` | Add a dependency to `pyproject.toml`, re-lock, install | `go get`, `npm install --save` |
| `uv add --dev pytest` | Add a development-only dependency (dependency group `dev`) | `npm install --save-dev` |
| `uv lock` | Resolve every dependency to exact versions + hashes in `uv.lock` | `go.sum`, `package-lock.json` |
| `uv sync` | Make `.venv` exactly match the lockfile | `npm ci` |
| `uv sync --locked` | ...and fail if `uv.lock` is out of date with `pyproject.toml` | CI's "lockfile must be committed" check |
| `uv run <cmd>` | Sync if needed, then run `<cmd>` inside `.venv` | `docker run` with the right image |
| `uv tree` | Show the dependency tree | `go mod graph` |
| `uvx ruff check` | Run a tool in a throwaway environment | `npx` |

Two files matter:

- **`pyproject.toml`** holds *intent*: "I need pandas ≥ 3.1". You edit it (mostly through `uv add`).
- **`uv.lock`** holds *resolution*: the exact version and SHA-256 hash of every transitive
  dependency for every supported platform. You commit it and never edit it by hand. It's
  **universal**: one lockfile covers Linux, macOS and Windows, which a `pip freeze` output can't.

A **lockfile** is the single most important reproducibility tool in this course. Without one, the
same `pyproject.toml` installs different versions next month, and an innocent pandas minor upgrade
changes how a column is parsed. That's the "data is code" problem from Day 1 sneaking in through
the dependency graph.

### Jupyter kernels

**Jupyter** splits into two pieces: a *front end* (JupyterLab in a browser, or VS Code) that shows
cells and outputs, and a **kernel**, a separate process that actually executes your code and keeps
variables in memory between cells. A **kernel spec** is a small JSON (JavaScript Object Notation) file that tells front ends
"to start the kernel called `ml-lab`, run *this* Python executable with `-m ipykernel_launcher`".

That indirection is the source of the most common beginner bug in ML: *the notebook runs a
different Python than the terminal*. You `uv add scikit-learn`, the notebook says
`ModuleNotFoundError`, because its kernel points at a system Python. The fix is always the same:
check `sys.executable` in the notebook and point the kernel at the project's `.venv/bin/python`.
VS Code can use `.venv` directly as a kernel; JupyterLab needs a registered kernel spec. You'll
do both today.

### Notebooks vs scripts

Notebooks are excellent for exploration: run a query, look at a plot, tweak, repeat, with state
kept in memory. They're risky for anything you need to trust later.

| Concern | `.ipynb` notebook | Plain script / module |
| --- | --- | --- |
| Exploration, plots inline | Excellent | Awkward |
| **Hidden state** (cells run out of order, deleted cells whose variables still exist) | Common source of bugs | Impossible; runs top to bottom |
| Code review and diffs | JSON with embedded outputs and base64 images: noisy diffs | Clean text diffs |
| Testing and imports | Hard | Natural (`pytest`, `import`) |
| CI | Needs extra tooling | Just run it |

**Hidden state** deserves emphasis. If you run cell 5, edit cell 3, and never re-run cells 4–5,
the notebook shows outputs from code that no longer exists. Results that can't be reproduced by
"Restart kernel and run all" aren't results.

This course uses **percent-format** scripts: ordinary `.py` files where a `# %%` comment starts a
cell and `# %% [markdown]` starts a Markdown cell.

```python
# %% [markdown]
# # Explore CI runs

# %%
import pandas as pd
df = pd.read_csv("ci_runs.csv")

# %%
df["failed"].mean()
```

VS Code shows a **Run Cell** button above each marker and runs cells in an interactive window
with a live kernel, so you get the notebook workflow. On disk it's a normal Python file: it diffs
cleanly, it runs with `uv run python file.py`, `ruff` lints it, and you can import functions from
it in tests. (Tools such as Jupytext can convert between `.py` and `.ipynb` if you need to share a
notebook with output.)

The rule of thumb for the rest of the course: **explore in cells, then promote anything reusable
into a function with a test**. Reference labs follow exactly this pattern.

### Dev containers and Codespaces

You know containers; the new part is using one as your *development* environment. A
**dev container** is defined by `.devcontainer/devcontainer.json` (an open specification at
[containers.dev](https://containers.dev/)). VS Code's Dev Containers extension or GitHub
Codespaces reads it, builds or pulls the image, mounts your repository, runs setup commands and
installs editor extensions. For ML projects it pins the layers a venv can't: OS libraries, the C
runtime, system tools.

The one you'll create today:

```json
{
  "name": "ml-lab",
  "image": "mcr.microsoft.com/devcontainers/python:3-3.12",
  "features": { "ghcr.io/devcontainers/features/github-cli:1": {} },
  "containerEnv": { "UV_LINK_MODE": "copy" },
  "postCreateCommand": "curl -LsSf https://astral.sh/uv/install.sh | sh && ~/.local/bin/uv sync",
  "customizations": { "vscode": { "extensions": ["ms-python.python", "ms-toolsai.jupyter", "..."] } },
  "hostRequirements": { "cpus": 4, "memory": "8gb" }
}
```

- `image` pins Debian + CPython 3.12. `uv sync` then installs exactly what `uv.lock` says.
- `UV_LINK_MODE=copy` stops uv warning about hard links when its cache and the workspace are on
  different filesystems, which is typical in containers.
- `hostRequirements` tells Codespaces to pick a machine with at least 4 cores and 8 GB of random-access memory (RAM).
  Month 1 labs fit comfortably.

**GitHub Codespaces** runs that same container on a cloud VM (virtual machine), so `ml-lab` opens
identically from any laptop or a browser. It's ideal for Months 1 and 3. For GPU work from Month 2
you'll use Google Colab, Databricks or an Azure GPU VM, and the same principle applies: pin the
image, lock the packages.

### A note on GPUs (for later)

You don't need a GPU this month; every lab runs on a laptop CPU in seconds. When you do, the
checklist is: an NVIDIA driver on the host (`nvidia-smi` works), a CUDA-enabled framework build
that matches it, and, in containers, the NVIDIA Container Toolkit so the container can see the
device. On Apple Silicon, PyTorch uses the Metal Performance Shaders (MPS) backend instead of CUDA.
Today's workstation-check script reports which of these you have.

### CI from day one

Your `ml-lab` repo gets a GitHub Actions workflow on its first day. Today it only runs a linter
(**ruff**) and the test runner (**pytest**). On Day 19 it grows into training, evaluation and an
eval gate that blocks pull requests when model quality regresses. Starting with CI now means every
lab you do lands in a repository that already checks itself.

## Build (55 min)

You'll create your portfolio repository, `ml-lab`, step by step. Reference files are in
[`labs/week_01/ml_lab_template/`](../../../labs/week_01/ml_lab_template/README.md), and the
workstation check is [`labs/week_01/day_002_workstation.py`](../../../labs/week_01/day_002_workstation.py).
Work **outside** the course repository, for example in `~/code/`.

### Step 1 — Install Python with uv (3 min)

```bash
uv --version                  # any recent uv is fine
uv python install 3.12        # downloads a standalone CPython 3.12 if you don't have one
uv python list --only-installed
```

**What just happened?** uv keeps its own managed Pythons (under `~/.local/share/uv/python/` on
Linux and macOS) so projects don't depend on whatever the OS ships. If a system Python 3.12
already exists, uv may simply use it.

### Step 2 — Create the project (5 min)

```bash
cd ~/code
uv init --package --python 3.12 ml-lab
cd ml-lab
ls -A
```

Expected:

```text
Initialized project `ml-lab` at `/home/you/code/ml-lab`
.git  .gitignore  .python-version  README.md  pyproject.toml  src
```

`--package` creates an installable package layout (`src/ml_lab/__init__.py`) so your tests and
notebooks can `import ml_lab` from anywhere, the same trick this course repo uses for
`from labs.common.data import load_ci_runs`. `.python-version` pins the interpreter (`3.12`).
`uv init` also ran `git init` and wrote a sensible `.gitignore` that excludes `.venv`.

### Step 3 — Add dependencies and look at the lockfile (7 min)

```bash
uv add numpy pandas matplotlib seaborn scikit-learn
uv add --dev pytest ruff ipykernel
uv tree --depth 1
```

Expected (versions at the time of writing; yours may be newer):

```text
ml-lab v0.1.0
├── matplotlib v3.11.2
├── numpy v2.5.5
├── pandas v3.1.2
├── scikit-learn v1.10.0
├── seaborn v0.13.2
├── ipykernel v7.4.0 (group: dev)
├── pytest v9.2.0 (group: dev)
└── ruff v0.17.8 (group: dev)
```

Now open `pyproject.toml`: `uv add` wrote lower-bound constraints (`"pandas>=3.1.2"`) into
`[project].dependencies` and a `[dependency-groups].dev` table. Open `uv.lock` and search for
`numpy-2.5.5`: you'll see one wheel per platform with a SHA-256 hash, which is the list from the
Learn section. About 54 packages are locked in total, because your 8 direct dependencies pull in
transitive ones (SciPy, joblib, IPython and so on).

**What just happened?** `uv add` edited `pyproject.toml`, re-resolved the whole graph into
`uv.lock`, then synced `.venv`. Runtime dependencies (what a deployed model needs) and dev
dependencies (what *you* need to build and test) are kept separate, which matters on Day 45 when
you package a model into a container image.

### Step 4 — Configure ruff and pytest (3 min)

Append the tool configuration from
[`pyproject.snippet.toml`](../../../labs/week_01/ml_lab_template/pyproject.snippet.toml) to your
`pyproject.toml`:

```toml
[tool.ruff]
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "B"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

`E`/`F` catch syntax problems and undefined names, `I` sorts imports, and `B` (bugbear) catches
common bug patterns like mutable default arguments.

### Step 5 — First tests (5 min)

Create `tests/test_smoke.py` (copy from
[the template](../../../labs/week_01/ml_lab_template/tests/test_smoke.py)): three tiny tests that
prove Python, NumPy and pandas work. Then:

```bash
uv run pytest -q
uv run ruff check .
```

Expected: `3 passed` and `All checks passed!`.

### Step 6 — A percent-format notebook (8 min)

Create `notebooks/day_002_hello.py` from
[the template](../../../labs/week_01/ml_lab_template/notebooks/day_002_hello.py). Run it as a script:

```bash
uv run python notebooks/day_002_hello.py
```

Expected (path will differ):

```text
Python 3.12.x at /home/you/code/ml-lab/.venv/bin/python
numpy 2.5.5, pandas 3.1.2
runner_os
macos      0.163
ubuntu     0.187
windows    0.220
Name: failed, dtype: float64
threshold is 0.5
```

Now open the folder in VS Code (`code .`). Install the Python and Jupyter extensions if
prompted. Open the file and click **Run Cell** above the first `# %%`. When asked for a kernel,
choose the `.venv` interpreter (Python 3.12) from the list. The interactive window opens with the
output.

Then do the hidden-state exercise at the bottom of the file: run all cells, change
`threshold = 0.5` to `0.9` in its cell *without running it*, and re-run only the last cell. It
still prints `0.5`. Now imagine that's a preprocessing step instead of a print. Fix it with
**Restart** then **Run All**: that's the habit to build.

### Step 7 — Register a Jupyter kernel for JupyterLab (4 min)

VS Code found `.venv` by itself. JupyterLab (and other front ends) needs a kernel spec:

```bash
uv run python -m ipykernel install --user --name ml-lab --display-name "Python (ml-lab)"
```

Expected: `Installed kernelspec ml-lab in /home/you/.local/share/jupyter/kernels/ml-lab` (macOS:
`~/Library/Jupyter/kernels/ml-lab`). Open the `kernel.json` in that folder: its `argv[0]` is your
project's `.venv/bin/python`. That one line is the whole kernel-mismatch story.

To use JupyterLab without adding it to the project's dependencies:

```bash
uv run --with jupyterlab jupyter lab
```

Pick **Python (ml-lab)** as the kernel. (`--with` adds a package for this one command only.)

### Step 8 — Dev container (5 min)

```bash
mkdir -p .devcontainer
# copy labs/week_01/ml_lab_template/.devcontainer/devcontainer.json from the course repo
```

If you have Docker or Podman running locally, run **Dev Containers: Reopen in Container** from
the VS Code command palette. The first build takes a few minutes; then the terminal prompt is inside
the container and `.venv` has been rebuilt from `uv.lock` by `postCreateCommand`. Run
`uv run pytest -q` there: same result, different machine. If you don't have a local container
runtime, you'll test it in Codespaces after Step 11.

### Step 9 — CI workflow (7 min)

Create `.github/workflows/ci.yml` from
[the template](../../../labs/week_01/ml_lab_template/.github/workflows/ci.yml):

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:

permissions:
  contents: read

concurrency:
  group: ci-${{ github.ref }}
  cancel-in-progress: true

jobs:
  lint-and-test:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v7

      - name: Install uv
        uses: astral-sh/setup-uv@v10.4.2
        with:
          enable-cache: true

      - name: Install Python and locked dependencies
        run: uv sync --locked

      - name: Lint
        run: uv run ruff check .

      - name: Test
        run: uv run pytest -q
```

Points worth noticing:

- There's no `actions/setup-python` step. `uv sync` reads `.python-version` and installs that
  Python itself, so the interpreter version is pinned in one place for laptop, container and CI.
- `--locked` fails the job if someone changed `pyproject.toml` without re-locking: the CI
  equivalent of "you forgot to commit `go.sum`".
- `enable-cache: true` caches uv's download cache between runs, so warm runs install in seconds.

Lint the workflow before you push. [actionlint](https://github.com/rhysd/actionlint) is a static
checker for GitHub Actions workflow files:

```bash
# one of: brew install actionlint  |  go install github.com/rhysd/actionlint/cmd/actionlint@latest
actionlint
```

Expected: no output and exit code 0.

### Step 10 — Journal folder (3 min)

```bash
mkdir -p journal
# copy labs/week_01/ml_lab_template/journal/TEMPLATE.md to journal/TEMPLATE.md
cp journal/TEMPLATE.md journal/day-001.md   # paste yesterday's notes in here
cp journal/TEMPLATE.md journal/day-002.md
```

The template has a **Feynman check** (explain it simply), retrieval questions for future you, and
a review schedule. Day 5 explains why each section is there.

### Step 11 — Push to GitHub and watch CI (5 min)

```bash
git add -A
git commit -m "Day 2: ml-lab workstation, dev container, CI, journal"
gh repo create ml-lab --private --source . --remote origin --push
gh run watch            # pick the CI run; it should go green in about a minute
```

Make it public later if you want it as a portfolio. Then try Codespaces: on the repository page,
**Code → Codespaces → Create codespace on main**. When it opens, run `uv run pytest -q` in its
terminal.

### Step 12 — Run the workstation check (5 min)

Copy [`labs/week_01/day_002_workstation.py`](../../../labs/week_01/day_002_workstation.py) into
`notebooks/` and run it in each of your environments (laptop, dev container, Codespace):

```bash
uv run python notebooks/day_002_workstation.py
```

Expected (on a Linux laptop with no GPU; your paths, CPU count and BLAS version will differ):

```text
python      : 3.12.3 (CPython)
executable  : /home/you/code/ml-lab/.venv/bin/python
virtualenv  : True  (sys.prefix=/home/you/code/ml-lab/.venv)
platform    : Linux x86_64, 16 logical CPUs
numpy       : 2.5.5
pandas      : 3.1.2
scikit-learn: 1.10.0
matplotlib  : 3.11.2
seaborn     : 0.13.2
ipykernel   : 7.4.0
pytest      : 9.2.0
numpy BLAS  : scipy-openblas 0.3.34.237.2
gpu         : no NVIDIA GPU detected (nvidia-smi not found) - fine for Months 1-3
```

**What just happened?** This is your "which Python is this?" checklist as code: interpreter path,
whether it's a venv, package versions, which BLAS NumPy was built against, and whether there's a
GPU. When an environment misbehaves later in the course, run this first. Commit it with
`git commit -am "Add workstation check" && git push`.

Your `ml-lab` should now match the layout in the
[template README](../../../labs/week_01/ml_lab_template/README.md).

## Reflect (15 min)

### Check your understanding

1. `pip install` on a colleague's machine fails with pages of C compiler errors for a package that
   installs fine for you. What's the most likely cause?
2. What's the difference between `pyproject.toml` and `uv.lock`, and which do you edit?
3. Your notebook raises `ModuleNotFoundError: No module named 'sklearn'` right after
   `uv add scikit-learn` succeeded in the terminal. What do you check first, and how do you fix it?
4. Give two concrete problems hidden state causes in notebooks, and say how percent-format scripts
   help.
5. Why does the CI workflow use `uv sync --locked` rather than `uv sync`?
6. What does a dev container pin that a virtual environment can't?

<details>
<summary>Answers</summary>

1. No pre-built **wheel** matches their platform (OS, CPU architecture or Python version), so the
   installer fell back to building from source.
2. `pyproject.toml` declares what you need (ranges); you edit it, usually via `uv add`.
   `uv.lock` records the exact resolved versions and hashes for every platform; uv generates it
   and you commit it.
3. Print `sys.executable` in the notebook. If it isn't `ml-lab/.venv/bin/python`, select the
   `.venv` interpreter as the kernel in VS Code, or register a kernel with
   `uv run python -m ipykernel install --user --name ml-lab` and pick it.
4. Outputs that came from code that's since been edited or deleted; variables that exist only
   because a deleted cell once ran; results that change on "Restart and Run All". Percent-format
   scripts always *can* run top to bottom as a script (and CI can do exactly that), and they diff
   and lint like normal code.
5. `--locked` fails if `uv.lock` is stale relative to `pyproject.toml`, so CI never silently
   resolves new versions; it tests exactly what's committed.
6. The OS, system libraries and C runtime, system tools, editor extensions and settings. A venv
   only isolates Python packages.

</details>

### Journal prompt

Write your first real entry in `ml-lab/journal/day-002.md` using the template. For the "infra
analogy" section: *"How is `uv.lock` + a dev container similar to a pinned container image digest,
and where does that analogy stop protecting me (hint: think about GPU drivers and data)?"*

### Study with NotebookLM

Add to your Week 1 notebook:

- this session file,
- the uv [Working on projects](https://docs.astral.sh/uv/guides/projects/) guide (as a web URL),
- [*Ten simple rules for writing and sharing computational analyses in Jupyter Notebooks*](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1007007) (as a web URL).

Prompts to run:

1. "Explain, using only the sources, how a Python wheel, a virtual environment, a lockfile and a
   dev container each contribute to reproducibility. Present it as a table with one row per layer."
2. "According to the Ten Simple Rules paper, what practices reduce hidden-state problems in
   notebooks? Which of them does a percent-format script give me for free?"
3. "Quiz me with 5 multiple-choice questions on uv commands and what each one changes on disk."

## Stretch goals (optional)

- Add `uv run ruff format --check .` to CI and fix whatever it reports with `uv run ruff format .`.
- Add a second job to `ci.yml` that runs `notebooks/day_002_hello.py` as a script, so any notebook
  that can't run top to bottom fails CI. (The course repo's dev dependencies include `nbmake`,
  which does the same for `.ipynb` files.)
- Run `uv lock --upgrade-package pandas` and inspect the `uv.lock` diff. How would you review a
  dependency bump like this in a pull request (PR)?

## Further reading

- Astral, [uv documentation](https://docs.astral.sh/uv/), especially [Working on projects](https://docs.astral.sh/uv/guides/projects/) and [Using uv in GitHub Actions](https://docs.astral.sh/uv/guides/integration/github/).
- Astral, [Using uv with Jupyter](https://docs.astral.sh/uv/guides/integration/jupyter/). Kernels, `--with jupyter`, and VS Code.
- Visual Studio Code, [Python Interactive window and Jupyter code cells](https://code.visualstudio.com/docs/python/jupyter-support-py). Percent-format cells in VS Code.
- GitHub Docs, [Introduction to dev containers](https://docs.github.com/en/codespaces/setting-up-your-project-for-codespaces/adding-a-dev-container-configuration/introduction-to-dev-containers), and the [Development Containers specification](https://containers.dev/).
- A. Rule et al., [*Ten simple rules for writing and sharing computational analyses in Jupyter Notebooks*](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1007007) (PLOS Computational Biology, 2019).

## New terms

BLAS (Basic Linear Algebra Subprograms), wheel, CUDA (Compute Unified Device Architecture), virtual environment, uv, lockfile, Jupyter, kernel, kernel spec, hidden state, percent format, dev container, GitHub Codespaces, ruff, pytest
