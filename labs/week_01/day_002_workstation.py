# %% [markdown]
# # Day 2 — Workstation check ("ML doctor")
#
# Reference solution for Day 2. It answers the questions you will ask yourself every time an ML
# environment misbehaves: *which* Python is running, is it the project's virtual environment,
# which versions of the native-heavy packages are installed, and is there a GPU?
#
#     uv run python labs/week_01/day_002_workstation.py
#
# Copy it into your `ml-lab` repo as `notebooks/day_002_workstation.py` and run it there too.

# %%
from __future__ import annotations

import importlib.metadata as md
import os
import platform
import shutil
import subprocess
import sys

PACKAGES = ["numpy", "pandas", "scikit-learn", "matplotlib", "seaborn", "ipykernel", "pytest"]


def in_virtualenv() -> bool:
    """True when the running interpreter belongs to a virtual environment (such as uv's .venv)."""
    return sys.prefix != sys.base_prefix


def package_versions(names: list[str]) -> dict[str, str | None]:
    """Installed version of each distribution, or None when it is missing."""
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    return versions


def gpu_status() -> str:
    """Describe the NVIDIA GPU if `nvidia-smi` is available, without needing PyTorch."""
    if shutil.which("nvidia-smi") is None:
        return "no NVIDIA GPU detected (nvidia-smi not found) - fine for Months 1-3"
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() or "nvidia-smi found but returned no GPUs"


# %% [markdown]
# ## 1. Which Python is this?

# %%
print(f"python      : {platform.python_version()} ({platform.python_implementation()})")
print(f"executable  : {sys.executable}")
print(f"virtualenv  : {in_virtualenv()}  (sys.prefix={sys.prefix})")
print(f"platform    : {platform.system()} {platform.machine()}, {os.cpu_count()} logical CPUs")

# %% [markdown]
# ## 2. Which versions of the scientific stack?

# %%
for name, version in package_versions(PACKAGES).items():
    print(f"{name:<12}: {version or 'NOT INSTALLED'}")

# %% [markdown]
# ## 3. Which native math library is NumPy using?
#
# NumPy wheels ship a compiled BLAS (Basic Linear Algebra Subprograms) library. This is the
# "native dependency" that makes ML environments harder than typical Python environments.

# %%
import numpy as np

blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
print(f"numpy BLAS  : {blas.get('name')} {blas.get('version', '')}".rstrip())

# %% [markdown]
# ## 4. Is there a GPU?

# %%
print(f"gpu         : {gpu_status()}")
