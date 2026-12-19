# %% [markdown]
# # Day 2 — Hello, ML workstation
#
# A percent-format notebook: a plain Python file where `# %%` starts a cell.
# Run it as a script (`uv run python notebooks/day_002_hello.py`) or cell by cell in VS Code
# ("Run Cell" above each marker, or Shift+Enter) using the `ml-lab` kernel.

# %%
import sys

import numpy as np
import pandas as pd

print(f"Python {sys.version.split()[0]} at {sys.executable}")
print(f"numpy {np.__version__}, pandas {pd.__version__}")

# %%
rng = np.random.default_rng(42)
runs = pd.DataFrame(
    {
        "runner_os": rng.choice(["ubuntu", "windows", "macos"], size=1_000, p=[0.75, 0.15, 0.10]),
        "failed": rng.random(1_000) < 0.2,
    }
)
print(runs.groupby("runner_os")["failed"].mean().round(3))

# %% [markdown]
# Now try the hidden-state trap: run the next cell, then edit `threshold` and re-run *only*
# the last cell. The printed result is stale until you re-run this one.

# %%
threshold = 0.5

# %%
print(f"threshold is {threshold}")
