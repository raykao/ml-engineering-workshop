# %% [markdown]
# # Day 19 — Simulate the ML CI pipeline locally
#
# Runs the same commands as `workflows/ml-ci.yml`, in the same order, so you can watch each
# gate pass and fail before you push anything:
#
# 1. data validation on good data (pass) and on corrupted data (fail)
# 2. train -> evaluate -> eval gate with the committed config (pass)
# 3. the same with a "one zero too many" config change (gate fails, exit code 1)

# %%
import json
import os
import subprocess
import sys
from pathlib import Path

from labs.common.data import load_ci_runs

HERE = Path(__file__).resolve().parent
OUT = HERE / "output" / "ci-local"
OUT.mkdir(parents=True, exist_ok=True)
BASELINE = HERE / "ci" / "baseline_metrics.json"
SUMMARY = OUT / "step_summary.md"
SUMMARY.write_text("")  # stands in for $GITHUB_STEP_SUMMARY


def step(name: str, *args: str) -> int:
    """Run `python -m labs.week_04.ci.<name> ...` like a workflow step; return its exit code."""
    cmd = [sys.executable, "-m", f"labs.week_04.ci.{name}", *args]
    env = {**os.environ, "GITHUB_STEP_SUMMARY": str(SUMMARY)}
    env.pop("MLFLOW_TRACKING_URI", None)  # PR CI does not log to a tracking server
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    print(f"$ python -m labs.week_04.ci.{name} {' '.join(args)}".replace(str(HERE.parent.parent) + "/", ""))
    print(result.stdout.strip() or result.stderr.strip()[-500:])
    print(f"-> exit code {result.returncode}\n")
    return result.returncode


# %% [markdown]
# ## 1. Data validation: good data, then data with three realistic bugs

# %%
assert step("validate_data") == 0

bad = load_ci_runs().copy()
bad.loc[:9, "hour_of_day"] = 24                      # an off-by-one in an upstream export
bad.loc[:499, "lines_added"] = None                  # a join that silently lost a column's values
bad.loc[:4, "runner_os"] = "Ubuntu-22.04"            # a new label nobody told the model about
bad_csv = OUT / "corrupted_ci_runs.csv"
bad.to_csv(bad_csv, index=False)
assert step("validate_data", "--csv", str(bad_csv)) == 1

# %% [markdown]
# ## 2. A pull request that keeps quality: the gate passes

# %%
good_dir = OUT / "pr-good"
step("train", "--out-dir", str(good_dir))
step("evaluate", "--model-dir", str(good_dir))
code_good = step("check_gate", "--candidate", str(good_dir / "metrics.json"),
                 "--baseline", str(BASELINE), "--report", str(good_dir / "gate.md"))
assert code_good == 0

# %% [markdown]
# ## 3. A pull request that "just tweaks a hyperparameter": alpha 100 -> 100000

# %%
bad_cfg = OUT / "train_config_regression.json"
bad_cfg.write_text(json.dumps({"model": "logreg", "params": {"alpha": 100000.0}, "seed": 42}))
bad_dir = OUT / "pr-regression"
step("train", "--config", str(bad_cfg), "--out-dir", str(bad_dir))
step("evaluate", "--model-dir", str(bad_dir))
code_bad = step("check_gate", "--candidate", str(bad_dir / "metrics.json"),
                "--baseline", str(BASELINE), "--report", str(bad_dir / "gate.md"))
assert code_bad == 1

# %% [markdown]
# ## 4. What the job summary page would show

# %%
print(SUMMARY.read_text())
print(f"gate exit codes: good PR = {code_good}, regression PR = {code_bad}")
