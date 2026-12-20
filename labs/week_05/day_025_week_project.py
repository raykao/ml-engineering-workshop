# %% [markdown]
# # Week 5 project (Day 25) — the bug-hunt challenge
#
# Each case below is a training run with a hidden bug. Diagnose it using only the tools from
# Day 25, write your verdict in your journal, then reveal the answer.
#
#     uv run python labs/week_05/day_025_week_project.py --case 3
#     uv run python labs/week_05/day_025_week_project.py --case 3 --reveal

# %%
import argparse

import numpy as np

from labs.week_05.debug_tools import diagnose, overfits, run_experiment
from labs.week_05.tabular import make_tabular_data

CASES = {1: "lr_too_high", 2: "double_sigmoid", 3: "no_zero_grad", 4: "misaligned_labels",
         5: "detached_hidden", 6: "lr_too_low", 7: "none"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=int, choices=sorted(CASES), required=True)
    parser.add_argument("--reveal", action="store_true")
    args = parser.parse_args()

    result = run_experiment(CASES[args.case], make_tabular_data(engineered=False))
    losses = np.array(result["losses"])
    picks = np.linspace(0, len(losses) - 1, 8).astype(int)
    print(f"case {args.case}: loss at selected steps")
    for i in picks:
        print(f"  step {i:>3}: {losses[i]:.4g}")
    if result["val_auc"] is not None:
        print(f"  validation ROC-AUC after training: {result['val_auc']:.3f}")
    print(f"automatic reading: {diagnose(list(losses))}; overfits one batch: {overfits(list(losses))}")
    if args.reveal:
        print(f"\nThe hidden bug was: {CASES[args.case]}")


if __name__ == "__main__":
    main()
