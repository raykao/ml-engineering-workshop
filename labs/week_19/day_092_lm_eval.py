# %% [markdown]
# # Day 92 — Running lm-evaluation-harness
#
#     uv run python labs/week_19/day_092_lm_eval.py      # run from the repository root
#
# 1. Run a standard task (`arc_easy`) through the harness's Python API, with `limit`, and check
#    it reproduces Day 91's hand-written scorer number for number.
# 2. Register our own task (YAML in `lm_eval_tasks/issue_triage/`) and run it two ways —
#    multiple-choice log-likelihood and free generation — on the base model and the Day 84
#    LoRA adapter, then compare with Day 84's own evaluation.
# 3. Read the per-sample log: what the model generated, what the filter extracted.
#
# About 3–5 minutes on our shared reference host.
# The equivalent CLI commands are printed at the end.

# %%
import json
import time
from pathlib import Path

import lm_eval
from lm_eval.tasks import TaskManager

from labs.week_17.dataprep import SYSTEM_PROMPT
from labs.week_17.finetune import ensure_adapter
from labs.week_17.triage import set_threads
from labs.week_19.inspect_triage import export_eval_split

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(parents=True, exist_ok=True)
TASK_DIR = HERE / "lm_eval_tasks"
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
set_threads()

# %% [markdown]
# ## 1. A standard task, with `limit`
#
# `limit=150` takes the first 150 test documents — the same 150 Day 91 scored by hand. Without
# a chat template, `arc_easy` prompts "Question: ...\nAnswer:" and compares the log-likelihood
# of each choice: exactly our `continuation_logprobs`. The numbers should match to the digit.

# %%
t0 = time.time()
arc = lm_eval.simple_evaluate(
    model="hf",
    model_args=f"pretrained={MODEL},dtype=float32",
    tasks=["arc_easy"],
    limit=150,
    batch_size=8,
    device="cpu",
)
r = arc["results"]["arc_easy"]
print(f"lm-eval arc_easy (limit 150): acc={r['acc,none']:.4f} ± {r['acc_stderr,none']:.4f}  "
      f"acc_norm={r['acc_norm,none']:.4f} ± {r['acc_norm_stderr,none']:.4f}  ({time.time() - t0:.0f}s)")
day91 = OUT / "day091.json"
if day91.exists():
    ours = json.loads(day91.read_text())["arc_easy"]["135M"]
    print(f"Day 91 hand-written scorer:   acc={ours['acc']:.4f}           acc_norm={ours['acc_norm']:.4f}")
else:
    print("(run day_091_eval_landscape.py first to compare with the hand-written scorer)")

# %% [markdown]
# ## 2. A custom task: issue triage
#
# The YAML files read `labs/week_19/output/issue_triage_eval.jsonl` (relative to where you run
# the harness). Export the decontaminated eval split there, then point a `TaskManager` at our
# task folder. `apply_chat_template=True` plus `system_instruction` makes the harness build
# exactly the prompt our own `build_prompts` builds, so the two evaluations are comparable.

# %%
eval_path = export_eval_split()
n_eval = len(eval_path.read_text().splitlines())
print(f"exported {n_eval} eval issues -> {eval_path.relative_to(HERE.parent.parent)}")

tm = TaskManager(include_path=str(TASK_DIR))
print("custom tasks registered:", sorted(t for t in tm.all_tasks if t.startswith("issue_triage")))

adapter = ensure_adapter()
CANDIDATES = {
    "base": f"pretrained={MODEL},dtype=float32",
    "triage-v1 (LoRA)": f"pretrained={MODEL},dtype=float32,peft={adapter}",
}
triage = {}
for name, model_args in CANDIDATES.items():
    t0 = time.time()
    res = lm_eval.simple_evaluate(
        model="hf",
        model_args=model_args,
        tasks=["issue_triage_mc", "issue_triage_gen"],
        task_manager=tm,
        apply_chat_template=True,
        system_instruction=SYSTEM_PROMPT,
        batch_size=8,
        device="cpu",
        log_samples=True,
    )
    mc = res["results"]["issue_triage_mc"]
    gen = res["results"]["issue_triage_gen"]
    triage[name] = {
        "mc_acc": mc["acc,none"], "mc_se": mc["acc_stderr,none"],
        "gen_em": gen["exact_match,first_word"], "gen_se": gen["exact_match_stderr,first_word"],
        "samples": res["samples"]["issue_triage_gen"],
    }
    print(f"{name:17s} mc acc={mc['acc,none']:.4f} ± {mc['acc_stderr,none']:.4f}   "
          f"gen exact_match={gen['exact_match,first_word']:.4f} ± "
          f"{gen['exact_match_stderr,first_word']:.4f}   ({time.time() - t0:.0f}s)")

print("Day 84's own evaluation of the same model on the same 149 issues: base 0.376 (rank), "
      "triage-v1 0.765 (generation)")

# %% [markdown]
# ## 3. Read the samples
#
# `log_samples=True` keeps, per document, the raw response and the filtered one. Reading them
# is how you catch a filter bug (a regex that extracts the wrong word scores a correct model
# as wrong) — always look before you trust an aggregate.

# %%
for name, t in triage.items():
    samples = t["samples"]
    invalid = sum(s["filtered_resps"][0] == "invalid" for s in samples)
    print(f"\n{name}: {invalid}/{len(samples)} generations had no label word")
    for s in samples[:3]:
        print(f"  target={s['target']:9s} raw={s['resps'][0][0]!r:22s} -> {s['filtered_resps'][0]!r}")

# %%
summary = {
    "arc_easy_limit150": {k: r[k] for k in ("acc,none", "acc_stderr,none", "acc_norm,none", "acc_norm_stderr,none")},
    "triage": {n: {k: v for k, v in t.items() if k != "samples"} for n, t in triage.items()},
    "lm_eval_version": lm_eval.__version__,
}
(OUT / "day092.json").write_text(json.dumps(summary, indent=2))

print("\nCLI equivalents (run from the repository root):")
print(f"  lm-eval run --model hf --model_args pretrained={MODEL},dtype=float32 "
      "--tasks arc_easy --limit 150 --device cpu --batch_size 8")
print("  lm-eval validate --tasks issue_triage_mc,issue_triage_gen --include_path labs/week_19/lm_eval_tasks")
print(f"  lm-eval run --model hf --model_args pretrained={MODEL},peft=<adapter dir> "
      "--include_path labs/week_19/lm_eval_tasks --tasks issue_triage_mc,issue_triage_gen "
      "--apply_chat_template --system_instruction \"<SYSTEM_PROMPT>\" --log_samples "
      "--output_path labs/week_19/output/lmeval")
