# %% [markdown]
# # Day 69 — Scaling laws, compute budgets, data quality and mixture
#
# Reference solution for the Day 69 lab:
#
#     uv run python labs/week_14/day_069_scaling.py
#
# 1. C ≈ 6·N·D checked against published training runs.
# 2. Chinchilla-optimal model sizes for a range of budgets, and what they cost in GPU-hours.
# 3. Our own tiny GPT on the same axes.
# 4. A miniature iso-FLOP experiment: six model sizes, one compute budget.
# 5. Data quality and mixture, with byte-level bigram models (cheap enough to run many times).
#
# Takes about 3-10 minutes, almost all of it step 4 (the smallest model takes 5,780 tiny steps).

# %%
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from labs.week_13.bigram import bigram_counts, counts_to_probs, mean_nll
from labs.week_13.corpus import load_tiny_shakespeare
from labs.week_14.gpt import GPT, GPTConfig
from labs.week_14.scaling import (
    PFLOP_DAY,
    REFERENCE_RUNS,
    chinchilla_loss,
    chinchilla_optimal,
    gpu_hours,
    parametric_optimum,
    training_flops,
)
from labs.week_14.train import OUTPUT_DIR, TrainConfig, load_char_data, train

OUTPUT_DIR.mkdir(exist_ok=True)
REPO = Path(__file__).resolve().parents[2]

# %% [markdown]
# ## Step 1 — C = 6ND against published runs

# %%
print(f"{'run':16} {'params':>8} {'tokens':>8} {'tok/param':>9} {'6ND FLOPs':>10} {'reported':>9}")
for r in REFERENCE_RUNS:
    rep = f"{r.reported_flops:.2e}" if r.reported_flops else "-"
    print(f"{r.name:16} {r.params / 1e9:7.0f}B {r.tokens / 1e12:7.2f}T {r.tokens_per_param:9.0f} "
          f"{r.flops:10.2e} {rep:>9}")

# %% [markdown]
# ## Step 2 — Compute-optimal sizes, and what they cost

# %%
H100_BF16_DENSE = 989e12  # FLOP/s, NVIDIA H100 SXM spec sheet (dense, no sparsity)
MFU = 0.40
print(f"\n{'budget C':>9} {'N (20 tok/p)':>13} {'D':>9} {'N (fit)':>9} {'D (fit)':>9} "
      f"{'pred. loss':>10} {'H100-hours @40% MFU':>20}")
for c in [1e19, 1e21, 1e23, 5.76e23, 1e25]:
    n, d = chinchilla_optimal(c)
    n_fit, d_fit = parametric_optimum(c)
    print(f"{c:9.2e} {n / 1e9:12.2f}B {d / 1e12:8.3f}T {n_fit / 1e9:8.2f}B {d_fit / 1e12:8.3f}T "
          f"{chinchilla_loss(n, d):10.3f} {gpu_hours(c, H100_BF16_DENSE, MFU):20,.0f}")
print(f"1 petaFLOP/s-day = {PFLOP_DAY:.2e} FLOPs; Chinchilla's run = "
      f"{training_flops(70e9, 1.4e12) / PFLOP_DAY:,.0f} PF-days")

# %% [markdown]
# ## Step 3 — Our tiny GPT on the same axes

# %%
data = load_char_data()
cfg, tcfg = GPTConfig(vocab_size=data.vocab.size), TrainConfig()
n_ours = GPT(cfg).num_params(non_embedding=False)
d_ours = tcfg.max_steps * tcfg.batch_size * cfg.block_size
c_ours = training_flops(n_ours, d_ours)
n_opt, d_opt = chinchilla_optimal(c_ours)
print(f"\ntiny GPT: N={n_ours:,}  D={d_ours:,}  tokens/param={d_ours / n_ours:.1f}  "
      f"C=6ND={c_ours:.2e} FLOPs")
print(f"Chinchilla rule for that C: N≈{n_opt:,.0f}, D≈{d_opt:,.0f}")
print(f"6ND ignores attention's own FLOPs: per token ≈ 6·n_layer·T·d = "
      f"{6 * cfg.n_layer * cfg.block_size * cfg.d_model:,} vs 6N = {6 * n_ours:,}")

# %% [markdown]
# ## Step 4 — A miniature iso-FLOP experiment
#
# Fix the compute budget C. Bigger models get fewer tokens. Which size wins?

# %%
BUDGET = 6e11  # FLOPs; about 1/25 of the Day 67 run
sizes = [(1, 32), (1, 48), (2, 64), (2, 96), (4, 128), (6, 192)]  # (n_layer, d_model)
results = []
for n_layer, d_model in sizes:
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=data.vocab.size, n_layer=n_layer, n_head=4, d_model=d_model))
    n = model.num_params(non_embedding=False)
    tokens = BUDGET / (6 * n)
    steps = max(20, round(tokens / (16 * cfg.block_size)))
    run_cfg = TrainConfig(max_steps=steps, batch_size=16, eval_interval=steps, eval_batches=20,
                          warmup_steps=min(100, steps // 10))
    hist = train(model, data, run_cfg)
    results.append({"n_layer": n_layer, "d_model": d_model, "params": n, "steps": steps,
                    "tokens": steps * 16 * cfg.block_size, "val": hist.eval_val[-1],
                    "seconds": round(hist.seconds, 1)})
    r = results[-1]
    print(f"L={n_layer} d={d_model:3d}  N={n:>9,}  steps={steps:5d}  tokens={r['tokens']:>9,}  "
          f"tok/param={r['tokens'] / n:6.1f}  val={r['val']:.3f}  ({r['seconds']}s)")
best = min(results, key=lambda r: r["val"])
print(f"best at this budget: L={best['n_layer']} d={best['d_model']} "
      f"({best['tokens'] / best['params']:.1f} tokens/param)")
(OUTPUT_DIR / "day069_isoflop.json").write_text(json.dumps(results, indent=2) + "\n")

fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogx([r["params"] for r in results], [r["val"] for r in results], "o-")
ax.set(xlabel="parameters (log scale)", ylabel="validation loss",
       title=f"Iso-FLOP: every point used C = {BUDGET:.1e} FLOPs")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "day069_isoflop.png", dpi=120)

# %% [markdown]
# ## Step 5 — Data quality and mixture (byte-level bigrams)

# %%
def to_bytes(text: str) -> torch.Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)


def bits_per_byte(train_ids: torch.Tensor, val_ids: torch.Tensor) -> float:
    probs = counts_to_probs(bigram_counts(train_ids, 256), smoothing=0.1)
    return mean_nll(probs, val_ids) / math.log(2)


shakespeare = load_tiny_shakespeare()
sh_train, sh_val = to_bytes(shakespeare[:1_000_000]), to_bytes(shakespeare[1_000_000:])
files = sorted({p for p in (REPO / "labs").glob("week_0[1-4]/**/*.py")} | set((REPO / "labs" / "common").glob("*.py")))
code_files = [p.read_text() for p in files]
cut = int(len(code_files) * 0.8)
code_train, code_val = to_bytes("\n".join(code_files[:cut])), to_bytes("\n".join(code_files[cut:]))
print(f"\ncode corpus: {len(files)} Python files from labs/ -> train {len(code_train):,} bytes, "
      f"val {len(code_val):,} bytes")

# Quality: same token budget, increasing fraction of random-byte noise in the training data.
gen = torch.Generator().manual_seed(0)
budget = 150_000
print("noise in training data -> bits/byte on clean Shakespeare val")
for noise in [0.0, 0.1, 0.3, 0.5]:
    ids = sh_train[:budget].clone()
    mask = torch.rand(budget, generator=gen) < noise
    ids[mask] = torch.randint(32, 127, (int(mask.sum()),), generator=gen)
    print(f"  {noise:4.0%} noise: {bits_per_byte(ids, sh_val):.3f}")

# Mixture: fixed budget of training bytes, varying share of code.
print("code share of training mix -> bits/byte on Shakespeare val | on code val")
mix_rows = []
for share in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
    n_code = int(budget * share)
    ids = torch.cat([sh_train[: budget - n_code], code_train[:n_code]])
    row = (share, bits_per_byte(ids, sh_val), bits_per_byte(ids, code_val))
    mix_rows.append(row)
    print(f"  {share:4.0%} code: {row[1]:.3f} | {row[2]:.3f}")
