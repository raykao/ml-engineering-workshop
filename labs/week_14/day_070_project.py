# %% [markdown]
# # Day 70 — Week project: track the tiny GPT in MLflow and package it for the Hugging Face Hub
#
# Reference solution for the Day 70 project:
#
#     uv run python labs/week_14/day_070_project.py                 # sweep + release run + Hub folder
#     uv run python labs/week_14/day_070_project.py --steps 500     # a longer sweep
#     HF_TOKEN=hf_... uv run python labs/week_14/day_070_project.py --skip-sweep \
#         --push your-username/tiny-shakespeare-gpt                 # actually upload (needs a token)
#
# 1. A small learning-rate sweep, one MLflow run per setting, with loss curves logged per step.
# 2. A "release" run for the Day 67 checkpoint: params, metrics, loss curve, samples, weights.
# 3. A Hub-ready folder (config.json, model.safetensors, vocab.json, training.json, README.md)
#    whose model card is generated from the training metadata, then reloaded and checked.
# 4. The upload itself, which only runs with --push and an HF_TOKEN.

# %%
import argparse
import json
import math
import os
import shutil
from dataclasses import asdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import torch
from huggingface_hub import ModelCard
from safetensors import safe_open

from labs.week_04.tracking import configure_tracking, get_or_create_experiment
from labs.week_14.gpt import GPT, GPTConfig, load_checkpoint
from labs.week_14.hub import build_model_card, push_folder
from labs.week_14.train import (
    CHECKPOINT_DIR,
    OUTPUT_DIR,
    TrainConfig,
    load_char_data,
    load_vocab,
    train,
    train_or_load,
)

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=150, help="training steps per sweep run")
parser.add_argument("--skip-sweep", action="store_true")
parser.add_argument("--push", metavar="REPO_ID", help="upload to this Hub repo (needs HF_TOKEN)")
args = parser.parse_args()

OUTPUT_DIR.mkdir(exist_ok=True)
EXPERIMENT = "tiny-gpt"
HUB_DIR = OUTPUT_DIR / "hub" / "tiny-shakespeare-gpt"
REPO_ID = args.push or "your-username/tiny-shakespeare-gpt"

# %% [markdown]
# ## Step 1 — Point MLflow at a local SQLite store (or $MLFLOW_TRACKING_URI)

# %%
uri = configure_tracking(OUTPUT_DIR / "mlflow.db")
exp_id = get_or_create_experiment(EXPERIMENT, artifact_dir=OUTPUT_DIR / "mlartifacts")
print(f"tracking URI: {uri}\nexperiment: {EXPERIMENT} (id {exp_id})")


def log_configs(model_cfg: GPTConfig, train_cfg: TrainConfig) -> None:
    mlflow.log_params({f"model.{k}": v for k, v in asdict(model_cfg).items()})
    mlflow.log_params({f"train.{k}": v for k, v in asdict(train_cfg).items()})


# %% [markdown]
# ## Step 2 — A small learning-rate sweep, one run each
#
# The `on_eval` callback logs train/val loss at every evaluation, with the step number, so the
# MLflow UI can draw the curves and compare runs.

# %%
if not args.skip_sweep:
    data = load_char_data()
    for lr in (1e-3, 3e-3, 1e-2):
        torch.manual_seed(1337)
        model_cfg = GPTConfig(vocab_size=data.vocab.size)
        train_cfg = TrainConfig(max_steps=args.steps, batch_size=16, lr=lr, min_lr=lr / 10,
                                warmup_steps=min(100, args.steps // 5),
                                eval_interval=max(1, args.steps // 5), eval_batches=5)
        model = GPT(model_cfg)
        with mlflow.start_run(run_name=f"sweep-lr{lr:g}"):
            mlflow.set_tags({"stage": "sweep", "week": "14"})
            log_configs(model_cfg, train_cfg)
            mlflow.log_param("n_params", model.num_params(non_embedding=False))

            def on_eval(step: int, tr: float, va: float) -> None:
                mlflow.log_metrics({"train_loss": tr, "val_loss": va}, step=step)

            hist = train(model, data, train_cfg, on_eval=on_eval)
            mlflow.log_metrics({"final_val_loss": hist.eval_val[-1],
                                "train_seconds": hist.seconds})
        print(f"sweep lr={lr:<6g} {args.steps} steps: val {hist.eval_val[-1]:.3f} "
              f"({hist.seconds:.0f}s)")

# %% [markdown]
# ## Step 3 — A release run for the Day 67 checkpoint
#
# We log the checkpoint folder itself (safetensors + JSON) as artifacts. `mlflow.pytorch.log_model`
# is the alternative; its default format pickles the whole module, and its `pt2` format
# (`torch.export`) needs a TensorSpec signature and specialises shapes to the input example unless
# you declare dynamic dimensions, so for a hand-written model the plain folder is simpler.

# %%
model, vocab = train_or_load(CHECKPOINT_DIR)
meta = json.loads((CHECKPOINT_DIR / "training.json").read_text())
history_path = OUTPUT_DIR / "day067_history.json"
gen = torch.Generator().manual_seed(0)
prompt = torch.tensor([vocab.encode("ROMEO:\n")])
sample = vocab.decode(model.generate(prompt, 300, temperature=0.8, generator=gen)[0].tolist())

with mlflow.start_run(run_name="release-day67") as run:
    mlflow.set_tags({"stage": "release", "week": "14", "checkpoint": "day67"})
    log_configs(model.cfg, TrainConfig(**meta["train_config"]))
    mlflow.log_params({"n_params": model.num_params(non_embedding=False),
                       "tokens_seen": meta["tokens_seen"]})
    if history_path.exists():
        h = json.loads(history_path.read_text())
        for s, tr, va in zip(h["eval_steps"], h["eval_train"], h["eval_val"], strict=True):
            mlflow.log_metrics({"train_loss": tr, "val_loss": va}, step=s)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(h["steps"], h["train_loss"], alpha=0.3, label="batch loss")
        ax.plot(h["eval_steps"], h["eval_val"], "o-", label="val loss")
        ax.set(xlabel="step", ylabel="cross-entropy (nats/char)", title="Day 67 tiny GPT")
        ax.legend()
        mlflow.log_figure(fig, "loss_curve.png")
        plt.close(fig)
    mlflow.log_metrics({"final_train_loss": meta["final_train_loss"],
                        "final_val_loss": meta["final_val_loss"],
                        "val_perplexity": math.exp(meta["final_val_loss"]),
                        "train_seconds": meta["train_seconds"]})
    mlflow.log_text(sample, "samples/romeo_t0.8.txt")
    mlflow.log_artifacts(str(CHECKPOINT_DIR), artifact_path="tiny_gpt")
    release_run_id = run.info.run_id

artifacts = [a.path for a in mlflow.MlflowClient().list_artifacts(release_run_id, "tiny_gpt")]
print(f"\nrelease run {release_run_id[:8]}: artifacts tiny_gpt/ -> {artifacts}")

# %% [markdown]
# ## Step 4 — Compare runs with the search API (the same data the UI shows)

# %%
runs = mlflow.search_runs(experiment_ids=[exp_id], order_by=["metrics.final_val_loss ASC"])
cols = ["tags.mlflow.runName", "tags.stage", "params.train.lr", "params.train.max_steps",
        "metrics.final_val_loss"]
print("\n" + runs[cols].head(8).to_string(index=False))
print(f"\nBrowse: uv run mlflow ui --backend-store-uri {uri} --port 18400")

# %% [markdown]
# ## Step 5 — Build the Hub folder, generate the model card, verify it reloads

# %%
shutil.rmtree(HUB_DIR, ignore_errors=True)
shutil.copytree(CHECKPOINT_DIR, HUB_DIR)
card = build_model_card(HUB_DIR, REPO_ID)

reloaded_card = ModelCard.load(HUB_DIR / "README.md")
print(f"\nmodel card metadata: {reloaded_card.data.to_dict()}")

with safe_open(HUB_DIR / "model.safetensors", framework="pt") as f:
    keys = list(f.keys())
print(f"safetensors: {len(keys)} tensors, e.g. {keys[:3]}; lm_head.weight stored: "
      f"{'lm_head.weight' in keys}")

reloaded = load_checkpoint(HUB_DIR)
x = torch.tensor([vocab.encode("To be, or not to be")])
with torch.no_grad():
    same = torch.equal(model(x)[0], reloaded(x)[0])
assert same and load_vocab(HUB_DIR).chars == vocab.chars
print(f"reloaded model gives identical logits: {same}")
for p in sorted(HUB_DIR.iterdir()):
    print(f"  {p.name:<18} {p.stat().st_size:>9,} bytes")

# %% [markdown]
# ## Step 6 — Upload (only with --push and a token)

# %%
if args.push and os.environ.get("HF_TOKEN"):
    print(f"\nuploaded: {push_folder(HUB_DIR, args.push, private=True)}")
else:
    print("\nUpload NOT executed (needs --push REPO_ID and HF_TOKEN). To publish:\n"
          f"  HF_TOKEN=hf_... uv run python labs/week_14/day_070_project.py --skip-sweep "
          f"--push {REPO_ID}")
