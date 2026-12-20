"""LoRA supervised fine-tuning (SFT) of SmolLM2-135M-Instruct for issue triage with TRL + PEFT.

``train_adapter`` is the Day 84 recipe in one function. ``ensure_adapter`` trains once and caches
the adapter under labs/week_17/output/adapters/<name>, so later labs (Weeks 18-20) can reuse it
without paying for training again.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from labs.week_17.dataprep import (
    exact_dedup,
    issue_text,
    load_clean_splits,
    near_dedup,
    to_prompt_completion,
)
from labs.week_17.triage import BASE_MODEL, OUT, set_threads

ADAPTERS = OUT / "adapters"
ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class FinetuneConfig:
    base_model: str = BASE_MODEL
    fmt: str = "label"                 # "label" (one word) or "json" ({"label", "priority"})
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0          # 0.05 is common on GPU; dropout is slow on CPU and runs are short
    target_modules: list[str] = field(default_factory=lambda: list(ALL_LINEAR))
    layers_to_transform: list[int] | None = None   # None = every layer
    learning_rate: float = 1e-3
    max_steps: int = 30
    batch_size: int = 8
    max_length: int = 160
    warmup_steps: int = 4
    seed: int = 42
    n_train: int | None = 320          # subsample the deduplicated train split (CPU budget)
    report_to: str = "none"            # "mlflow" streams Trainer logs to the active MLflow run (Day 85)


def clean_train(df: pd.DataFrame) -> pd.DataFrame:
    """Day 81 hygiene: exact + near-duplicate removal on the training split."""
    df = df.assign(text=df.apply(issue_text, axis=1))
    df, _ = exact_dedup(df)
    df, _ = near_dedup(df, threshold=0.7)
    return df.reset_index(drop=True)


def build_dataset(df: pd.DataFrame, fmt: str = "label"):
    from datasets import Dataset

    return Dataset.from_list([to_prompt_completion(r, fmt) for r in df.to_dict(orient="records")])


def train_adapter(train_df: pd.DataFrame, out_dir: str | Path, cfg: FinetuneConfig | None = None,
                  callbacks: list | None = None) -> dict:
    """Fine-tune a LoRA adapter on ``train_df`` and save it (adapter weights + tokenizer) to out_dir.

    Returns a summary dict with the config, the loss history and the wall-clock time.
    """
    import datasets
    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    datasets.disable_progress_bars()
    cfg = cfg or FinetuneConfig()
    set_threads()
    out_dir = Path(out_dir)
    if cfg.n_train is not None and len(train_df) > cfg.n_train:
        train_df = train_df.sample(n=cfg.n_train, random_state=cfg.seed)
    dataset = build_dataset(train_df, cfg.fmt)

    peft_config = LoraConfig(
        r=cfg.r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules, layers_to_transform=cfg.layers_to_transform,
        task_type="CAUSAL_LM",
    )
    args = SFTConfig(
        output_dir=str(out_dir / "trainer"),
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=cfg.warmup_steps,
        max_length=cfg.max_length,
        completion_only_loss=True,      # loss on the assistant's answer only (the default for
                                        # prompt-completion data; explicit for clarity)
        logging_steps=5,
        save_strategy="no",
        report_to=cfg.report_to,
        seed=cfg.seed,
        use_cpu=True,
        bf16=False,                     # TRL defaults to bf16=True (right for GPUs, slow on CPU)
        activation_checkpointing=False,  # TRL defaults to True: saves memory, costs ~20% more compute
        dataloader_num_workers=0,
        disable_tqdm=True,
    )
    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    # Load explicitly in float32: the checkpoint is bfloat16, and bfloat16 matmuls are very slow
    # on CPUs without native support (most laptops). On a GPU you would use bfloat16 instead.
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=torch.float32)
    trainer = SFTTrainer(model=model, args=args, train_dataset=dataset,
                         processing_class=tok, peft_config=peft_config, callbacks=callbacks)
    trainable, total = trainer.model.get_nb_trainable_parameters()
    start = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - start
    trainer.model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    shutil.rmtree(out_dir / "trainer", ignore_errors=True)
    history = [h for h in trainer.state.log_history if "loss" in h]
    summary = {"config": asdict(cfg), "n_train_examples": len(dataset), "trainable_params": trainable,
               "total_params": total, "train_seconds": round(seconds, 1),
               "loss_history": [{"step": h["step"], "loss": h["loss"]} for h in history]}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def ensure_adapter(name: str = "triage-v1", cfg: FinetuneConfig | None = None,
                   train_df: pd.DataFrame | None = None) -> Path:
    """Return the adapter directory, training it first if it does not exist yet."""
    out_dir = ADAPTERS / name
    if not (out_dir / "adapter_config.json").exists():
        if train_df is None:
            train_df = load_clean_splits()["train"]
        print(f"[ensure_adapter] training {name} (first use only)...")
        train_adapter(train_df, out_dir, cfg)
    return out_dir
