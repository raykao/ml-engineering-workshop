"""Training the tiny GPT on tiny Shakespeare, character level (Days 67 and 70).

The checkpoint written by ``train_or_load`` (labs/week_14/output/tiny_gpt/) is reused by
Day 68 (decoding), Day 70 (publishing), Day 73 (KV cache) and Day 80 (capstone).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from labs.week_13.bigram import CharVocab, get_batch
from labs.week_13.corpus import load_tiny_shakespeare
from labs.week_14.gpt import GPT, GPTConfig, load_checkpoint, save_checkpoint

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
CHECKPOINT_DIR = OUTPUT_DIR / "tiny_gpt"


@dataclass
class TrainConfig:
    max_steps: int = 1500
    batch_size: int = 32
    lr: float = 3e-3
    min_lr: float = 3e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_batches: int = 10
    seed: int = 1337
    threads: int = 4


@dataclass
class History:
    steps: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)  # every step (noisy batch loss)
    eval_steps: list[int] = field(default_factory=list)
    eval_train: list[float] = field(default_factory=list)
    eval_val: list[float] = field(default_factory=list)
    lrs: list[float] = field(default_factory=list)
    seconds: float = 0.0


@dataclass
class CharData:
    vocab: CharVocab
    train: torch.Tensor
    val: torch.Tensor


def load_char_data(val_frac: float = 0.1) -> CharData:
    text = load_tiny_shakespeare()
    vocab = CharVocab.from_text(text)
    ids = torch.tensor(vocab.encode(text), dtype=torch.long)
    n = int(len(ids) * (1 - val_frac))
    return CharData(vocab, ids[:n], ids[n:])


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warm-up, then cosine decay to min_lr (nanoGPT's schedule)."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def estimate_loss(model: GPT, data: torch.Tensor, batches: int, batch_size: int,
                  generator: torch.Generator) -> float:
    """Mean loss over a fixed number of random batches (with dropout off)."""
    was_training = model.training
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = get_batch(data, batch_size, model.cfg.block_size, generator=generator)
        losses.append(model(x, y)[1].item())
    model.train(was_training)
    return sum(losses) / len(losses)


def train(
    model: GPT,
    data: CharData,
    cfg: TrainConfig,
    on_eval: Callable[[int, float, float], None] | None = None,
    log_every: int = 0,
) -> History:
    """A plain training loop: sample a batch, forward, backward, clip, step, schedule."""
    torch.set_num_threads(cfg.threads)
    gen = torch.Generator().manual_seed(cfg.seed)
    eval_gen = torch.Generator().manual_seed(cfg.seed + 1)
    opt = model.configure_optimizer(cfg.lr, cfg.weight_decay)
    hist = History()
    model.train()
    start = time.perf_counter()
    for step in range(cfg.max_steps + 1):
        if step % cfg.eval_interval == 0 or step == cfg.max_steps:
            tr = estimate_loss(model, data.train, cfg.eval_batches, cfg.batch_size, eval_gen)
            va = estimate_loss(model, data.val, cfg.eval_batches, cfg.batch_size, eval_gen)
            hist.eval_steps.append(step)
            hist.eval_train.append(tr)
            hist.eval_val.append(va)
            if on_eval:
                on_eval(step, tr, va)
            if log_every:
                print(f"step {step:5d}  train {tr:.3f}  val {va:.3f}  "
                      f"({time.perf_counter() - start:5.1f}s)")
        if step == cfg.max_steps:
            break
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(data.train, cfg.batch_size, model.cfg.block_size, generator=gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        hist.steps.append(step)
        hist.train_loss.append(loss.item())
        hist.lrs.append(lr)
    hist.seconds = time.perf_counter() - start
    model.eval()
    return hist


def save_trained(model: GPT, data: CharData, cfg: TrainConfig, hist: History,
                 folder: Path = CHECKPOINT_DIR) -> Path:
    meta = {
        "train_config": asdict(cfg),
        "final_train_loss": hist.eval_train[-1],
        "final_val_loss": hist.eval_val[-1],
        "train_seconds": round(hist.seconds, 1),
        "tokens_seen": cfg.max_steps * cfg.batch_size * model.cfg.block_size,
    }
    return save_checkpoint(model, folder, extra={"vocab.json": {"chars": data.vocab.chars},
                                                 "training.json": meta})


def load_vocab(folder: Path = CHECKPOINT_DIR) -> CharVocab:
    chars = json.loads((Path(folder) / "vocab.json").read_text())["chars"]
    return CharVocab(chars)


def train_or_load(folder: Path = CHECKPOINT_DIR, verbose: bool = True) -> tuple[GPT, CharVocab]:
    """Load Day 67's checkpoint, or train it (a few minutes on a laptop CPU) if missing."""
    if (Path(folder) / "model.safetensors").exists():
        return load_checkpoint(folder), load_vocab(folder)
    if verbose:
        print(f"No checkpoint in {folder}; training the Day 67 model first (a few minutes)...")
    data = load_char_data()
    model = GPT(GPTConfig(vocab_size=data.vocab.size))
    cfg = TrainConfig()
    hist = train(model, data, cfg, log_every=verbose)
    save_trained(model, data, cfg, hist, folder)
    return model, data.vocab
