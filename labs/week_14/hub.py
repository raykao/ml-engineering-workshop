"""Publishing the tiny GPT (Day 70): a model card and a Hugging Face Hub upload.

The folder layout matches what ``save_pretrained`` produces for most Hub models:

    config.json          architecture hyperparameters
    model.safetensors    weights (no pickle, safe to load from untrusted sources)
    vocab.json           the character vocabulary (our "tokenizer")
    training.json        training metadata
    README.md            the model card: YAML metadata + Markdown documentation
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from huggingface_hub import HfApi, ModelCard, ModelCardData

CARD_TEMPLATE = """
# {model_name}

A {n_params:,}-parameter, character-level GPT trained from scratch on *tiny Shakespeare* as a
learning exercise (Month 4 of a self-study ML engineering workshop). The architecture follows
[nanoGPT](https://github.com/karpathy/nanoGPT): learned positions, pre-LN blocks, GELU MLPs,
tied input/output embeddings.

## Intended use and limitations

- **Intended use:** education. Inspecting a complete, tiny language model end to end.
- **Not for:** anything else. It produces Shakespeare-flavoured gibberish, knows nothing about
  the world, follows no instructions and has had no safety tuning.
- Character-level vocabulary of {vocab_size} symbols; any other character can't be encoded.
- Maximum context: {block_size} characters.

## Training data

tiny Shakespeare (about 1.1M characters of Shakespeare's plays, public domain), from
[karpathy/char-rnn](https://github.com/karpathy/char-rnn). First 90% for training, last 10% for
validation (contiguous split).

## Training procedure

| Hyperparameter | Value |
| --- | --- |
| Layers / heads / width | {n_layer} / {n_head} / {d_model} |
| Context length | {block_size} |
| Steps x batch | {max_steps} x {batch_size} |
| Tokens seen | {tokens_seen:,} |
| Optimiser | AdamW (betas 0.9, 0.95), weight decay {weight_decay}, grad clip {grad_clip} |
| Learning rate | {lr} peak, {warmup_steps}-step warm-up, cosine decay to {min_lr} |
| Training compute | about {flops:.1e} FLOPs (6·N·D), {train_seconds:.0f} s on CPU |

## Evaluation

| Split | Cross-entropy (nats/char) | Perplexity | Bits per character |
| --- | --- | --- | --- |
| Train | {train_loss:.3f} | {train_ppl:.2f} | {train_bpc:.2f} |
| Validation | {val_loss:.3f} | {val_ppl:.2f} | {val_bpc:.2f} |

Baselines on the same validation split: uniform over the vocabulary {uniform:.3f}; character
bigram (counts, add-one smoothing) 2.482.

## How to use

```python
import json, torch
from huggingface_hub import snapshot_download
from labs.week_14.gpt import load_checkpoint   # the course's gpt.py defines the architecture

folder = snapshot_download("{repo_id}")
model = load_checkpoint(folder)
chars = json.load(open(f"{{folder}}/vocab.json"))["chars"]
idx = torch.tensor([[chars.index(c) for c in "ROMEO:\\n"]])
out = model.generate(idx, 200, temperature=0.8)[0].tolist()
print("".join(chars[i] for i in out))
```

## Acknowledgements

Architecture and training recipe after Andrej Karpathy's nanoGPT (MIT licence). Data from
karpathy/char-rnn.
"""


def build_model_card(folder: Path, repo_id: str, license: str = "apache-2.0") -> ModelCard:
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    meta = json.loads((folder / "training.json").read_text())
    tc = meta["train_config"]
    from labs.week_14.gpt import load_checkpoint

    n_params = load_checkpoint(folder).num_params(non_embedding=False)
    data = ModelCardData(
        language="en",
        license=license,
        library_name="pytorch",
        pipeline_tag="text-generation",
        tags=["gpt", "character-level", "nanogpt", "educational", "safetensors"],
        model_name=repo_id.split("/")[-1],
    )
    body = CARD_TEMPLATE.format(
        model_name=repo_id.split("/")[-1], repo_id=repo_id, n_params=n_params,
        vocab_size=cfg["vocab_size"], block_size=cfg["block_size"], n_layer=cfg["n_layer"],
        n_head=cfg["n_head"], d_model=cfg["d_model"], max_steps=tc["max_steps"],
        batch_size=tc["batch_size"], tokens_seen=meta["tokens_seen"],
        weight_decay=tc["weight_decay"], grad_clip=tc["grad_clip"], lr=tc["lr"],
        warmup_steps=tc["warmup_steps"], min_lr=tc["min_lr"],
        flops=6 * n_params * meta["tokens_seen"], train_seconds=meta["train_seconds"],
        train_loss=meta["final_train_loss"], train_ppl=math.exp(meta["final_train_loss"]),
        train_bpc=meta["final_train_loss"] / math.log(2),
        val_loss=meta["final_val_loss"], val_ppl=math.exp(meta["final_val_loss"]),
        val_bpc=meta["final_val_loss"] / math.log(2), uniform=math.log(cfg["vocab_size"]),
    )
    card = ModelCard(f"---\n{data.to_yaml()}\n---\n{body}")
    card.save(folder / "README.md")
    return card


def push_folder(folder: Path, repo_id: str, private: bool = True, token: str | None = None) -> str:
    """Create the repo (if needed) and upload the folder. Needs a write token (HF_TOKEN)."""
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("Set HF_TOKEN to a Hugging Face write token (huggingface.co/settings/tokens)")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    info = api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="model",
                             commit_message="Upload tiny GPT trained in the ML engineering workshop")
    return info.commit_url
