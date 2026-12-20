# %% [markdown]
# # Day 84 — The cloud-GPU recipe: QLoRA fine-tune of Qwen3-1.7B for issue triage
#
# **Not executed in the reference run** (it needs an NVIDIA GPU with CUDA; the reference host has
# none). Everything else in Week 17 runs on CPU. Run this on Kaggle (free T4 x2), Colab, an Azure
# NC-series VM or a rented RunPod GPU:
#
#     pip install "torch>=2.5" "transformers>=5.0" "trl>=1.0" "peft>=0.15" "bitsandbytes>=0.45" datasets
#     python day_084_cloud_qlora_recipe.py            # or paste the cells into a notebook
#
# Copy labs/week_17/output/data/{train,eval}_clean.jsonl (written by Day 81) next to this file.
# Rough expectation (estimated, not measured) on one 16 GB T4: one epoch is ~45 optimizer steps,
# peak memory well under 16 GB, and 5-15 min wall-clock including the model download.

# %%
import json
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-1.7B")   # or "Qwen/Qwen3-0.6B"; 7-8B on >= 24 GB
SYSTEM = "Triage this GitHub issue. Reply with one label: bug, feature, docs, question."
assert torch.cuda.is_available(), "this recipe needs an NVIDIA GPU"
# Native BF16 only (Ampere or newer). A T4 (Turing) reports True with the default
# including_emulation=True, but emulated BF16 is slow, so use FP16 there.
bf16 = torch.cuda.is_bf16_supported(including_emulation=False)


def to_prompt_completion(row: dict) -> dict:
    user = f"Title: {row['title']}\n\n{row['body']}"
    return {
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        "completion": [{"role": "assistant", "content": row["label"]}],
        # Qwen3 renders an empty <think></think> block before non-thinking answers. With
        # enable_thinking=False that block becomes part of the prompt, so the loss covers only the
        # label. Use the same flag at inference (below), or the model sees a different context.
        "chat_template_kwargs": {"enable_thinking": False},
    }


data = load_dataset("json", data_files={"train": "train_clean.jsonl", "eval": "eval_clean.jsonl"})
train = data["train"].map(to_prompt_completion, remove_columns=data["train"].column_names)

# %% [markdown]
# ## QLoRA: 4-bit NF4 base + double quantization + BF16/FP16 compute

# %%
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
model = prepare_model_for_kbit_training(model)   # FP32 norms, input grads for checkpointing

peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                         task_type="CAUSAL_LM")
args = SFTConfig(
    output_dir="triage-qwen3-qlora",
    num_train_epochs=1,                  # ~720 examples / 16 per step = ~45 steps per epoch
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=0.05,                   # transformers 5: a float < 1 is a ratio (warmup_ratio was removed)
    max_length=512,
    completion_only_loss=True,
    activation_checkpointing=True,       # TRL default (ex-gradient_checkpointing); ~20% compute for memory
    optim="paged_adamw_8bit",            # QLoRA's paged optimizer
    bf16=bf16,
    fp16=not bf16,
    logging_steps=5,
    save_strategy="no",
    report_to="none",                    # "mlflow" to stream logs to a tracking server (Day 85)
)
trainer = SFTTrainer(model=model, args=args, train_dataset=train, processing_class=tok,
                     peft_config=peft_config)
trainer.model.print_trainable_parameters()
trainer.train()
trainer.model.save_pretrained("triage-qwen3-qlora/adapter")
print("peak GPU memory (GB):", round(torch.cuda.max_memory_allocated() / 1e9, 2))

# %% [markdown]
# ## Quick eval: generate one label per eval issue

# %%
model.eval()
tok.padding_side = "left"
rows = list(data["eval"])
correct = 0
for i in range(0, len(rows), 16):
    batch = rows[i:i + 16]
    prompts = [tok.apply_chat_template(to_prompt_completion(r)["prompt"], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) for r in batch]
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=4, do_sample=False)
    replies = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    correct += sum(r.strip().split()[0:1] == [row["label"]] for r, row in zip(replies, batch, strict=True))
print(json.dumps({"eval_accuracy": round(correct / len(rows), 3), "n": len(rows)}))
