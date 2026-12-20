# %% [markdown]
# # Day 83 — PEFT: LoRA math, QLoRA, adapters
#
# Reference solution for the Day 83 lab:
#
#     uv run python labs/week_17/day_083_lora_math.py
#
# 1. Build a LoRA layer from scratch and check it against PEFT.
# 2. Count LoRA parameters for SmolLM2-135M and for a 7-8B model, by hand and with PEFT.
# 3. See why B starts at zero and what alpha/r does.
# 4. Implement QLoRA's NF4 4-bit data type and double quantization, and compare with uniform INT4.
# 5. Estimate fine-tuning memory: full fine-tune vs LoRA vs QLoRA.
#
# Runs in about 20 seconds on CPU (downloads SmolLM2's ~270 MB weights on first use).

# %%
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import AutoModelForCausalLM

from labs.week_17.lora import (
    LoRALinear,
    apply_lora,
    count_trainable,
    dequantize_blockwise,
    int4_levels,
    lora_params_for_llama,
    nf4_levels,
    qlora_bits_per_param,
    quantize_blockwise,
)

torch.manual_seed(0)
torch.set_num_threads(4)

# %% [markdown]
# ## 1. A LoRA layer from scratch, checked against PEFT

# %%
base = nn.Linear(576, 576, bias=False)
layer = LoRALinear(base, r=8, alpha=16)
x = torch.randn(4, 576)
print("at init, LoRA output == base output:", torch.allclose(layer(x), base(x)))
print(f"trainable params in this layer: {count_trainable(layer)[0]:,} (vs {base.weight.numel():,} in W)")

nn.init.normal_(layer.lora_B, std=0.02)   # pretend we trained it
merged = layer.merged()
print("after 'training', merged W' = W + (alpha/r)BA gives the same output:",
      torch.allclose(layer(x), merged(x), atol=1e-5))
print("rank of the update BA:", torch.linalg.matrix_rank(layer.delta_weight()).item())


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(64, 64, bias=False)
        self.v_proj = nn.Linear(64, 32, bias=False)

    def forward(self, x):
        return self.v_proj(torch.tanh(self.q_proj(x)))


ref, mine = Tiny(), Tiny()
mine.load_state_dict(ref.state_dict())
peft_tiny = get_peft_model(ref, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
apply_lora(mine, ["q_proj", "v_proj"], r=4, alpha=8)
for name in ("q_proj", "v_proj"):
    p_layer, m_layer = getattr(peft_tiny.base_model.model, name), getattr(mine, name)
    nn.init.normal_(p_layer.lora_B["default"].weight)
    m_layer.lora_A.data.copy_(p_layer.lora_A["default"].weight)
    m_layer.lora_B.data.copy_(p_layer.lora_B["default"].weight)
xt = torch.randn(3, 64)
with torch.no_grad():
    diff = float((peft_tiny(xt) - mine(xt)).abs().max())
print("from-scratch LoRA == PEFT LoRA:", torch.allclose(peft_tiny(xt), mine(xt), atol=1e-6),
      f"| max abs diff {diff:.1e}")

# %% [markdown]
# ## 2. Parameter counts: by hand vs PEFT

# %%
model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct", dtype=torch.float32)
cfg = model.config
shape = (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.num_attention_heads,
         cfg.num_key_value_heads)
print(f"\nSmolLM2-135M: hidden={shape[0]} mlp={shape[1]} layers={shape[2]} heads={shape[3]} kv_heads={shape[4]}")
ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
for targets, r in ((["q_proj", "v_proj"], 8), (ALL, 8), (ALL, 16)):
    by_hand = lora_params_for_llama(*shape, r=r, targets=targets)
    pm = get_peft_model(AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct"),
                        LoraConfig(r=r, lora_alpha=2 * r, target_modules=targets, task_type="CAUSAL_LM"))
    trainable, total = pm.get_nb_trainable_parameters()
    print(f"  r={r:2d} targets={'all-linear' if targets == ALL else '+'.join(targets):14s}"
          f" by hand={by_hand:>9,}  PEFT={trainable:>9,}  ({trainable / total:.2%} of {total:,})")

# A Llama-3.1-8B-shaped model: hidden 4096, MLP 14336, 32 layers, 32 heads, 8 KV heads.
big = lora_params_for_llama(4096, 14336, 32, 32, 8, r=16, targets=ALL)
print(f"  8B-class model, r=16 all-linear: {big:,} LoRA params ({big / 8.03e9:.2%} of 8.03B)")

# %% [markdown]
# ## 3. Why alpha/r? Update size as r changes

# %%
# Entries of A and B have a fixed scale whatever r is (as they would after some training).
# ||BA|| grows like sqrt(r); alpha/r over-corrects (update shrinks), alpha/sqrt(r) holds it steady.
print("\nSize of the LoRA update ||scale * B A||_F as the rank r grows:")
for r in (4, 8, 16, 64):
    torch.manual_seed(1)
    A, B = torch.randn(r, 576) / 576**0.5, torch.randn(576, r) * 0.1
    for name, scale in (("alpha/r  (alpha=16)", 16 / r), ("alpha/sqrt(r) rsLoRA", 16 / r**0.5)):
        print(f"  r={r:3d} {name:22s} ||delta W||_F = {float((scale * B @ A).norm()):.3f}")

# %% [markdown]
# ## 4. QLoRA's NF4: quantile levels, block-wise absmax, double quantization

# %%
w = model.model.layers[10].mlp.down_proj.weight.detach().numpy()
print(f"\nreal weight matrix {w.shape}: mean={w.mean():.4f} std={w.std():.4f}")
print("NF4 levels:", np.round(nf4_levels(), 3).tolist())
for name, levels in (("NF4", nf4_levels()), ("uniform INT4", int4_levels())):
    codes, scales = quantize_blockwise(w, levels, block=64)
    w_hat = dequantize_blockwise(codes, scales, levels, w.shape)
    rel = np.linalg.norm(w - w_hat) / np.linalg.norm(w)
    usage = np.bincount(codes.ravel(), minlength=16) / codes.size
    print(f"  {name:13s} relative error {rel:.3%}   least-used level {usage.min():.2%}, most-used {usage.max():.2%}")
print(f"bits/param: NF4 + FP32 scales = {qlora_bits_per_param(double_quant=False):.3f};"
      f" with double quantization = {qlora_bits_per_param(double_quant=True):.3f}")

# %% [markdown]
# ## 5. Memory estimate: full fine-tune vs LoRA vs QLoRA (weights + grads + Adam states only)

# %%
def finetune_memory_gb(n_params: float, n_lora: float, method: str) -> float:
    """Rough lower bound, excluding activations and framework overhead.

    full:  BF16 weights (2) + BF16 grads (2) + FP32 master weights (4) + Adam m and v (4 + 4) = 16 B/param
    lora:  BF16 frozen weights (2 B/param) + 16 B per trainable LoRA param
    qlora: NF4 frozen weights (~4.127 bits = 0.516 B/param) + 16 B per trainable LoRA param
    """
    if method == "full":
        return 16 * n_params / 1e9
    frozen = 2 if method == "lora" else qlora_bits_per_param() / 8
    return (frozen * n_params + 16 * n_lora) / 1e9


print("\nGB for weights + gradients + optimizer state (add activations on top):")
qwen = lora_params_for_llama(2048, 6144, 28, 16, 8, r=16, targets=ALL)  # Qwen3-1.7B shapes
small = lora_params_for_llama(*shape, r=16, targets=ALL)
for name, n, n_lora in (("SmolLM2-135M", 134.5e6, small), ("Qwen3-1.7B", 2.03e9, qwen),
                        ("8B-class", 8.03e9, big)):
    row = "  ".join(f"{m}={finetune_memory_gb(n, n_lora, m):7.2f}" for m in ("full", "lora", "qlora"))
    print(f"  {name:17s} {row}")
