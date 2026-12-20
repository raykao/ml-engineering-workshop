# Day 83 — PEFT: LoRA math, QLoRA (quantized LoRA), adapters

> **Month 5 · Week 17 · Session 83 of 120** · ~2 hours
> **Prerequisites:** Day 81 (the triage dataset and chat formats); Month 2 (matrix multiplication, backpropagation, the Adam optimizer); Month 4 (the transformer block: attention projections and the MLP)
> **You will leave with:** a LoRA layer written from scratch that matches Hugging Face PEFT exactly, an NF4 quantizer, and a memory calculator that tells you which fine-tuning method fits on which GPU

## Learning objectives

- **Explain** why full fine-tuning is expensive, and how parameter-efficient fine-tuning (PEFT) avoids most of the cost.
- **Derive** the low-rank adaptation (LoRA) update $W' = W + \frac{\alpha}{r} BA$, its initialisation, and its parameter count for any transformer.
- **Implement** a LoRA linear layer from scratch and **verify** it against `peft`.
- **Explain** QLoRA's three ideas: the 4-bit NormalFloat (NF4) data type, double quantization and paged optimizers, and **implement** NF4 block-wise quantization.
- **Estimate** the memory needed for full fine-tuning, LoRA and QLoRA of a model of a given size.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 82 |
| 0:10–0:50 | Learn | Why PEFT; LoRA math; which layers and what rank; adapters as artifacts; QLoRA |
| 0:50–1:45 | Build | LoRA from scratch vs PEFT, parameter counting, alpha/r, NF4, memory estimates |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. On Day 82 you filtered synthetic issues with a label-consistency check. Why is that filter risky if the checker was trained on the same data as the model you'll fine-tune?
2. What's the rank of a matrix, and what's the maximum rank of a $576 \times 576$ matrix?
3. Adam keeps two extra numbers per parameter. What are they?
4. Why does a 16-bit floating-point (FP16 or BF16) weight take 2 bytes?

<details>
<summary>Answers</summary>

1. The checker shares the model's blind spots: it accepts synthetic examples that look like what it already knows, and rejects unusual but correct ones. That reduces diversity, which was the reason to generate data in the first place.
2. The number of linearly independent rows (or columns), equivalently the number of non-zero singular values. At most 576.
3. Running averages of the gradient (first moment, $m$) and of the squared gradient (second moment, $v$).
4. 16 bits = 2 bytes. BF16 (bfloat16) keeps FP32's 8-bit exponent and cuts the mantissa to 7 bits, trading precision for range.

</details>

## Learn (40 min)

### 1. Why full fine-tuning hurts

**Full fine-tuning** updates every weight. Its cost is dominated by memory, not compute. With mixed-precision training and Adam, each parameter needs:

| Item | Bytes per parameter |
| --- | --- |
| BF16 weights | 2 |
| BF16 gradients | 2 |
| FP32 master copy of the weights | 4 |
| Adam first and second moments (FP32) | 4 + 4 |
| **Total (before activations)** | **16** |

So an 8-billion-parameter model needs about 128 GB just for weights, gradients and optimizer state. That's more than one 80 GB GPU, before a single activation is stored. And every fine-tuned variant is a full 16 GB copy of the weights to store, ship and serve.

Full fine-tuning also risks **catastrophic forgetting**: pushing all weights towards a narrow task can erode general abilities (Month 4).

**Parameter-efficient fine-tuning (PEFT)** freezes the pretrained weights and trains a small number of new parameters. Optimizer state and gradients exist only for those, so memory drops sharply, and the result is a small **adapter**: a file of a few megabytes that you apply on top of the unchanged base model.

> **Infra analogy.** The base model is a golden VM (virtual machine) image; an adapter is a thin overlay layer, like a container layer or a Kustomize patch. You ship one base and many small overlays. **Where it breaks:** an overlay applies to *exactly* the base it was built on. An adapter trained on SmolLM2-135M-Instruct is meaningless on SmolLM2-135M (the base, non-instruct model), or on a re-quantized copy that changed the weights.

### 2. LoRA: learn a low-rank update

**LoRA (Low-Rank Adaptation)**, from Hu et al. (2021), starts from an observation: the change fine-tuning makes to a weight matrix, $\Delta W$, tends to have low "intrinsic rank". Most of the update lives in a few directions. So instead of learning a full $d_{out} \times d_{in}$ matrix $\Delta W$, learn it as a product of two thin matrices:

$$
W' = W + \Delta W = W + \frac{\alpha}{r} BA, \qquad B \in \mathbb{R}^{d_{out} \times r},\; A \in \mathbb{R}^{r \times d_{in}},\; r \ll \min(d_{in}, d_{out})
$$

Read it as: keep the original weights $W$ frozen, and add a correction that is the product of a tall matrix $B$ and a wide matrix $A$, scaled by $\alpha / r$. The product $BA$ has rank at most $r$, the **rank** hyperparameter (typically 8–64).

In the forward pass you never build $BA$. You compute

$$
h = Wx + \frac{\alpha}{r} B(Ax)
$$

so the extra cost is two skinny matrix multiplications.

**Initialisation.** $A$ starts random and $B$ starts at **zero**. So at step 0, $BA = 0$ and the adapted model computes *exactly* what the base model computes. Training starts from the pretrained behaviour and moves away only as far as the gradients push. (If both were random, step 0 would add noise to every layer.)

**Parameter count.** A LoRA pair on one matrix has $r(d_{in} + d_{out})$ parameters instead of $d_{in} d_{out}$. For SmolLM2's $576 \times 576$ query projection at $r=8$: $8 \times (576 + 576) = 9{,}216$ instead of $331{,}776$, a 36× reduction. You'll count a whole model in the lab.

**The $\alpha / r$ scaling.** $\alpha$ (`lora_alpha`) is a constant you set once. Dividing by $r$ means that if you change the rank, you don't also have to re-tune the learning rate as much. A common default is $\alpha = 2r$ (scaling 2). Kalajdzievski (2023) showed that dividing by $r$ over-corrects: at large ranks the updates shrink and learning stalls. **rsLoRA (rank-stabilized LoRA)** uses $\alpha / \sqrt{r}$ instead (`use_rslora=True` in PEFT). You'll see both behaviours numerically in the lab.

### 3. Which layers, and what rank?

A Llama-style block has seven linear layers: the attention projections `q_proj`, `k_proj`, `v_proj`, `o_proj` and the MLP's `gate_proj`, `up_proj`, `down_proj`. The original LoRA paper adapted only `q_proj` and `v_proj`. The QLoRA paper (Dettmers et al., 2023) found that adapting **all linear layers** was what it took to match full fine-tuning quality, and that once you do, the rank matters less. Practical defaults:

- `target_modules="all-linear"` (or the explicit list of seven), $r$ = 8–16, $\alpha = 2r$, learning rate $1\text{e-}4$ to $2\text{e-}4$ on GPU. On our tiny CPU runs we use a higher rate, $1\text{e-}3$, because we only take 30 steps.
- Raise $r$ when the task is far from pretraining (a new language, a new domain's vocabulary), not when you want "more accuracy" on an easy task.
- `lora_dropout` = 0.05–0.1 regularises small datasets. We set it to 0 on CPU, because dropout on every adapted input measurably slowed our runs.

PEFT has many relatives. **Prompt tuning** and **prefix tuning** learn virtual tokens instead of weight updates. **IA³** learns per-channel scaling vectors. **DoRA (Weight-Decomposed Low-Rank Adaptation)** splits each weight into magnitude and direction and applies LoRA to the direction. LoRA dominates in practice because it's simple, it can be merged, and every serving engine supports it.

### 4. Adapters as deployable artifacts

A trained LoRA adapter is two files: `adapter_config.json` (base model ID, rank, alpha, target modules) and `adapter_model.safetensors` (the $A$ and $B$ matrices). You have two ways to serve it:

- **Merge** it: compute $W' = W + \frac{\alpha}{r}BA$ once and save an ordinary model. There's no inference overhead, but you're back to one full model per task. PEFT's `merge_and_unload()` does this (Day 87).
- **Keep it separate** and load many adapters on one base. vLLM and similar engines serve hundreds of LoRA adapters on one GPU and pick the adapter per request: **multi-LoRA serving** (Month 6).

> **In production.** Version adapters like any other artifact (Day 85 logs them to MLflow), and *always* record the exact base model revision they were trained against. A mismatched base is the adapter equivalent of running a binary against the wrong shared library: it loads fine and misbehaves.

### 5. QLoRA: fine-tune on a quantized base

LoRA removes gradient and optimizer memory for the frozen weights, but the frozen weights themselves still take 2 bytes each in BF16. For an 8B model that's 16 GB. **QLoRA (Quantized LoRA)**, from Dettmers et al. (2023), stores the frozen base in 4 bits and trains LoRA adapters on top in 16-bit. Gradients flow *through* the dequantized weights into the adapters; the 4-bit weights never change. Three ideas make it work.

**NF4 (4-bit NormalFloat).** 4 bits give 16 representable values. Uniform INT4 spaces them evenly, but pretrained weights are roughly normally distributed: most are near zero, few are large. Evenly spaced levels waste codes on rare large values and under-resolve the crowded centre. NF4 puts the 16 levels at **quantiles of the standard normal distribution**, so each level is used about equally often for normally distributed data. It's asymmetric (7 negative levels, an exact zero, 8 positive), so zero is represented exactly.

Weights are quantized in **blocks** of 64. Each block is divided by its largest absolute value (**absmax scaling**) to land in $[-1, 1]$, each value is replaced by the nearest NF4 level, and the per-block scale is stored. Small blocks mean an outlier only hurts its own 64 neighbours.

**Double quantization.** A 32-bit scale per 64 weights costs $32/64 = 0.5$ bits per parameter. Double quantization quantizes the scales themselves to 8 bits, in blocks of 256 with their own 32-bit scale: $8/64 + 32/(64 \times 256) \approx 0.127$ bits per parameter. Total storage drops from 4.5 to about 4.127 bits per parameter, a saving of about 3 GB on a 65B model.

**Paged optimizers.** Long sequences cause memory spikes during backpropagation that can crash a run with an out-of-memory (OOM) error. Paged optimizers put optimizer state in NVIDIA unified memory, which the driver pages between GPU and CPU RAM automatically, like OS virtual memory, so a spike slows the step instead of killing the job. In Hugging Face, set `optim="paged_adamw_8bit"`.

The paper's headline was fine-tuning a 65B model on a single 48 GB GPU with quality matching 16-bit full fine-tuning on their benchmarks. The trade-off is speed: dequantizing on every forward pass makes QLoRA steps slower than LoRA steps on a model that fits anyway.

> **Not executed in the reference run:** QLoRA training needs `bitsandbytes` with a CUDA (Compute Unified Device Architecture) GPU, and this course's reference host has none. In the lab you implement NF4 itself in NumPy to see how it works; Day 84 gives the GPU recipe. Expected behaviour per the [bitsandbytes documentation](https://huggingface.co/docs/bitsandbytes/main/en/index) and the [PEFT quantization guide](https://huggingface.co/docs/peft/en/developer_guides/quantization).

The configuration you'd use on a GPU looks like this:

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype="bfloat16")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", quantization_config=bnb, device_map="auto")
model = prepare_model_for_kbit_training(model)        # casts norms to FP32, enables input grads
lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")
```

### 6. Memory, side by side

Using 16 bytes per trainable parameter, 2 bytes per frozen BF16 weight and ~0.516 bytes per NF4 weight (from the lab), *before activations*:

| Model | Full fine-tune | LoRA (BF16 base) | QLoRA (NF4 base) |
| --- | --- | --- | --- |
| SmolLM2-135M | 2.2 GB | 0.35 GB | 0.15 GB |
| Qwen3-1.7B (2.03B stored params) | 32.5 GB | 4.3 GB | 1.3 GB |
| 8B-class (Llama 3.1 shape) | 128.5 GB | 16.7 GB | 4.8 GB |

Activations come on top, and they scale with batch size × sequence length × layers. Gradient checkpointing trades extra compute for much less activation memory. So an 8B QLoRA run fits on a 24 GB GPU at modest sequence lengths, an 8B LoRA run wants a 40–80 GB GPU, and an 8B full fine-tune needs several GPUs with sharding (Day 89).

## Build (55 min)

The reference solution is [`labs/week_17/day_083_lora_math.py`](../../../labs/week_17/day_083_lora_math.py), the reusable code is [`labs/week_17/lora.py`](../../../labs/week_17/lora.py) and its tests are [`labs/week_17/test_lora.py`](../../../labs/week_17/test_lora.py).

```bash
uv run python labs/week_17/day_083_lora_math.py
```

It takes about half a minute on CPU (the first run downloads SmolLM2's weights, about 270 MB).

### Step 1 — A LoRA layer from scratch (15 min)

Write `LoRALinear(base, r, alpha)` in `lora.py`:

- Freeze `base` (`requires_grad_(False)` on its parameters).
- `lora_A` is an `nn.Parameter` of shape `(r, d_in)`, initialised with `kaiming_uniform_(a=sqrt(5))` (PEFT's default); `lora_B` has shape `(d_out, r)` and starts at zero.
- `forward(x) = base(x) + (x @ A.T @ B.T) * (alpha / r)`.
- `delta_weight()` returns $\frac{\alpha}{r}BA$; `merged()` returns a plain `nn.Linear` with $W + \Delta W$.

Then check it, and compare it with PEFT on a tiny two-layer module by copying PEFT's $A$ and $B$ into yours:

```text
at init, LoRA output == base output: True
trainable params in this layer: 9,216 (vs 331,776 in W)
after 'training', merged W' = W + (alpha/r)BA gives the same output: True
rank of the update BA: 8
from-scratch LoRA == PEFT LoRA: True | max abs diff 0.0e+00
```

**What just happened?** Zero-initialised $B$ makes the adapted layer an exact copy of the base at step 0. After a pretend training step, the merged matrix gives the same output as base-plus-adapter, which is why merging adds no inference cost. The update has rank 8, as designed. And your 15-line layer agrees with PEFT bit for bit: PEFT is doing nothing more mysterious than this.

### Step 2 — Count parameters by hand and with PEFT (12 min)

Write `lora_param_count(d_in, d_out, r)` and `lora_params_for_llama(hidden, mlp, layers, heads, kv_heads, r, targets)`. Watch the grouped-query attention shapes: `k_proj` and `v_proj` output `kv_heads × head_dim` features, not `hidden`. Compare with `get_peft_model(...).get_nb_trainable_parameters()`:

```text
SmolLM2-135M: hidden=576 mlp=1536 layers=30 heads=9 kv_heads=3
  r= 8 targets=q_proj+v_proj  by hand=  460,800  PEFT=  460,800  (0.34% of 134,975,808)
  r= 8 targets=all-linear     by hand=2,442,240  PEFT=2,442,240  (1.78% of 136,957,248)
  r=16 targets=all-linear     by hand=4,884,480  PEFT=4,884,480  (3.50% of 139,399,488)
  8B-class model, r=16 all-linear: 41,943,040 LoRA params (0.52% of 8.03B)
```

**What just happened?** Your formula matches PEFT exactly. Notice how the share falls with model size: about 1.8% of a 135M model, about 0.5% of an 8B model, because LoRA's cost grows with $d$ while the weights grow with $d^2$. Doubling $r$ doubles the count. ("of 136,957,248" includes the adapter itself, which is why the total changes with $r$.)

### Step 3 — What alpha/r does (8 min)

Hold the *entry scale* of $A$ and $B$ fixed (as it roughly is after some training) and grow $r$:

```text
Size of the LoRA update ||scale * B A||_F as the rank r grows:
  r=  4 alpha/r  (alpha=16)    ||delta W||_F = 19.355
  r=  4 alpha/sqrt(r) rsLoRA   ||delta W||_F = 38.711
  r=  8 alpha/r  (alpha=16)    ||delta W||_F = 13.652
  r=  8 alpha/sqrt(r) rsLoRA   ||delta W||_F = 38.614
  r= 16 alpha/r  (alpha=16)    ||delta W||_F = 9.725
  r= 16 alpha/sqrt(r) rsLoRA   ||delta W||_F = 38.901
  r= 64 alpha/r  (alpha=16)    ||delta W||_F = 4.817
  r= 64 alpha/sqrt(r) rsLoRA   ||delta W||_F = 38.536
```

**What just happened?** The norm of $BA$ grows like $\sqrt{r}$ (a sum of $r$ roughly independent rank-1 terms). Dividing by $r$ over-corrects: the update shrinks as $1/\sqrt{r}$, so a rank-64 adapter learns slowly unless you raise $\alpha$ or the learning rate. Dividing by $\sqrt{r}$ (rsLoRA) keeps the update size steady. The practical rule: if you change $r$, keep $\alpha / r$ constant (with standard LoRA) or switch to rsLoRA.

### Step 4 — NF4 and double quantization (12 min)

Write `nf4_levels()`: take 8 positive and 7 negative quantiles of the standard normal with `scipy.stats.norm.ppf` (the QLoRA code uses an offset of 0.9677 so the extreme quantiles are finite), normalise each side to $[-1, 1]$ and add an exact 0. Write `quantize_blockwise(w, levels, block=64)` (absmax per block, nearest level) and `dequantize_blockwise`. Compare NF4 with uniform INT4 on a real SmolLM2 weight matrix:

```text
real weight matrix (576, 1536): mean=-0.0003 std=0.1976
NF4 levels: [-1.0, -0.696, -0.525, -0.395, -0.284, -0.185, -0.091, 0.0, 0.08, 0.161, 0.246, 0.338, 0.441, 0.563, 0.723, 1.0]
  NF4           relative error 9.375%   least-used level 1.59%, most-used 10.06%
  uniform INT4  relative error 10.728%   least-used level 1.10%, most-used 14.72%
bits/param: NF4 + FP32 scales = 4.500; with double quantization = 4.127
```

**What just happened?** The levels bunch up near zero, where most weights are. NF4's reconstruction error is about 13% lower than uniform INT4's with the same 16 codes, and its level usage is more even (perfectly even would be 6.25% each). The test suite checks your levels against the table hard-coded in `bitsandbytes` to seven decimal places. Double quantization cuts the scale overhead from 0.5 to 0.127 bits per parameter.

### Step 5 — Memory estimates (8 min)

Write `finetune_memory_gb(n_params, n_lora, method)` from the byte table in §1 and §6:

```text
GB for weights + gradients + optimizer state (add activations on top):
  SmolLM2-135M      full=   2.15  lora=   0.35  qlora=   0.15
  Qwen3-1.7B        full=  32.48  lora=   4.34  qlora=   1.33
  8B-class          full= 128.48  lora=  16.73  qlora=   4.81
```

**What just happened?** You can now answer "will it fit?" before renting a GPU. LoRA is roughly an 8× saving over full fine-tuning; QLoRA saves another 3–4× on top. Day 89 extends this calculator with activations and multi-GPU sharding.

Finally, run the tests:

```bash
uv run pytest labs/week_17/test_lora.py -q
```

## Reflect (15 min)

### Check your understanding

1. Why is $B$ initialised to zero rather than $A$? Would initialising $A$ to zero instead also give $BA = 0$ at step 0? What would go wrong?
2. Compute the LoRA parameter count for one $4096 \times 14336$ `up_proj` matrix at $r = 16$.
3. You doubled $r$ from 16 to 32 with standard LoRA and kept $\alpha = 32$. Training got slower to converge. Why, and what two fixes do you have?
4. Why does NF4 beat uniform INT4 on neural-network weights, and when wouldn't it?
5. A colleague says "QLoRA is just LoRA, but faster." Correct them.
6. Your adapter works in staging but gives garbage in production. The adapter files are byte-identical. What's the first thing you check?

<details>
<summary>Answers</summary>

1. With $B = 0$ the gradient for $A$ is zero at step 0, but the gradient for $B$ isn't (it depends on $Ax$, which is non-zero), so $B$ moves first, and then $A$ starts receiving gradients. If you zeroed $A$ instead, $BA = 0$ too, and symmetrically $A$ would move first. PEFT's convention is to zero $B$. What you must not do is zero both: then both gradients are zero forever and nothing trains.
2. $16 \times (4096 + 14336) = 16 \times 18432 = 294{,}912$ parameters, versus $58{,}720{,}256$ for the full matrix.
3. The scaling $\alpha / r$ halved (from 2 to 1), so updates got smaller. Either keep $\alpha / r$ constant (set $\alpha = 64$) or use rsLoRA ($\alpha/\sqrt{r}$), and re-check the learning rate.
4. Pretrained weights are roughly normally distributed within a block, so quantile-spaced levels each cover an equal share of the values and minimise error on average. For data that's uniformly distributed, or heavily bimodal, evenly spaced levels would be as good or better.
5. QLoRA is LoRA on a 4-bit base: it uses much *less memory*, but each step is usually *slower*, because weights are dequantized on every forward and backward pass. Use it when LoRA doesn't fit.
6. The base model. Confirm production loads the exact base model ID *and revision* (and dtype/quantization) the adapter was trained on. An adapter is a delta against a specific set of weights.

</details>

### Journal prompt

Pick a model you might fine-tune at work (size and context length). Using today's table, which method would you choose, on which GPU, and what would you tell your manager it costs to keep five task-specific variants in production as merged models versus adapters?

### Study with NotebookLM

Add to your **Week 17** notebook: this session file; the [LoRA paper](https://arxiv.org/abs/2106.09685); the [QLoRA paper](https://arxiv.org/abs/2305.14314); the PEFT [LoRA developer guide](https://huggingface.co/docs/peft/en/developer_guides/lora).

Prompts:

- "Walk me through the LoRA forward pass and its parameter count for a Llama-style block with grouped-query attention, then quiz me with different dimensions."
- "Explain NF4, double quantization and paged optimizers as if I were an infrastructure engineer who knows virtual memory well."
- "Generate five 'will it fit?' questions mixing model size, method and GPU memory, with worked answers."

## Stretch goals (optional)

1. **Low rank, measured.** Fine-tune one layer of a tiny MLP fully on a toy task, compute the singular values of $\Delta W = W_{after} - W_{before}$, and plot them. How many directions carry 90% of the update's energy?
2. **DoRA from scratch.** Extend `LoRALinear` with a learned magnitude vector $m$: $W' = m \cdot \frac{W + BA}{\lVert W + BA \rVert_c}$ (column-wise norm). Check it against `LoraConfig(use_dora=True)`.
3. **Activations.** Add an activation-memory term to the calculator: roughly $L \times s \times b \times h \times k$ bytes (layers, sequence length, batch, hidden size, a constant $k \approx 34$ for BF16 without checkpointing). How long a sequence fits on a 24 GB GPU for the 8B QLoRA case?

## Further reading

- Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (2021).
- Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (2023).
- Kalajdzievski, [A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732) (2023): rsLoRA.
- Hugging Face PEFT, [LoRA developer guide](https://huggingface.co/docs/peft/en/developer_guides/lora) and [Quantization guide](https://huggingface.co/docs/peft/en/developer_guides/quantization).
- Aghajanyan et al., [Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255) (2020): why low-rank updates are enough.

## New terms

full fine-tuning, rank (LoRA hyperparameter r), LoRA alpha (scaling α/r), rsLoRA (rank-stabilized LoRA), target modules, merged adapter, multi-LoRA serving, prompt tuning, prefix tuning, IA³, DoRA (Weight-Decomposed Low-Rank Adaptation), NF4 (4-bit NormalFloat), block-wise quantization (absmax scaling), double quantization, paged optimizer, out-of-memory (OOM)
