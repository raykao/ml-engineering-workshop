# Day 103 — GGUF internals: metadata, tensor layout, k-quants (`Q4_K_M` and friends), importance matrices

> **Month 6 · Week 21 · Session 103 of 120** · ~2 hours
> **Prerequisites:** Day 101 (per-group quantization, bits per weight, INT4 packing), Day 102 (GPTQ's Hessian, why some weights matter more)
> **You will leave with:** a 150-line pure-Python GGUF parser checked against the official `gguf` package, hand-written Q8_0 and Q4_K block codecs, and an explanation for why a real "Q4_K_M" file of SmolLM2 is mostly *not* Q4_K

## Learning objectives

- **Describe** the GGUF file layout (header, metadata key–value pairs, tensor descriptors, alignment padding, data section) and why it's designed to be memory-mapped.
- **Parse** a real GGUF file with nothing but `struct`, and verify every field against the reference `gguf` package.
- **Decode** the Q8_0 and Q4_K block formats byte by byte and compute their bits per weight from the structs.
- **Explain** what the `_S`, `_M` and `_L` suffixes mean, and predict which tensors get which type in a Q4_K_M file.
- **Explain** what an importance matrix (imatrix) is and how it relates to GPTQ's Hessian.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions on per-group quantization and GPTQ |
| 0:10–0:50 | Learn | Why a file format matters; the GGUF layout; legacy quants; k-quants and super-blocks; quant mixes; imatrix and i-quants |
| 0:50–1:45 | Build | Parse a GGUF by hand, read its metadata and tensor table, explain the type mix, dequantize Q4_K by hand |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. INT4 codes with one FP16 scale per group of 32: how many bytes does one group take, and what's the bits per weight?
2. What does GPTQ's Hessian $H = 2XX^\top$ tell you about a layer's inputs?
3. Why can't you `torch.load` a model's weights straight into GPU memory without first reading the whole file?
4. In ggml (llama.cpp's tensor library), a 2-D tensor's shape is written `ne0, ne1` with `ne0` the fastest-varying dimension. PyTorch writes a Linear weight as `[out_features, in_features]`. Which PyTorch dimension is `ne0`?

<details>
<summary>Answers</summary>

1. 32 codes × 4 bits = 16 bytes, plus a 2-byte scale = 18 bytes for 32 weights: 4.5 bits per weight. (That's exactly llama.cpp's `Q4_0` block.)
2. How strongly each input feature is active (the diagonal) and how input features co-vary (off-diagonal). The diagonal alone already ranks which weight columns matter most.
3. A PyTorch checkpoint is usually a pickle (Day 114 covers the security side), which has to be deserialized by running Python code before you know where each tensor's bytes are. Formats with a header that lists every tensor's offset, like safetensors and GGUF, let you memory-map the file and point at tensors directly.
4. `in_features`. Rows of a PyTorch weight are contiguous in memory, so `ne0` is the row length, `in_features`, and `ne1 = out_features`. GGUF shapes look "transposed" compared with PyTorch.

</details>

## Learn (40 min)

### 1. Why a dedicated file format?

You've met three ways to store weights so far: PyTorch pickles (`.bin`, `.pt`), **safetensors** (a JSON header plus raw tensor bytes), and ONNX (Month 4). None of them is a great fit for running a quantized LLM on a laptop:

- They store standard dtypes. A Q4_K tensor isn't a dtype: it's a stream of 144-byte structs mixing FP16 scales, 6-bit packed sub-scales and 4-bit codes.
- They leave the tokenizer, chat template and architecture hyperparameters in separate files (`tokenizer.json`, `config.json`, `generation_config.json`).
- Their alignment isn't designed for SIMD (single instruction, multiple data) loads straight from a memory map.

**GGUF** (GPT-Generated Unified Format) is the file format of the ggml library and llama.cpp, introduced in August 2023 to replace the older GGML/GGJT formats. Its design goals, from the spec: single-file deployment, extensibility without breaking old readers, `mmap` compatibility and "full information": everything needed to run the model, including the tokenizer and chat template, is in the one file.

> **Infra analogy.** GGUF is to a model what a static Go binary is to a service: one artefact, no sidecar config files, runs anywhere the runtime does. **Where it breaks:** a static binary is compiled for one architecture but runs the same everywhere. A GGUF file runs on any CPU or GPU llama.cpp supports, but *how fast* depends on whether that backend has optimized kernels for each quantization type in the file. A file full of exotic types can be correct but slow on a given device.

### 2. The layout

A GGUF file is four regions, all little-endian by default:

```text
┌──────────────────────────────────────────────────────────────┐
│ header        magic "GGUF" (4 B) · version u32 · n_tensors   │
│               u64 · n_kv u64                                  │
├──────────────────────────────────────────────────────────────┤
│ metadata      n_kv × (key: string, value_type: u32, value)    │
├──────────────────────────────────────────────────────────────┤
│ tensor infos  n_tensors × (name: string, n_dims: u32,         │
│               dims: u64[n_dims], ggml_type: u32, offset: u64) │
├──────────────────────────────────────────────────────────────┤
│ padding       zeros up to a multiple of general.alignment     │
├──────────────────────────────────────────────────────────────┤
│ tensor data   each tensor at data_start + offset, every       │
│               offset a multiple of the alignment (default 32) │
└──────────────────────────────────────────────────────────────┘
```

Details that matter when you parse it:

- **Strings** are a `u64` length followed by UTF-8 bytes, with no terminator.
- **Metadata values** have one of 13 types: 8/16/32/64-bit signed and unsigned integers, 32- and 64-bit floats, bool, string and array. An array is an element type (`u32`), a count (`u64`) and the elements; arrays can nest.
- **Tensor offsets** are relative to the start of the data section, not the file. The data section starts at the first multiple of `general.alignment` after the tensor infos. That alignment is what lets llama.cpp `mmap` the file and hand aligned pointers straight to SIMD kernels: no copy, no parse, and the operating system's page cache shares the weights between processes.
- **Version 3** is current. Version 2 widened the counts and lengths from 32 to 64 bits; version 3 added big-endian support.

Metadata keys are namespaced. `general.*` describes the model (`general.architecture`, `general.name`, `general.file_type`, `general.quantization_version`). `<arch>.*` holds hyperparameters (`llama.block_count`, `llama.embedding_length`, `llama.attention.head_count_kv`, `llama.rope.freq_base`). `tokenizer.ggml.*` holds the whole vocabulary, merges and special token IDs, and `tokenizer.chat_template` holds the Jinja chat template. `quantize.imatrix.*` records which importance matrix was used, if any.

### 3. Legacy quants: blocks of 32

llama.cpp's first quantization types, still used today, are **block quants** over 32 consecutive weights in a row:

| Type | Block struct | Bytes/32 weights | Bits/weight | Reconstruction |
| --- | --- | ---: | ---: | --- |
| `Q8_0` | FP16 `d`, 32 × int8 | 34 | 8.5 | $w = d \cdot q$ |
| `Q4_0` | FP16 `d`, 32 × 4-bit | 18 | 4.5 | $w = d \cdot (q - 8)$ |
| `Q4_1` | FP16 `d`, FP16 `m`, 32 × 4-bit | 20 | 5.0 | $w = d \cdot q + m$ |
| `Q5_0` | FP16 `d`, 32 high bits, 32 × 4-bit | 22 | 5.5 | $w = d \cdot (q - 16)$ |
| `Q5_1` | FP16 `d`, `m`, high bits, 4-bit | 24 | 6.0 | $w = d \cdot q + m$ |

This is exactly Day 101's per-group quantization with group size 32: `_0` types are symmetric (no zero-point), `_1` types are asymmetric with a minimum `m` instead of a zero-point. Q8_0 is the format you'll see most: essentially lossless for inference, and a common format for the KV cache too.

### 4. k-quants: super-blocks with quantized scales

At 4 bits, a 16-bit scale per 32 weights costs 0.5 bits per weight: 11% overhead. **k-quants** (introduced to llama.cpp in mid-2023 by Iwan Kawrakow) cut that overhead by quantizing the scales themselves. A **super-block** holds 256 weights in a row, split into sub-blocks. Each sub-block has a small integer scale (and maybe min), and the super-block has one or two FP16 numbers that scale *those*.

`Q4_K`, the one you'll decode by hand:

```c
struct block_q4_K {           // 256 weights
    ggml_half d;              // FP16 super-scale for the sub-block scales
    ggml_half dmin;           // FP16 super-scale for the sub-block mins
    uint8_t scales[12];       // 8 sub-blocks × (6-bit scale + 6-bit min), packed
    uint8_t qs[128];          // 256 × 4-bit codes
};                            // 2 + 2 + 12 + 128 = 144 bytes = 4.5 bits per weight
```

For weight $i$ in sub-block $j$ (32 weights each): $w = d \cdot sc_j \cdot q_i - d_{min} \cdot m_j$, with $q_i \in [0, 15]$ and $sc_j, m_j \in [0, 63]$. That's asymmetric 4-bit quantization with a per-32 scale and min, at the same 4.5 bits per weight as `Q4_0`'s symmetric per-32 scale. The 12-byte `scales` field is the fiddly part: the first four sub-blocks keep their 6-bit values in the low bits of bytes 0–7, and the last four split theirs across the low nibbles of bytes 8–11 and the top two bits of bytes 0–7.

The family:

| Type | Super-block layout | Bits/weight |
| --- | --- | ---: |
| `Q2_K` | 16 × 16 weights, 4-bit scale and min | 2.625 |
| `Q3_K` | 16 × 16 weights, 6-bit scales, symmetric | 3.4375 |
| `Q4_K` | 8 × 32 weights, 6-bit scale and min | 4.5 |
| `Q5_K` | 8 × 32 weights, 6-bit scale and min, + 1 high bit | 5.5 |
| `Q6_K` | 16 × 16 weights, 8-bit scales, symmetric | 6.5625 |

The 256-weight super-block has a consequence that will bite you today: **a k-quant tensor's rows must be a multiple of 256 long.**

### 5. Quant mixes: what `Q4_K_M` really means

`Q4_K_M` is not a tensor type. It's a **file type**: a recipe in `llama-quantize` that assigns a type to every tensor based on its role and layer. From llama.cpp's `src/llama-quant.cpp`, for a dense Llama-style model:

- Most weights (`attn_q`, `attn_k`, `attn_output`, `ffn_gate`, `ffn_up`): `Q4_K`.
- `attn_v` and `ffn_down`: `Q6_K` in "more bits" layers, `Q4_K` elsewhere. The "more bits" layers are the first eighth, the last eighth and every third layer in between: these tensors and positions were found empirically to be the most sensitive.
- `output.weight` (the LM head): `Q6_K`. If the head is tied to the embedding, `token_embd` gets the head's treatment.
- Norms and other 1-D tensors: `F32`.

`_S` (small) uses fewer upgrades, `_L` (large, for Q3_K) more. `Q5_K_M` is the same idea one notch up (`Q5_K` base, `Q6_K` upgrades). `Q6_K` and `Q8_0` files use one type almost everywhere.

Then the shape rule kicks in. If a tensor's row length `ne0` isn't a multiple of 256, `llama-quantize` **falls back** to a 32-block type: `Q4_K` → `Q5_0`, `Q5_K` → `Q5_1`, `Q6_K` → `Q8_0`, and `Q2_K`/`Q3_K` → `Q4_0`. SmolLM2-135M's hidden size is 576 = 2.25 × 256. Every tensor whose rows are 576 long falls back. You'll see the consequence in a moment.

> **In production.** The standard advice on the llama.cpp community is "Q4_K_M is the default, Q5_K_M if you can afford it, Q8_0 if you want near-lossless", and it's good advice for 7-billion-parameter-plus models with hidden sizes like 4096. For small or oddly shaped models, *read the type table of the file you're shipping*. Sizes and quality can surprise you.

### 6. Importance matrices and i-quants

Plain k-quant quantization picks each sub-block's scale and min to minimise the weight error, all weights counting equally. An **importance matrix** (imatrix) changes that: `llama-imatrix` runs calibration text through the model and records, for every Linear layer, the mean of $x_j^2$ for each input feature $j$. `llama-quantize --imatrix` then minimises a *weighted* error:

$$
\sum_j \text{imatrix}_j \,(w_j - \hat w_j)^2
$$

Read it as: "rounding errors on weights that see big activations cost more." That's the *diagonal* of Day 102's GPTQ Hessian, used without GPTQ's off-diagonal error compensation; and the same intuition as AWQ's salient channels. It's cheap (one pass of calibration data), the file format doesn't change (the imatrix only influences which codes are chosen), and it matters most at 4 bits and below. The file records `quantize.imatrix.dataset` and `quantize.imatrix.chunks_count` so you can audit what calibrated it.

**i-quants** (`IQ1_S` … `IQ4_XS`, `IQ4_NL`) go further for 1.5–4 bits: they use non-uniform grids and lattice codebooks, where groups of 8 weights are encoded as an index into a table of good-quality points, plus importance-weighted search. Below about 3 bits llama.cpp requires an imatrix for them. They squeeze big models onto small devices; they also decode more slowly on some backends.

## Build (55 min)

The reference solution is [`labs/week_21/day_103_gguf_internals.py`](../../../labs/week_21/day_103_gguf_internals.py), the module is [`labs/week_21/gguf_tools.py`](../../../labs/week_21/gguf_tools.py) and the tests are [`labs/week_21/test_gguf_tools.py`](../../../labs/week_21/test_gguf_tools.py). The script downloads a community GGUF of SmolLM2-135M-Instruct (`bartowski/SmolLM2-135M-Instruct-GGUF`, the 105 MB Q4_K_M file) and runs in about 10 seconds after that:

```bash
uv run python labs/week_21/day_103_gguf_internals.py
```

Tomorrow you'll make your own GGUF from your model; today a third-party file is more instructive, because you have to work out how it was made from the file alone.

### Step 1 — The first 24 bytes (5 min)

```text
SmolLM2-135M-Instruct-Q4_K_M.gguf: 105,454,432 bytes
47 47 55 46 03 00 00 00 10 01 00 00 00 00 00 00 25 00 00 00 00 00 00 00
magic=b'GGUF' version=3 n_tensors=272 n_kv=37
```

**What just happened?** `47 47 55 46` is ASCII "GGUF". Then a little-endian `u32` version (3), a `u64` tensor count (`0x110` = 272) and a `u64` metadata count (`0x25` = 37). You've just read a GGUF header with a hex dump. Every parser starts here.

### Step 2 — Parse the metadata (15 min)

In `gguf_tools.py`, write `read_gguf(path)` with `struct.unpack` and three helpers: `_read(f, fmt)`, `_read_string(f)` (u64 length then bytes) and `_read_value(f, vtype)`, which handles the 11 scalar types with a lookup table of `struct` formats, strings, and arrays by recursion. Add a `skip_arrays_longer_than` option so the 49,152-token vocabulary doesn't flood your terminal. Print every key:

```text
  general.architecture                       'llama'
  general.name                               'Smollm2 135M 8k Lc100K Mix1 Ep2'
  general.size_label                         '135M'
  llama.block_count                          30
  llama.context_length                       8192
  llama.embedding_length                     576
  llama.feed_forward_length                  1536
  llama.attention.head_count                 9
  llama.attention.head_count_kv              3
  llama.rope.freq_base                       100000.0
  general.file_type                          15
  llama.vocab_size                           49152
  tokenizer.ggml.model                       'gpt2'
  tokenizer.ggml.tokens                      '<array of 49152>'
  tokenizer.ggml.merges                      '<array of 48900>'
  tokenizer.ggml.eos_token_id                2
  tokenizer.chat_template                    '{% for message in messages %}{% if loop.first and messages[0...'
  general.quantization_version               2
  quantize.imatrix.file                      '/models_out/SmolLM2-135M-Instruct-GGUF/SmolLM2-135M-Instruct.imatrix'
  quantize.imatrix.dataset                   '/training_dir/calibration_datav3.txt'
  quantize.imatrix.entries_count             210
  quantize.imatrix.chunks_count              141
```

(The reference prints all 37 keys; this is a selection.)

**What just happened?** This is `config.json`, `tokenizer.json` and the chat template in one place. Nine query heads but three key/value heads means grouped-query attention: each KV head serves three query heads, which cuts the KV cache by 3× (Day 107 will care). `general.file_type` 15 is llama.cpp's enum value for `MOSTLY_Q4_K_M`. The `quantize.imatrix.*` keys tell you this file was quantized with an importance matrix computed from 141 chunks of a calibration file, covering 210 Linear layers (7 per layer × 30 layers). That's provenance, and you should check it on any GGUF you download.

### Step 3 — The tensor table and the data section (10 min)

Continue parsing: for each tensor read the name, `n_dims`, the dims, the `ggml_type` and the offset. Then compute the data section start: the current position rounded up to `general.alignment` (32 if the key is absent).

```text
alignment=32  data section starts at byte 1,785,952 (1.7% of the file is header+metadata)

tensor                        ggml shape (ne0, ne1)  type       offset      bytes
token_embd.weight                      (576, 49152)  Q8_0            0 30,081,024
blk.0.attn_norm.weight                       (576,)   F32   30,081,024      2,304
blk.0.ffn_down.weight                   (1536, 576)  Q6_K   30,083,328    725,760
blk.0.ffn_gate.weight                   (576, 1536)  Q5_0   30,809,088    608,256
blk.0.ffn_up.weight                     (576, 1536)  Q5_0   31,417,344    608,256
blk.0.ffn_norm.weight                        (576,)   F32   32,025,600      2,304
blk.0.attn_k.weight                      (576, 192)  Q5_0   32,027,904     76,032
blk.0.attn_output.weight                 (576, 576)  Q5_0   32,103,936    228,096
blk.0.attn_q.weight                      (576, 576)  Q5_0   32,332,032    228,096
blk.0.attn_v.weight                      (576, 192)  Q8_0   32,560,128    117,504
output_norm.weight                           (576,)   F32  103,666,176      2,304
```

**What just happened?**

- The tokenizer metadata is most of the 1.7 MB header. The weights start at byte 1,785,952, a multiple of 32, and the script asserts every tensor offset is too.
- Shapes are in ggml order: `ffn_down` is `(1536, 576)` here and `[576, 1536]` in PyTorch. Byte counts follow from the block structs: `ffn_down` has 1536 × 576 / 256 = 3,456 `Q6_K` super-blocks of 210 bytes = 725,760 bytes.
- There's no `output.weight`: SmolLM2 ties its head to `token_embd`, which is `Q8_0` here.

Now summarise by type:

```text
type    tensors       params      MiB  bits/weight
Q5_0        166   78,077,952    51.19         5.50
Q8_0         15   29,859,840    30.26         8.50
Q6_K         14   12,386,304     9.69         6.56
Q4_K         16   14,155,776     7.59         4.50
F32          61       35,136     0.13        32.00
whole file: 6.17 bits per weight
```

A "4-bit" file at 6.17 bits per weight, in which only 16 of 272 tensors are actually `Q4_K`. Why?

### Step 4 — Explain the type mix (10 min)

Apply the two rules from Learn §5. First the recipe: `ffn_down` and `attn_v` get `Q6_K` in "more bits" layers and `Q4_K` elsewhere; the tied embedding gets the output head's `Q6_K`; everything else gets `Q4_K`. Then the shape rule: which tensors have rows that aren't a multiple of 256?

```text
2-D tensors with ne0 % 256 != 0: 181 (types: ['Q5_0', 'Q8_0'])
tensors stored as k-quants: 30, all of them: ['ffn_down']
```

**What just happened?** Only `ffn_down` has rows of 1536 = 6 × 256; every other weight's rows are 576 long. So `Q4_K` fell back to `Q5_0` (166 tensors) and `Q6_K` fell back to `Q8_0` (14 `attn_v` tensors plus `token_embd`). The file is bigger and *more* precise than its name suggests. Tomorrow, `llama-quantize` will print `WARNING: 180 of 272 tensor(s) required fallback quantization` when you make your own. (180, not 181: in that run `token_embd` gets `Q8_0` directly from the output-head rule rather than via fallback.)

One more puzzle: count which layers got `Q6_K` for `ffn_down` in this file and you'll find blocks 0, 1, 10, 13, 16 … rather than the 0, 1, 2, 5, 8 … the rule predicts. `llama-quantize` applies the rule by a counter in *file order*, and this file, made by an older converter, stores layers in string order (0, 1, 10, 11, …, 19, 2, 20, …). The GGUF you build tomorrow with the current converter is in numeric order and matches the rule exactly. Reading the file, not the documentation, is how you find this kind of thing.

> **In production.** The same 256 rule applies to big models, but most of them have hidden sizes like 4096 or 8192 that divide evenly, so fallbacks are rare. Where they bite is in models with unusual dimensions and in small draft models for speculative decoding (Day 108). A `_M` file of a model with odd dimensions is a different trade-off from the one the name promises.

### Step 5 — Decode Q8_0 and Q4_K by hand (15 min)

Write `quantize_q8_0` and `dequantize_q8_0` first: blocks of 32, `d = absmax / 127` stored as FP16, codes as int8. One trap: llama.cpp rounds halves away from zero (C's `roundf`), and NumPy's `np.round` rounds halves to even. To match the reference bytes exactly, use `sign(x) * floor(|x| + 0.5)`.

Then `dequantize_q4_k`: view the bytes as `[n_blocks, 144]`, read `d` and `dmin` as FP16, unpack the 12-byte `scales` field with the bit-twiddling in `_unpack_scale_min` (a direct port of `get_scale_min_k4` from `ggml-quants.c`) and apply $d \cdot sc_j \cdot q - d_{min} \cdot m_j$. The 128 code bytes are four chunks of 32 bytes; low nibbles belong to sub-block $2c$ and high nibbles to $2c+1$.

```text
blk.11.ffn_down.weight: 497,664 bytes -> (576, 1536), max |mine - gguf package| = 0.0
first super-block: d=0.000999 dmin=0.009293 scales(12B)=[235, 174, 249, 243, 164, 170, 182, 240, 129, 69, 237, 255]
HF weight (576, 1536) vs dequantized Q4_K: relative error 0.0754, SQNR 22.5 dB
```

**What just happened?**

- Your decoder matches the official `gguf` package bit for bit (maximum difference 0.0).
- Compare against the original BF16 weights from the Hugging Face checkpoint: relative error 0.075 (22.5 dB). On Day 101, INT4 g32 RTN on layer 0's `down_proj` gave 0.10 (19.9 dB); different layer, so treat the comparison as indicative. Q4_K does better at the *same* 4.5 bits per weight because it's asymmetric (it has a min, so it doesn't waste codes on one-sided groups) and because this file was quantized with an importance matrix and a search over scales, rather than plain absmax.
- Only `ffn_down` can be compared directly with the Hugging Face weights: the converter permutes the rows of `attn_q` and `attn_k` to match llama.cpp's rotary-embedding layout.

### Step 6 — Run the tests (5 min)

```bash
uv run pytest labs/week_21/test_gguf_tools.py -q
```

```text
...                                                                      [100%]
3 passed
```

The tests write a tiny GGUF with the official `gguf.GGUFWriter` (strings, arrays, F32 and Q8_0 tensors) and check your parser reads every field back, check your `quantize_q8_0` produces byte-identical blocks to `gguf.quants.quantize`, and pack a synthetic `Q4_K` super-block with known scales and codes and decode it both ways.

## Reflect (15 min)

### Check your understanding

1. Why does GGUF align tensor data to 32 bytes, and what does memory-mapping buy you when you start the model server?
2. Compute the bits per weight of `Q6_K` from its struct: 128 bytes of low 4-bit codes, 64 bytes of high 2-bit codes, 16 int8 sub-block scales and one FP16 `d`, for 256 weights.
3. A teammate says "Q4_K_M is a 4-bit format". Give two reasons that's misleading, using numbers from today.
4. You download a GGUF from the Hub. List three things in its metadata you'd check before using it in production.
5. How does an importance matrix differ from GPTQ, and what do they have in common?
6. Your model's hidden size is 2880. Which `Q4_K_M` tensors will fall back, and to what?

<details>
<summary>Answers</summary>

1. Aligned offsets let the runtime `mmap` the file and pass pointers straight to SIMD and GPU-upload code without copying or realigning. Memory-mapping means "loading" is nearly instant, pages are read on demand, and several processes serving the same file share one copy in the page cache.
2. $128 + 64 + 16 + 2 = 210$ bytes for 256 weights: $210 \times 8 / 256 = 6.5625$ bits per weight.
3. It's a *mix*: `attn_v`, `ffn_down` and the output head get 6-bit `Q6_K` in many layers, and norms stay F32. And even `Q4_K` costs 4.5 bits per weight with its scales. For SmolLM2 the fallbacks pushed the whole file to 6.17 bits per weight.
4. Any of: `general.architecture` and hyperparameters (does your runtime version support it?); `tokenizer.chat_template` (is it the template the model was trained with?); `general.file_type` and the per-tensor types; `quantize.imatrix.*` (calibrated on what?); `general.license`; and who produced the file, plus a checksum or signature (Day 114).
5. An imatrix keeps only the diagonal of the input statistics ($\text{mean}(x_j^2)$) and uses it to weight the rounding error when choosing scales; it doesn't move other weights to compensate. GPTQ uses the full $XX^\top$ and updates the remaining weights after each column. Both say "errors on weights that see large inputs matter more", and both need calibration data that looks like your traffic.
6. $2880 / 256 = 11.25$, so every tensor whose rows are 2880 long (`attn_q`, `attn_k`, `attn_v`, `ffn_gate`, `ffn_up` and the embedding/output) falls back: `Q4_K` → `Q5_0`, `Q6_K` → `Q8_0`. `ffn_down` and `attn_output` fall back too unless their row lengths (the MLP width and the attention output width) are multiples of 256.

</details>

### Journal prompt

GGUF and safetensors make opposite trade-offs: GGUF bundles everything (tokenizer, template, quant mix) into one file for one runtime family; safetensors stores plain tensors and leaves the rest to separate config files any framework can read. Which would you rather store in your model registry as the source of truth, and which would you ship to edge devices? Write down how you'd keep the two in sync and prove they came from the same training run.

### Study with NotebookLM

Add to your **Week 21** notebook: this session file; the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md); the [k-quants pull request](https://github.com/ggml-org/llama.cpp/pull/1684); the [llama.cpp quantize README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md).

Prompts:

- "Draw me the byte layout of a GGUF file with two metadata keys and one tensor, then ask me to compute the data-section offset."
- "Quiz me on the bits per weight of Q4_0, Q8_0, Q4_K and Q6_K, and make me derive each from its struct."
- "Explain how an importance matrix changes the choice of scale for one Q4_K sub-block, using a 4-weight example."

## Stretch goals (optional)

1. **Q6_K decoder.** Implement `dequantize_q6_k` (look at `dequantize_row_q6_K` in `ggml/src/ggml-quants.c`) and check it against the `gguf` package on `blk.0.ffn_down.weight`.
2. **GGUF diff.** Write `gguf_diff(a, b)` that lists metadata keys that differ and tensors whose types differ between two GGUF files. Run it on bartowski's file and the Q4_K_M you'll make tomorrow.
3. **Mix predictor.** Write a function that, given a model's `config.json` and a file type (`Q4_K_M`, `Q5_K_M`), predicts the type of every tensor including fallbacks, and test it against the files you generate on Day 104.

## Further reading

- ggml, [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md): the authoritative layout, value types and naming convention.
- Kawrakow, [k-quants pull request #1684](https://github.com/ggml-org/llama.cpp/pull/1684) (2023): the design and the perplexity–size trade-offs that motivated the mixes.
- llama.cpp, [`llama-quantize` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md): every file type and the `--imatrix` options.
- llama.cpp, [`llama-imatrix` README](https://github.com/ggml-org/llama.cpp/blob/master/tools/imatrix/README.md).
- Hugging Face, [GGUF on the Hub](https://huggingface.co/docs/hub/gguf): the in-browser metadata viewer and the `gguf` libraries.

## New terms

GGUF, metadata key–value pairs, tensor info (descriptor), alignment, memory mapping (`mmap`), ggml tensor order (`ne0`, `ne1`), block quant (`Q8_0`, `Q4_0`, `Q5_0`), k-quants, super-block, sub-block scale and min, quant mix / file type (`_S`, `_M`, `_L`), fallback quantization, importance matrix (imatrix), i-quants
