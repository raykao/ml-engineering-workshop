# %% [markdown]
# # Day 107 - vLLM ideas you can run on a laptop: PagedAttention and continuous batching
#
# 1. KV-cache arithmetic: bytes per token for real model shapes, and how many tokens fit.
# 2. A discrete-time simulation (labs/week_22/paged_kv.py) of a server with a fixed KV
#    budget, comparing contiguous per-request reservation (pre-2023 servers) with paged
#    blocks (vLLM), at several block sizes and memory budgets.
# 3. Copy-on-write prefix sharing: n=4 parallel samples of one prompt.
# 4. Optional (VLLM=1, Docker, ~5-15 minutes on CPU): the real thing. Start vLLM's CPU image
#    with two LoRA adapters and call the base model and each adapter by name.
#
# Run: uv run python labs/week_22/day_107_paged_attention.py

# %%
from __future__ import annotations

import json
import os
import random
import subprocess
import time
from pathlib import Path

import httpx
from transformers import AutoConfig

from labs.week_22.paged_kv import PagedKVCache, Request, kv_bytes_per_token, simulate

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

# %% [markdown]
# ## 1. KV bytes per token = 2 (K and V) x layers x KV heads x head_dim x bytes per value

# %%
SHAPES = {}
for mid in ("HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"):
    c = AutoConfig.from_pretrained(mid)
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    SHAPES[mid.split("/")[1]] = (c.num_hidden_layers, c.num_key_value_heads, head_dim)
# Published configs (config.json on the Hugging Face Hub) for two common larger models:
SHAPES["Llama-3.1-8B"] = (32, 8, 128)
SHAPES["Llama-3.1-70B"] = (80, 8, 128)

print("| model | layers | KV heads | head_dim | KiB/token (BF16) | tokens in 1 GiB | in 40 GiB |")
print("|---|---:|---:|---:|---:|---:|---:|")
for name, (layers, kv_heads, hd) in SHAPES.items():
    b = kv_bytes_per_token(layers, kv_heads, hd, 2)
    print(
        f"| {name} | {layers} | {kv_heads} | {hd} | {b / 1024:.1f} | "
        f"{int(2**30 // b):,} | {int(40 * 2**30 // b):,} |"
    )

# %% [markdown]
# ## 2. Contiguous reservation vs paged blocks, same memory, same 300 requests

# %%
rng = random.Random(0)
WORKLOAD = [Request(f"r{i}", rng.randint(20, 400), rng.randint(10, 300)) for i in range(300)]
mean_need = sum(r.prompt_len + r.output_len for r in WORKLOAD) / len(WORKLOAD)
print(f"\nworkload: {len(WORKLOAD)} requests, mean final length {mean_need:.0f} tokens")

rows = []
for kv_tokens in (16_384, 46_592):
    for policy, bs in (("contiguous", None), ("paged", 8), ("paged", 16), ("paged", 32)):
        t0 = time.perf_counter()
        res = simulate(WORKLOAD, kv_tokens, block_size=bs or 16, policy=policy, max_model_len=2048)
        rows.append(
            {
                "kv_tokens": kv_tokens,
                "policy": policy if bs is None else f"paged/{bs}",
                "steps": res.steps,
                "mean_batch": round(res.mean_batch, 1),
                "peak_batch": res.peak_batch,
                "kv_util": round(res.mean_utilization, 3),
                "preemptions": res.preemptions,
                "sim_s": round(time.perf_counter() - t0, 2),
            }
        )

print(
    "\n| KV budget (tokens) | policy | decode steps | mean batch | peak batch | KV used | preemptions |"
)
print("|---:|---|---:|---:|---:|---:|---:|")
for r in rows:
    print(
        f"| {r['kv_tokens']:,} | {r['policy']} | {r['steps']:,} | {r['mean_batch']} | "
        f"{r['peak_batch']} | {r['kv_util']:.1%} | {r['preemptions']} |"
    )

# %% [markdown]
# ## 3. Parallel sampling with copy-on-write: four continuations of one 100-token prompt

# %%
kv = PagedKVCache(num_blocks=64, block_size=16)
kv.add_sequence("s0", 100)  # 7 blocks: 6 full + 1 holding 4 tokens
for i in range(1, 4):
    kv.fork("s0", f"s{i}")
shared = 64 - kv.alloc.num_free
for _ in range(20):
    for i in range(4):
        kv.append_token(f"s{i}")
used = 64 - kv.alloc.num_free
print(f"\nafter fork: {shared} physical blocks for 4 x 100-token sequences (no copies)")
print(f"after 20 tokens each: {used} blocks, {len(kv.copies)} copy-on-write block copies")
print(f"without sharing: {4 * kv.blocks_needed(120)} blocks")

# %% [markdown]
# ## 4. Optional: vLLM's CPU backend with two LoRA adapters (VLLM=1)

# %%
VLLM_IMAGE = os.environ.get("VLLM_IMAGE", "vllm/vllm-openai-cpu:v0.35.0-x86_64")
CONTAINER = "mlw-m06-vllm"


def make_adapters(root: Path) -> dict[str, Path]:
    """Two rank-8 LoRA adapters: 'identity' (B = 0, so output = base) and 'noisy' (random B)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    paths = {}
    for name, std in (("identity", 0.0), ("noisy", 0.2)):
        torch.manual_seed(0)
        base = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
        cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
        model = get_peft_model(base, cfg)
        for n, p in model.named_parameters():
            if "lora_B" in n:
                torch.nn.init.normal_(p, std=std) if std else torch.nn.init.zeros_(p)
        paths[name] = root / name
        model.save_pretrained(paths[name])
    return paths


def run_vllm() -> dict:
    from openai import APIConnectionError, APIStatusError, OpenAI

    from labs.week_21.llamacpp import free_port

    adapters = make_adapters(OUT / "lora")
    port = free_port(18660, 18699)
    hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    subprocess.run(["docker", "rm", "-f", CONTAINER], check=False, capture_output=True)
    cmd = [
        "docker", "run", "-d", "--name", CONTAINER,
        "-p", f"127.0.0.1:{port}:8000", "--shm-size", "2g",
        "-e", "HF_HUB_OFFLINE=1", "-e", "VLLM_CPU_KVCACHE_SPACE=1",
        "-v", f"{hf_cache}:/root/.cache/huggingface",
        "-v", f"{OUT / 'lora'}:/lora:ro",
        VLLM_IMAGE,
        "HuggingFaceTB/SmolLM2-135M-Instruct", "--served-model-name", "smollm2",
        "--max-model-len", "2048", "--enable-lora", "--max-loras", "2", "--max-lora-rank", "8",
        "--lora-modules", *(f"{n}=/lora/{n}" for n in adapters),
        # skip torch.compile/graph capture: minutes of start-up on a CPU for a 2-minute demo
        "--enforce-eager",
    ]  # fmt: skip
    print(" ".join(cmd))
    subprocess.run(cmd, check=True, capture_output=True)
    base = f"http://127.0.0.1:{port}"
    report: dict = {}
    try:
        t0 = time.perf_counter()
        client = OpenAI(base_url=f"{base}/v1", api_key="x", max_retries=0, timeout=600)
        while time.perf_counter() - t0 < float(os.environ.get("VLLM_TIMEOUT", "1800")):
            try:
                report["models"] = [m.id for m in client.models.list().data]
                break
            except (APIConnectionError, APIStatusError):
                time.sleep(5)
        else:
            raise TimeoutError("vLLM did not become ready")
        report["startup_s"] = round(time.perf_counter() - t0, 1)
        logs = subprocess.run(
            ["docker", "logs", CONTAINER], check=False, capture_output=True, text=True
        )
        report["kv_line"] = next(
            (ln.split("] ", 1)[1] for ln in logs.stderr.splitlines() + logs.stdout.splitlines()
             if "KV cache size" in ln), None,
        )  # fmt: skip
        msgs = [{"role": "user", "content": "Name three primary colors."}]
        for model in report["models"]:
            r = client.chat.completions.create(
                model=model, messages=msgs, temperature=0, max_tokens=24
            )
            report[model] = r.choices[0].message.content
        metrics = httpx.get(f"{base}/metrics").text
        report["metrics"] = [
            ln for ln in metrics.splitlines()
            if ln.startswith(("vllm:kv_cache_usage_perc", "vllm:num_requests_running",
                              "vllm:num_requests_waiting", "vllm:prefix_cache_hits_total"))
        ]  # fmt: skip
    finally:
        subprocess.run(["docker", "rm", "-f", CONTAINER], check=False, capture_output=True)
    return report


if os.environ.get("VLLM"):
    vllm_report = run_vllm()
    print(json.dumps(vllm_report, indent=2))
    (OUT / "day107_vllm.json").write_text(json.dumps(vllm_report, indent=2))
else:
    print("\nvLLM part skipped (set VLLM=1 to run it; needs Docker and ~5-15 min on CPU)")

(OUT / "day107_sim.json").write_text(json.dumps(rows, indent=2))
