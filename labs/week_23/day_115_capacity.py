# %% [markdown]
# # Day 115 - Cost and capacity planning: tokens/s per dollar, GPU selection, batching economics
#
# Everything here is first-order arithmetic from labs/week_23/capacity.py, fed with live Azure
# retail prices (falling back to a dated snapshot when offline) and calibrated against what you
# measured on this machine in Weeks 21 and 22.
# Run: uv run python labs/week_23/day_115_capacity.py   (seconds; one HTTPS call)

# %%
from __future__ import annotations

import json
from pathlib import Path

import httpx

from labs.week_23 import capacity as cap

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
ROOT = HERE.parent
REGION = "eastus2"

# VM SKU -> (accelerator key in cap.GPUS, accelerators per VM). CPU SKUs map to None.
SKUS = {
    "Standard_D4s_v5": (None, 0),
    "Standard_D16s_v5": (None, 0),
    "Standard_NC4as_T4_v3": ("T4", 1),
    "Standard_NV36ads_A10_v5": ("A10", 1),
    "Standard_NC24ads_A100_v4": ("A100-80GB-PCIe", 1),
    "Standard_NC40ads_H100_v5": ("H100-NVL", 1),
    "Standard_ND96isr_H100_v5": ("H100-SXM", 8),
    "Standard_ND96isr_H200_v5": ("H200", 8),
}
# Pay-as-you-go Linux $/hour in eastus2 from the Azure Retail Prices API on 2026-12-19.
SNAPSHOT = {
    "date": "2026-12-19",
    "on_demand": {
        "Standard_D4s_v5": 0.192,
        "Standard_D16s_v5": 0.768,
        "Standard_NC4as_T4_v3": 0.526,
        "Standard_NV36ads_A10_v5": 3.2,
        "Standard_NC24ads_A100_v4": 3.673,
        "Standard_NC40ads_H100_v5": 6.98,
        "Standard_ND96isr_H100_v5": 98.32,
        "Standard_ND96isr_H200_v5": 84.8,
    },
}


def azure_prices() -> tuple[dict[str, float], dict[str, float], str]:
    """On-demand and spot Linux $/h per SKU from the public, unauthenticated Retail Prices API."""
    flt = (
        f"serviceName eq 'Virtual Machines' and armRegionName eq '{REGION}' "
        "and priceType eq 'Consumption' and ("
        + " or ".join(f"armSkuName eq '{s}'" for s in SKUS)
        + ")"
    )
    try:
        r = httpx.get(
            "https://prices.azure.com/api/retail/prices",
            params={"$filter": flt, "api-version": "2023-01-01-preview"},
            timeout=20,
        )
        r.raise_for_status()
        on_demand: dict[str, float] = {}
        spot: dict[str, float] = {}
        for item in r.json()["Items"]:
            if "Windows" in item["productName"] or "Low Priority" in item["skuName"]:
                continue
            target = spot if item["skuName"].endswith("Spot") else on_demand
            target[item["armSkuName"]] = item["retailPrice"]
        if set(on_demand) == set(SKUS):
            return on_demand, spot, "live Azure Retail Prices API"
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        print("price API unavailable:", exc)
    return SNAPSHOT["on_demand"], {}, f"snapshot {SNAPSHOT['date']}"


on_demand, spot, source = azure_prices()
print(f"Prices ({REGION}, Linux, $/h) from {source}:")
for sku in SKUS:
    print(f"  {sku:26s} {on_demand[sku]:8.3f}  spot {spot.get(sku, float('nan')):8.3f}")
report: dict = {"price_source": source, "on_demand": on_demand, "spot": spot}

# %% [markdown]
# ## 1. Calibrate the model on what you measured: decode is a memory-bandwidth problem
#
# Single-stream decode reads (nearly) every weight once per token, so size x tokens/s is the
# memory bandwidth you actually achieved. Day 105 measured each GGUF on this CPU.

# %%
matrix = json.loads((ROOT / "week_21" / "output" / "day105_matrix.json").read_text())
print(f"\n{'variant':14s} {'MiB':>7s} {'tg tok/s':>9s} {'effective GB/s':>15s}")
calib = []
for row in matrix:
    gbs = cap.effective_bandwidth_gbs(row["MiB"] * 2**20, row["tg_tps"])
    calib.append({"variant": row["variant"], "MiB": row["MiB"], "tg_tps": row["tg_tps"],
                  "effective_gbs": round(gbs, 1)})  # fmt: skip
    print(f"{row['variant']:14s} {row['MiB']:7.1f} {row['tg_tps']:9.1f} {gbs:15.1f}")
report["cpu_calibration"] = calib
print("Smaller files decode faster but not proportionally: at 135M params the fixed per-token")
print("overheads (dequantisation, the 49k-vocab output layer, thread sync) dominate.")

# %% [markdown]
# ## 2. GPU selection for Llama-3.1-8B: does it fit, how much KV, how fast, what per token?

# %%
M = cap.LLAMA31_8B
CTX = 4096
# No FP8 tensor cores before Ada/Hopper (compute capability 8.9); vLLM runs FP8 checkpoints there
# as weight-only W8A16 with FP8 Marlin kernels, so memory shrinks but compute stays 16-bit.
NO_FP8_CORES = {"T4", "A10", "A100-80GB-PCIe"}
EFF = 0.6  # real engines reach roughly 50-70% of roofline; calibrate with your own benchmark
kv_tok = M.kv_bytes_per_token(2.0)
print(f"\n{M.name}: KV cache {kv_tok / 2**10:.0f} KiB/token (BF16), {kv_tok * CTX / 2**30:.2f} GiB "
      f"per {CTX}-token sequence")  # fmt: skip
rows = []
for sku, (gpu, n) in SKUS.items():
    if gpu is None:
        continue
    acc = cap.GPUS[gpu]
    price_per_gpu = on_demand[sku] / n
    for fmt, bits in (("BF16", 16), ("FP8", 8), ("INT4", 4.5)):
        w = cap.weight_bytes(M.params, bits)
        kv = cap.kv_cache_tokens(acc.memory_gib * cap.GIB, w, kv_tok, utilisation=0.9)
        seqs = cap.max_concurrent_sequences(kv, CTX)
        row = {"sku": sku, "gpu": gpu, "format": fmt, "weights_gib": round(w / cap.GIB, 1),
               "gpu_price_h": round(price_per_gpu, 3), "kv_tokens": kv, "max_seqs_4k": seqs}  # fmt: skip
        if seqs == 0:
            row.update(fits=False, note="does not fit")
        else:
            b = min(seqs, 64)
            tps1 = cap.decode_tokens_per_second(acc, w, 1, CTX // 2, kv_tok, M.params, EFF)
            tpsb = cap.decode_tokens_per_second(acc, w, b, CTX // 2, kv_tok, M.params, EFF)
            row.update(
                note="FP8 weights, 16-bit compute (W8A16 Marlin)"
                if fmt == "FP8" and gpu in NO_FP8_CORES
                else "",
                fits=True,
                batch=b,
                tps_b1=round(tps1),
                tps_batch=round(tpsb),
                tpot_ms_batch=round(1000 * b / tpsb, 1),
                usd_per_m_b1=round(cap.cost_per_million_tokens(price_per_gpu, tps1), 2),
                usd_per_m_batch=round(cap.cost_per_million_tokens(price_per_gpu, tpsb), 3),
                tps_per_usd=round(cap.tokens_per_second_per_dollar(price_per_gpu, tpsb)),
                critical_batch=round(cap.critical_batch(acc, w, M.params)),
            )
        rows.append(row)
report["gpu_selection"] = rows
hdr = (f"{'GPU':15s} {'fmt':5s} {'W GiB':>6s} {'$/h':>6s} {'KV tok':>8s} {'seqs':>5s} {'B':>3s} "
       f"{'tok/s@1':>8s} {'tok/s@B':>8s} {'TPOT':>6s} {'$/M@1':>7s} {'$/M@B':>7s} {'tok/s/$':>8s}")  # fmt: skip
print("\n" + hdr)
for r in rows:
    if not r["fits"]:
        print(
            f"{r['gpu']:15s} {r['format']:5s} {r['weights_gib']:6.1f} {r['gpu_price_h']:6.2f}  {r['note']}"
        )
        continue
    print(f"{r['gpu']:15s} {r['format']:5s} {r['weights_gib']:6.1f} {r['gpu_price_h']:6.2f} "
          f"{r['kv_tokens']:8d} {r['max_seqs_4k']:5d} {r['batch']:3d} {r['tps_b1']:8d} "
          f"{r['tps_batch']:8d} {r['tpot_ms_batch']:6.1f} {r['usd_per_m_b1']:7.2f} "
          f"{r['usd_per_m_batch']:7.3f} {r['tps_per_usd']:8d} {r['note']}")  # fmt: skip

# %% [markdown]
# ## 3. Batching economics on one H100 NVL, BF16: throughput, latency and the SLO wall

# %%
acc = cap.GPUS["H100-NVL"]
price = on_demand["Standard_NC40ads_H100_v5"]
w = cap.weight_bytes(M.params, 16)
seqs = cap.max_concurrent_sequences(cap.kv_cache_tokens(acc.memory_gib * cap.GIB, w, kv_tok), CTX)
TPOT_SLO_MS = 50
print(f"\nH100 NVL, {M.name} BF16, context {CTX // 2} tokens avg; KV room for {seqs} x {CTX}; "
      f"TPOT SLO {TPOT_SLO_MS} ms")  # fmt: skip
print(f"{'batch':>5s} {'tok/s':>7s} {'TPOT ms':>8s} {'$/M tok':>8s} {'bound':>8s} {'SLO':>4s}")
sweep = []
for b in (1, 2, 4, 8, 16, 32, 64, 128, 256):
    if b > seqs:
        print(f"{b:5d}   KV cache full: the scheduler queues or preempts")
        sweep.append({"batch": b, "kv_full": True})
        continue
    step = cap.decode_step_seconds(acc, w, b, CTX // 2, kv_tok, M.params, EFF)
    mem_s = (w + b * (CTX // 2) * kv_tok) / (acc.bandwidth_gbs * 1e9)
    flop_s = 2 * M.params * b / (acc.dense_tflops_16 * 1e12)
    tps = b / step
    ok = step * 1000 <= TPOT_SLO_MS
    sweep.append({"batch": b, "tps": round(tps), "tpot_ms": round(step * 1000, 1),
                  "usd_per_m": round(cap.cost_per_million_tokens(price, tps), 3),
                  "bound": "memory" if mem_s >= flop_s else "compute", "slo_ok": ok})  # fmt: skip
    s = sweep[-1]
    print(f"{b:5d} {s['tps']:7d} {s['tpot_ms']:8.1f} {s['usd_per_m']:8.3f} {s['bound']:>8s} "
          f"{'yes' if ok else 'NO':>4s}")  # fmt: skip
report["batching_sweep"] = sweep
print("KV reads grow with batch x context, so long contexts hit the bandwidth wall long before the")
print(f"weights-only critical batch ({cap.critical_batch(acc, w, M.params):.0f}) is reached.")

# %% [markdown]
# ## 4. Capacity plan from a measured benchmark (Day 110): replicas and monthly cost

# %%
day110 = json.loads((ROOT / "week_22" / "output" / "day110_report.json").read_text())
best = max(day110["servers"]["llama-server Q4_K_M"]["sweep"], key=lambda r: r["goodput_req_per_s"])
per_replica = best["goodput_req_per_s"]  # requests/s that met the TTFT and TPOT SLOs
cpu_sku = "Standard_D4s_v5"  # Day 110 ran llama-server with 4 threads: one 4-vCPU VM's worth
peak_rps = 20.0
n = cap.replicas_needed(peak_rps, per_replica, headroom=0.7)
monthly = n * on_demand[cpu_sku] * 730
plan = {"measured_goodput_req_per_s": per_replica, "concurrency": best["concurrency"],
        "slo": day110["slo"], "peak_rps": peak_rps, "headroom": 0.7, "replicas": n,
        "sku": cpu_sku, "usd_month_on_demand": round(monthly),
        "usd_month_spot": round(n * spot[cpu_sku] * 730) if cpu_sku in spot else None,
        "usd_per_m_output_tokens": round(cap.cost_per_million_tokens(
            on_demand[cpu_sku], best["output_tok_per_s"]), 2)}  # fmt: skip
report["replica_plan"] = plan
print(f"\nSmolLM2-135M Q4_K_M, {cpu_sku}: goodput {per_replica} req/s at concurrency "
      f"{best['concurrency']} (SLO {day110['slo']}) -> {n} replicas for {peak_rps} req/s at 70% "
      f"headroom = ${monthly:,.0f}/month on demand, spot ${plan['usd_month_spot']}/month")  # fmt: skip
print(
    f"Output tokens cost ${plan['usd_per_m_output_tokens']}/M at the measured "
    f"{best['output_tok_per_s']} tok/s per replica."
)

(OUT / "day115_capacity.json").write_text(json.dumps(report, indent=2))
print("\nwrote", (OUT / "day115_capacity.json").relative_to(ROOT.parent))
