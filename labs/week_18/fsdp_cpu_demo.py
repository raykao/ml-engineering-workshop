"""FSDP2 (fully_shard) on CPU: a real 2-process sharded training run, small enough for a laptop.

Run it through torchrun, which starts one process per "device" and sets RANK / WORLD_SIZE:

    uv run torchrun --nproc_per_node 2 labs/week_18/fsdp_cpu_demo.py

The gloo backend stands in for NCCL (NVIDIA Collective Communications Library), so this exercises
the same code path a multi-GPU job uses: every rank holds half of each parameter, all-gathers a
layer's full weights just before using it, and reduce-scatters the gradients afterwards.
"""

import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard


def main() -> None:
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(0)  # identical initial weights on every rank
    model = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.ReLU(), torch.nn.Linear(256, 4))
    for layer in model:
        if isinstance(layer, torch.nn.Linear):
            fully_shard(layer)       # one FSDP unit per layer (like TRANSFORMER_BASED_WRAP)
    fully_shard(model)
    local = sum(p.to_local().numel() for p in model.parameters())
    total = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)  # optimizer state is sharded too
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(256, 64, generator=g), torch.randint(0, 4, (256,), generator=g)
    for step in range(20):
        idx = torch.arange(rank, 256, world)          # each rank sees a different data shard
        loss = torch.nn.functional.cross_entropy(model(x[idx]), y[idx])
        loss.backward()
        opt.step()
        opt.zero_grad()
        if step in (0, 19):
            print(f"rank {rank}/{world} step {step:2d}: holds {local} of {total} parameters, "
                  f"loss {loss.item():.4f}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
