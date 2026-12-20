"""Day 39 (optional): FSDP2 ``fully_shard`` on CPU, two processes, gloo backend.

    uv run torchrun --nproc_per_node=2 --master_port 18212 labs/week_08/fsdp_demo.py

Shows what sharding *means*: after ``fully_shard`` every parameter is a ``DTensor`` of which each rank holds
only a slice, and the full tensor is rebuilt (all-gather) just in time for each forward/backward, then freed.
We check that a training step still gives the same loss as an un-sharded model.

This is a teaching demo on a toy model, run on CPU with gloo. FSDP is built for GPUs and NCCL; the
memory savings are only real where the model does not fit in one device.
"""

from __future__ import annotations

import copy
import os
import warnings

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import fully_shard

from labs.week_05.train import MLP


def main() -> None:
    # MLP.forward ends in squeeze(-1), a view; FSDP2 warns about it for in-place ops. We do none.
    warnings.filterwarnings("ignore", message="FSDP2-wrapped module")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.set_num_threads(2)

    torch.manual_seed(0)
    reference = MLP(32, hidden=(128, 64))
    model = copy.deepcopy(reference)
    for layer in model.net:
        if isinstance(layer, nn.Linear):
            fully_shard(layer)  # shard each Linear on its own: the "unit" that is gathered and freed
    fully_shard(model)

    total = sum(p.numel() for p in reference.parameters())
    local = sum(p.to_local().numel() for p in model.parameters())
    x, y = torch.randn(64, 32), torch.randint(0, 2, (64,)).float()
    loss_fn = nn.BCEWithLogitsLoss()

    # Same data on every rank, so every rank computes the same loss. (Real FSDP feeds each rank different data.)
    sharded_loss = loss_fn(model(x), y)
    sharded_loss.backward()
    reference_loss = loss_fn(reference(x), y)
    reference_loss.backward()

    first = next(model.parameters())
    full_grad = first.grad.full_tensor()  # a collective (all-gather): *every* rank must call it
    stats = torch.tensor([float(local), float(total)])
    gathered = [torch.zeros(2) for _ in range(world)]
    dist.all_gather(gathered, stats)
    if rank == 0:
        print(f"world size             : {world}")
        print(f"parameter type         : {type(first).__name__} (placements {first.placements})")
        print(f"params in the model    : {total:,}")
        print(f"params held by rank 0  : {local:,} ({local / total:.1%})")
        print(f"params held by rank 1  : {int(gathered[-1][0]):,}")
        print(f"loss sharded vs plain  : {sharded_loss.item():.6f} vs {reference_loss.item():.6f}")
        diff = (full_grad - next(reference.parameters()).grad).abs().max()
        print(f"grad of first weight   : max|sharded - plain| = {diff:.2e}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
