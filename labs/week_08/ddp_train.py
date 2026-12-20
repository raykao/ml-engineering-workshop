"""Day 39: real data-parallel training on CPU, two processes, gloo backend.

    uv run torchrun --nproc_per_node=2 --master_port 18211 labs/week_08/ddp_train.py

``torchrun`` starts one process per "device" (here: two CPU processes), gives each a RANK, and the
processes talk through a collective-communication library (NCCL on GPUs, **gloo** on CPU). The program
has two parts:

1. ``verify_gradient_averaging``: one step on a fixed global batch. Each rank sees half the batch. We
   check that DDP's gradients equal (a) the mean of the two per-rank gradients and (b) the gradient a single
   process would compute on the whole batch.
2. ``train``: a short training run with ``DistributedSampler``; afterwards we check that both ranks hold
   identical weights and report validation AUC.

Run without ``torchrun`` it falls back to a single process (world size 1) so the code path is testable.
"""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from labs.week_05.tabular import make_tabular_data
from labs.week_05.train import MLP, TabularDataset, predict_proba

OUT = Path(__file__).parent / "output"
GLOBAL_BATCH = 256


def setup() -> tuple[int, int]:
    """Join the process group; works under ``torchrun`` or as a plain single process."""
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "18210")
    dist.init_process_group(backend="gloo")
    torch.set_num_threads(max(1, 4 // dist.get_world_size()))  # same total CPU budget for any world size
    return dist.get_rank(), dist.get_world_size()


def flat_grad(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.grad.reshape(-1) for p in model.parameters()])


def verify_gradient_averaging(x: torch.Tensor, y: torch.Tensor, n_in: int, rank: int, world: int) -> dict:
    """Compare DDP's gradient with the by-hand average and with a single-process full-batch gradient."""
    torch.manual_seed(0)
    base = MLP(n_in, hidden=(64, 32))
    loss_fn = nn.BCEWithLogitsLoss()
    xb, yb = x[:GLOBAL_BATCH], y[:GLOBAL_BATCH]  # the same global batch on every rank
    shard = slice(rank, GLOBAL_BATCH, world)  # this rank's rows: rank, rank+world, ...

    ddp = DDP(copy.deepcopy(base))
    loss_fn(ddp(xb[shard]), yb[shard]).backward()  # DDP all-reduces (averages) during backward
    ddp_grad = flat_grad(ddp.module)

    local = copy.deepcopy(base)  # a plain model: gradient of this rank's shard only
    loss_fn(local(xb[shard]), yb[shard]).backward()
    gathered = [torch.zeros_like(ddp_grad) for _ in range(world)]
    dist.all_gather(gathered, flat_grad(local))
    mean_of_ranks = torch.stack(gathered).mean(0)

    full = copy.deepcopy(base)  # what one process would compute on the whole global batch
    loss_fn(full(xb), yb).backward()

    return {
        "per_rank_vs_each_other": float((gathered[0] - gathered[-1]).abs().max()),
        "ddp_vs_mean_of_rank_grads": float((ddp_grad - mean_of_ranks).abs().max()),
        "ddp_vs_single_process_full_batch": float((ddp_grad - flat_grad(full)).abs().max()),
    }


def train(data, rank: int, world: int, epochs: int = 8, seed: int = 0) -> dict:
    torch.manual_seed(seed)  # identical initial weights on every rank (DDP also broadcasts rank 0's)
    model = DDP(MLP(data.n_features, hidden=(64, 32), dropout=0.1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    dataset = TabularDataset(data.x_train, data.y_train)
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=seed)
    loader = DataLoader(dataset, batch_size=GLOBAL_BATCH // world, sampler=sampler)
    start = time.perf_counter()
    for epoch in range(epochs):
        sampler.set_epoch(epoch)  # a different shuffle each epoch, the same split of it across ranks
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
    seconds = time.perf_counter() - start

    flat = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    copies = [torch.zeros_like(flat) for _ in range(world)]
    dist.all_gather(copies, flat)
    p_val = predict_proba(model.module, data.x_val)
    return {
        "val_auc": float(roc_auc_score(data.y_val, p_val)),
        "seconds": round(seconds, 1),
        "weights_identical_across_ranks": all(torch.equal(copies[0], c) for c in copies),
        "steps_per_epoch": len(loader),
        "per_rank_batch": GLOBAL_BATCH // world,
    }


def main() -> None:
    rank, world = setup()
    data = make_tabular_data()
    x = torch.as_tensor(data.x_train)
    y = torch.as_tensor(data.y_train)

    check = verify_gradient_averaging(x, y, data.n_features, rank, world)
    result = train(data, rank, world)
    if rank == 0:
        summary = {"world_size": world, "backend": dist.get_backend(), "gradient_check": check, "training": result}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"ddp_result_world{world}.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
