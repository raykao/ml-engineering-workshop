# %% [markdown]
# # Day 23 — PyTorch fundamentals: tensors, devices, autograd, `nn.Module`
#
#     uv run python labs/week_05/day_023_pytorch_fundamentals.py

# %%
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn

from labs.week_05.tabular import make_tabular_data
from labs.week_05.torch_basics import (
    LogisticNet,
    count_parameters,
    fit_logistic_lbfgs,
    pick_device,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
print("torch", torch.__version__)

# %% [markdown]
# ## Step 1 — Tensors: shape, dtype, device

# %%
x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print("shape", tuple(x.shape), "dtype", x.dtype, "device", x.device)
print("ints default to:", torch.tensor([1, 2, 3]).dtype, "| floats default to:", torch.tensor([1.0]).dtype)

a = np.arange(6, dtype=np.float32).reshape(2, 3)
t = torch.from_numpy(a)          # shares memory with the NumPy array
a[0, 0] = 99.0
print("from_numpy shares memory:", t[0, 0].item() == 99.0)
t2 = torch.tensor(a)             # copies
a[0, 0] = -1.0
print("torch.tensor copies:     ", t2[0, 0].item() == 99.0)

v = torch.arange(12).reshape(3, 4)
print("view shares storage:", v.view(4, 3).data_ptr() == v.data_ptr(),
      "| transpose is a non-contiguous view:", v.T.is_contiguous() is False)
try:
    v.T.view(12)
except RuntimeError as err:
    print("view on non-contiguous tensor fails ->", str(err).splitlines()[0][:70], "...")
print("reshape copies when it must:", v.T.reshape(12).shape)

# %% [markdown]
# ## Step 2 — Broadcasting and the shape rule (Day 3, now with tensors)

# %%
batch = torch.randn(32, 5)
mean = batch.mean(dim=0)                  # (5,)
centered = batch - mean                   # (32, 5) - (5,) -> (32, 5)
print("centered mean ~ 0:", centered.mean(dim=0).abs().max().item() < 1e-6)
col = torch.randn(32)
try:
    batch - col                           # (32, 5) - (32,) -> aligns 5 with 32: error
except RuntimeError as err:
    print("shape bug ->", err)
print("fix with col[:, None]:", (batch - col[:, None]).shape)

# %% [markdown]
# ## Step 3 — Devices

# %%
device = pick_device()
print("selected device:", device, "| cuda available:", torch.cuda.is_available(),
      "| mps available:", torch.backends.mps.is_available())
big = torch.randn(2048, 2048, device=device)
start = time.perf_counter()
for _ in range(5):
    big @ big
elapsed = (time.perf_counter() - start) / 5
print(f"2048x2048 matmul on {device}: {elapsed * 1000:.0f} ms "
      f"({2 * 2048**3 / elapsed / 1e9:.0f} GFLOP/s)")

# %% [markdown]
# ## Step 4 — Autograd

# %%
w = torch.tensor([2.0, -1.0], requires_grad=True)
xv = torch.tensor([3.0, 4.0])
loss = ((w * xv).sum() - 1.0) ** 2        # (6 - 4 - 1)^2 = 1
print("grad_fn:", loss.grad_fn.name(), "| is_leaf:", w.is_leaf)
loss.backward()
print("d loss/dw =", w.grad.tolist(), "(analytic: 2*(w.x-1)*x = [6, 8])")
loss2 = ((w * xv).sum() - 1.0) ** 2
loss2.backward()
print("second backward() accumulates:", w.grad.tolist())
w.grad.zero_()
with torch.no_grad():
    y = (w * xv).sum()
print("under no_grad, requires_grad =", y.requires_grad)
print("detach cuts the graph:", (w * xv).detach().requires_grad is False)

# %% [markdown]
# ## Step 5 — `nn.Module`

# %%
class TinyMLP(nn.Module):
    def __init__(self, n_in: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


model = TinyMLP(36, 16)
print(model)
for name, p in model.named_parameters():
    print(f"  {name:<12} {tuple(p.shape)!s:<10} requires_grad={p.requires_grad}")
print("total parameters:", count_parameters(model), "(Day 21 formula: 36*16+16+16+1 = 609)")

state = model.state_dict()
print("state_dict keys:", list(state))
torch.save(state, OUT / "day_023_tinymlp.pt")
clone = TinyMLP(36, 16)
clone.load_state_dict(torch.load(OUT / "day_023_tinymlp.pt", weights_only=True))
probe = torch.randn(4, 36)
print("round-trip gives identical outputs:", torch.equal(model(probe), clone(probe)))

model.train()
dropout_model = nn.Sequential(nn.Dropout(0.5))
dropout_model.train()
print("train mode zeroes ~half:", (dropout_model(torch.ones(1000)) == 0).float().mean().item())
dropout_model.eval()
print("eval mode is identity:  ", torch.equal(dropout_model(torch.ones(5)), torch.ones(5)))

# %% [markdown]
# ## Step 6 — Day 10's logistic regression, as an `nn.Module`

# %%
data = make_tabular_data(engineered=False)
net = fit_logistic_lbfgs(data.x_train, data.y_train)
assert isinstance(net, LogisticNet)
with torch.no_grad():
    p_torch = torch.sigmoid(net(torch.as_tensor(data.x_val))).numpy()
sk = LogisticRegression(alpha=1e-6, max_iter=5000).fit(data.x_train, data.y_train)
p_sk = sk.predict_proba(data.x_val)[:, 1]
print(f"validation ROC-AUC  torch: {roc_auc_score(data.y_val, p_torch):.4f}   "
      f"sklearn: {roc_auc_score(data.y_val, p_sk):.4f}")
print(f"max |p_torch - p_sklearn| = {np.abs(p_torch - p_sk).max():.4f}")
top = np.argsort(-np.abs(sk.coef_.ravel()))[:3]
for i in top:
    print(f"  {data.feature_names[i]:<28} sklearn {sk.coef_[0, i]:+.3f}   "
          f"torch {net.linear.weight[0, i].item():+.3f}")
