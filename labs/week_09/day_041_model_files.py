# %% [markdown]
# # Day 41 — What is a model file?
#
# 1. Train a small PyTorch MLP and look at its `state_dict` (the weights, by name).
# 2. Save it with `torch.save` (pickle inside a zip) and look inside the file.
# 3. Show, with a *harmless* payload, that unpickling can run code.
# 4. Save the same weights as safetensors and parse the header by hand.

# %%
import pickle
import time
import zipfile
from pathlib import Path

import joblib
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from labs.week_09.model_files import (
    HarmlessPayload,
    describe_state_dict,
    pickle_imports,
    read_safetensors_header,
)
from labs.week_09.servable import FailureMLP, get_splits, mlp_predict_proba, train_mlp

OUT = Path(__file__).resolve().parent / "output" / "day41"
OUT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Weights are named tensors

# %%
splits = get_splits()
model, pre = train_mlp(splits)
state = model.state_dict()

print(f"{'name':<16}{'shape':<12}{'dtype':<9}{'params':>7}{'bytes':>8}")
for row in describe_state_dict(state):
    print(
        f"{row['name']:<16}{row['shape']!s:<12}{row['dtype']:<9}{row['params']:>7}{row['bytes']:>8}"
    )
total = sum(t.numel() for t in state.values())
print(f"total parameters: {total:,}  ({total * 4:,} bytes as float32)")

# %% [markdown]
# ## 2. `torch.save` writes a zip that contains a pickle

# %%
pt_path = OUT / "mlp.pt"
torch.save(state, pt_path)
print(f"{pt_path.name}: {pt_path.stat().st_size:,} bytes")
with zipfile.ZipFile(pt_path) as z:
    for info in z.infolist():
        print(f"  {info.filename:<28}{info.file_size:>8} bytes")
    pkl = z.read(next(n for n in z.namelist() if n.endswith("data.pkl")))
print("imports in data.pkl:", pickle_imports(pkl))

# The weights alone are not a model: loading needs the class definition (the architecture).
fresh = FailureMLP(in_features=state["net.0.weight"].shape[1])
fresh.load_state_dict(torch.load(pt_path, weights_only=True))
fresh.eval()
same = torch.allclose(
    torch.tensor(mlp_predict_proba(fresh, pre, splits.X_test[:100])),
    torch.tensor(mlp_predict_proba(model, pre, splits.X_test[:100])),
)
print("reloaded model gives identical predictions:", same)

# %% [markdown]
# ## 3. Pickle can run code (harmless demonstration)

# %%
marker = OUT / "I_WAS_WRITTEN_BY_A_PICKLE.txt"
marker.unlink(missing_ok=True)

blob = pickle.dumps(HarmlessPayload(marker))
print("what this pickle would import:", pickle_imports(blob))
print("marker exists before loading:", marker.exists())
pickle.loads(blob)
print("marker exists after pickle.loads:", marker.exists())
print("content:", marker.read_text())

# %%
# A "poisoned checkpoint": real weights plus one extra object that runs code when unpickled.
marker.unlink()
poisoned = OUT / "poisoned.pt"
torch.save({"state_dict": state, "notes": HarmlessPayload(marker)}, poisoned)

try:
    torch.load(poisoned, weights_only=True)  # the default since PyTorch 2.6
except pickle.UnpicklingError as exc:
    print("weights_only=True refused:", type(exc).__name__, "-", str(exc).splitlines()[0][:110])
print("marker exists after weights_only=True:", marker.exists())

torch.load(poisoned, weights_only=False)
print("marker exists after weights_only=False:", marker.exists())

# %%
# Same story for scikit-learn: joblib.dump / joblib.load are pickle.
marker.unlink()
skl_path = OUT / "innocent_looking_model.joblib"
joblib.dump({"model": "pretend this is a pipeline", "x": HarmlessPayload(marker)}, skl_path)
joblib.load(skl_path)
print("marker exists after joblib.load:", marker.exists())
marker.unlink()

# %% [markdown]
# ## 4. safetensors: a header and raw bytes

# %%
st_path = OUT / "mlp.safetensors"
save_file(state, st_path, metadata={"format": "pt", "task": "build-failure", "framework": "torch"})
print(f"{st_path.name}: {st_path.stat().st_size:,} bytes  (.pt was {pt_path.stat().st_size:,})")

n, header = read_safetensors_header(st_path)
print(f"header is {n} bytes of JSON; metadata = {header['__metadata__']}")
for name, info in header.items():
    if name != "__metadata__":
        print(f"  {name:<16}{info['dtype']:<5}{info['shape']!s:<12}offsets {info['data_offsets']}")

# %%
loaded = load_file(st_path)
print("round trip exact:", all(torch.equal(loaded[k], state[k]) for k in state))

# Lazy, per-tensor access: read one tensor without touching the rest of the file.
with safe_open(st_path, framework="pt") as f:
    first = f.get_tensor("net.0.bias")
    print("lazily loaded net.0.bias:", tuple(first.shape), "| keys:", len(list(f.keys())))

# There is nowhere to put code: values must be tensors.
try:
    save_file({"payload": HarmlessPayload(marker)}, OUT / "nope.safetensors")
except ValueError as exc:
    print("save_file refused a non-tensor:", type(exc).__name__)


# %%
# Loading cost: tiny here, but for a 14 GB LLM safetensors memory-maps and skips unpickling.
def timeit(fn, n=200):
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1000


print(
    f"torch.load(weights_only=True): {timeit(lambda: torch.load(pt_path, weights_only=True)):.2f} ms"
)
print(f"safetensors load_file:         {timeit(lambda: load_file(st_path)):.2f} ms")
