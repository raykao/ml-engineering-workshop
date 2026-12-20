# %% [markdown]
# # Day 31 — Convolutional neural networks (CNNs) for images
#
#     uv run python labs/week_07/day_031_cnn.py
#
# Trains a small CNN and a parameter-matched MLP on a 12,000-image FashionMNIST subset
# (about 1-2 minutes on a laptop CPU; the dataset downloads once into ~/.cache).

# %%
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from labs.week_05.compare import set_threads
from labs.week_05.train import seed_everything
from labs.week_07.vision import (
    CLASSES,
    FlatMLP,
    SmallCNN,
    accuracy,
    conv_output_size,
    load_fashion,
    receptive_field,
    shift_images,
    train_classifier,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
set_threads(4)

# %% [markdown]
# ## Step 1 — Shape arithmetic before any training

# %%
n = 28
for name, kernel, stride, pad in [("conv1 3x3 pad 1", 3, 1, 1), ("pool 2x2", 2, 2, 0),
                                  ("conv2 3x3 pad 1", 3, 1, 1), ("pool 2x2", 2, 2, 0)]:
    n = conv_output_size(n, kernel, stride, pad)
    print(f"after {name:<16}: {n}x{n}")
print("receptive field of one unit after conv2 + pool:",
      receptive_field([(3, 1), (2, 2), (3, 1), (2, 2)]), "pixels")

cnn, mlp = SmallCNN(), FlatMLP()


def count(m):
    return sum(p.numel() for p in m.parameters())


print(f"\nparameters: CNN {count(cnn):,}  |  MLP {count(mlp):,}")
print("conv1 weights:", tuple(cnn.conv1.weight.shape), "-> 16 filters, each 1x3x3 =",
      cnn.conv1.weight[0].numel(), "weights shared across all 28x28 positions")

# %% [markdown]
# ## Step 2 — Train both models

# %%
data = load_fashion()
print(f"\ntrain {tuple(data.x_train.shape)}, test {tuple(data.x_test.shape)}")
results = {}
for name, model in [("MLP", mlp), ("CNN", cnn)]:
    seed_everything(0)
    model = type(model)()
    h = train_classifier(model, data, epochs=4)
    results[name] = model
    curve = " -> ".join(f"{a:.3f}" for a in h.test_acc)
    print(f"{name}: test accuracy by epoch {curve}   ({h.seconds:.0f}s)")

# %% [markdown]
# ## Step 3 — Does the network understand "where"? Shift the test images

# %%
print("\ntest accuracy when every test image is shifted right by k pixels:")
print(f"{'k':>3} {'MLP':>7} {'CNN':>7}")
for k in (0, 1, 2, 3, 4):
    xs = shift_images(data.x_test, k, 0)
    print(f"{k:>3} {accuracy(results['MLP'], xs, data.y_test):>7.3f} {accuracy(results['CNN'], xs, data.y_test):>7.3f}")

# %% [markdown]
# ## Step 4 — Augmentation as a way to teach invariance

# %%
seed_everything(0)
aug = SmallCNN()
h = train_classifier(aug, data, epochs=4, max_shift=3)
print(f"\nCNN trained with random shifts of up to 3 px ({h.seconds:.0f}s):")
for k in (0, 2, 4):
    xs = shift_images(data.x_test, k, 0)
    print(f"  shift {k}: plain CNN {accuracy(results['CNN'], xs, data.y_test):.3f}  "
          f"augmented CNN {accuracy(aug, xs, data.y_test):.3f}")

# %% [markdown]
# ## Step 5 — What did the first layer learn? Plot filters and feature maps

# %%
cnn = results["CNN"]
w = cnn.conv1.weight.detach()
fig, axes = plt.subplots(2, 8, figsize=(10, 2.8))
for ax, filt in zip(axes.flat, w, strict=True):
    ax.imshow(filt[0], cmap="coolwarm", vmin=-w.abs().max(), vmax=w.abs().max())
    ax.axis("off")
fig.suptitle("16 learned 3x3 filters of conv1")
fig.tight_layout()
fig.savefig(OUT / "day_031_filters.png", dpi=110)

img = data.x_test[:1]
with torch.no_grad():
    maps = torch.relu(cnn.conv1(img))[0]
fig, axes = plt.subplots(2, 9, figsize=(11, 2.8))
axes[0, 0].imshow(img[0, 0], cmap="gray")
axes[0, 0].set_title(CLASSES[int(data.y_test[0])], fontsize=8)
for ax in axes.flat:
    ax.axis("off")
for ax, m in zip(list(axes.flat)[1:], maps, strict=False):
    ax.imshow(m, cmap="viridis")
fig.tight_layout()
fig.savefig(OUT / "day_031_feature_maps.png", dpi=110)
print(f"\nplots written to {OUT}")
