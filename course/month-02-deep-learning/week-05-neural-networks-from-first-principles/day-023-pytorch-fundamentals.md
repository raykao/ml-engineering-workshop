# Day 23 — PyTorch fundamentals: tensors, devices, autograd, `nn.Module`

> **Month 2 · Week 5 · Session 23 of 120** · ~2 hours
> **Prerequisites:** Day 22 (autograd: the graph, `backward()`, accumulation), Day 3 (NumPy arrays, broadcasting, views and copies), Day 21 (layers and parameter counts)
> **You will leave with:** fluency in the four PyTorch ideas everything else is built from (tensors, devices, autograd, `nn.Module`), plus Day 10's logistic regression re-implemented as an `nn.Module` that matches scikit-learn

## Learning objectives

- **Create and manipulate** tensors, and predict their shape, **dtype** (data type) and device after an operation.
- **Distinguish** views from copies, and tensors that share memory with NumPy from ones that don't.
- **Use** autograd correctly: `requires_grad`, `backward()`, gradient accumulation, `zero_grad`, `no_grad`, `detach`.
- **Write** an `nn.Module`, inspect its parameters, and save and load a `state_dict` safely.
- **Reproduce** a scikit-learn logistic regression in PyTorch and explain why the coefficients differ slightly.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 22 |
| 0:10–0:50 | Learn | What PyTorch is; tensors; devices; autograd in practice; `nn.Module`; the training idiom |
| 0:50–1:45 | Build | Tour the four ideas in code, then rebuild logistic regression as a module |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. In your autograd engine, why do gradients use `+=` rather than `=`?
2. A dense layer `Z = X @ W + b` has `X` of shape `(32, 10)`. What shape is `dL/dW` if `W` is `(10, 4)`?
3. What did the tensor version of the training loop gain over the scalar `Value` version, and what did it *not* change?
4. For sigmoid plus binary cross-entropy, what is `dL/dz`?

<details>
<summary>Answers</summary>

1. A value used in several places receives gradient from each use, and the contributions add (multivariable chain rule). Assignment would keep only the last one.
2. `(10, 4)`: the gradient of a parameter has the shape of the parameter (`Xᵀ @ dL/dZ`).
3. About a thousand times the speed, because one tensor operation replaces tens of thousands of scalar Python operations. It did not change the mathematics: the same graph, local derivatives and reverse accumulation.
4. `p − y`: the prediction error.

</details>

## Learn (40 min)

### 1. What PyTorch is

**PyTorch** is the dominant open-source deep learning framework (Hugging Face, most research code, and the model checkpoints you'll download in Month 4 are all PyTorch). It gives you five things:

1. **Tensors**: n-dimensional arrays (Day 3) that can live on a CPU or an accelerator.
2. **Autograd**: Day 22's reverse-mode differentiation, on tensors.
3. **`torch.nn`**: building blocks (layers, losses) and the `Module` class that organises parameters.
4. **`torch.optim`**: optimizers (SGD, Adam) that update parameters from gradients (Day 24).
5. **Data tools** (`Dataset`, `DataLoader`) for feeding batches (Day 24).

Under the Python API sits a C++ tensor library (ATen) that dispatches each operation to a backend: optimised CPU kernels, NVIDIA's CUDA (Compute Unified Device Architecture) libraries, Apple's MPS (Metal Performance Shaders), and others. PyTorch executes eagerly: each line of Python runs when you call it, and builds the autograd graph as a side effect. (`torch.compile` can capture graphs for speed; Month 3 and 6 touch on it. Today we stay eager.)

> **Infra analogy.** Think of PyTorch as a driver-and-runtime stack. Your Python code is the control plane that decides *what* to compute; the backend kernels are the data plane that does it. Just as in networking, the control plane being slow doesn't matter when the data plane work per call is large. It *does* matter if you issue millions of tiny operations, which is the lesson of Day 22's thousand-fold slowdown.

### 2. Tensors

A **tensor** has three properties you should check whenever something goes wrong:

- **shape**: the size of each dimension, `x.shape`;
- **dtype**: the element type. The default for floating-point numbers is `float32`; integers default to `int64`. (NumPy's default float is `float64`. Mixing them is a classic source of silent copies and error messages.)
- **device**: where the memory lives, `x.device`.

```python
x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])   # shape (2, 3), float32, cpu
```

**Why float32?** Neural networks tolerate low precision, and halving the bytes halves memory traffic. Most training runs in 32-bit or, on modern accelerators, in 16-bit formats (Day 28). Float64 is used for gradient checks (Day 25) because finite differences need precision.

**NumPy interop and sharing.** `torch.from_numpy(a)` creates a tensor that *shares memory* with the NumPy array: changing one changes the other. `torch.tensor(a)` *copies*. Sharing is fast, and it's also a good way to corrupt your data by accident. Tensors on a GPU can't share memory with NumPy, so `.cpu().numpy()` is how you get a result back.

**Views vs copies** (Day 3 again). Operations such as `view`, slicing, `transpose` and `permute` return a *view*: the same storage with a different shape or strides. `x.T` isn't contiguous in memory, so `x.T.view(12)` fails with a stride error; `x.T.reshape(12)` works by copying when it must. Rule of thumb: use `reshape` unless you specifically need the no-copy guarantee. In-place operations (a trailing underscore: `x.add_(1)`) modify tensors and can break autograd if a saved tensor is overwritten.

**Broadcasting** works exactly as in NumPy. `(32, 5) - (5,)` subtracts a per-column mean from every row. `(32, 5) - (32,)` is an error, because trailing dimensions align (5 versus 32), and the fix is `col[:, None]` to make it `(32, 1)`. Worse than an error is a *silent* wrong answer. Day 25 shows a loss function that broadcasts `(8, 1)` against `(8,)` into an `(8, 8)` matrix and returns a plausible number.

### 3. Devices

A tensor lives on one device, and an operation needs all its tensor inputs on the same one. Moving data is explicit:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
x = x.to(device)
model = model.to(device)    # moves the parameters in place and returns the module
```

Three things to know before Day 28 treats hardware properly:

1. **A transfer isn't free.** Copying between host memory and device memory crosses PCIe (Peripheral Component Interconnect Express). A training loop that moves every batch one example at a time can spend more time copying than computing.
2. **GPU calls are asynchronous.** Python returns before the GPU finishes. A naive `time.time()` around a GPU operation measures only the launch. Benchmarks need `torch.cuda.synchronize()` first.
3. **This host has no GPU.** `torch.cuda.is_available()` returns `False` and everything we do today runs on CPU. The code is device-agnostic on purpose; Day 28 covers what changes when a GPU is present.

The conventional idiom is to pick a device once at the top of the script and pass it around. The lab's `pick_device()` returns `cuda`, then `mps`, then `cpu`.

### 4. Autograd in practice

Day 22 built the engine; now you use the real one.

```python
w = torch.tensor([2.0, -1.0], requires_grad=True)     # a leaf tensor that we want gradients for
loss = ((w * x).sum() - 1.0) ** 2
loss.backward()                                       # fills w.grad
```

What to remember:

- **`requires_grad=True`** tells PyTorch to record operations involving this tensor. Anything computed from it also requires grad, and gets a `grad_fn` (you'll see a name like `PowBackward0`). `nn.Parameter`s have it on by default.
- **`.grad` accumulates.** A second `backward()` *adds* to the first, as in your engine. That's why every training step calls `optimizer.zero_grad()` first (Day 25 shows what happens when you forget).
- **`backward()` frees the graph** by default; a second call on the same graph raises an error unless you pass `retain_graph=True`. Rebuild the graph each step by running the forward pass again.
- **`backward()` on a non-scalar** needs an explicit upstream gradient (`y.backward(gradient=...)`). Losses are scalars, so you rarely see this.
- **`torch.no_grad()`** (or the stricter `torch.inference_mode()`) stops recording. Use it for evaluation and serving: it avoids building a graph and saves a lot of memory.
- **`.detach()`** returns a tensor that shares data but is cut from the graph. Use it to log a loss (`loss.item()` or `loss.detach()`) without keeping the whole graph alive. Accumulating `loss` itself across steps is a famous memory leak.

### 5. `nn.Module`: how parameters get organised

An `nn.Module` is a class that owns parameters and defines a `forward` method. The magic is attribute registration: assign an `nn.Module` or `nn.Parameter` to `self.something` in `__init__`, and PyTorch tracks it.

```python
class TinyMLP(nn.Module):
    def __init__(self, n_in, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)
```

- You call the module (`model(x)`), not `model.forward(x)`. `__call__` runs hooks and then `forward`.
- `model.parameters()` and `model.named_parameters()` iterate over all registered tensors, recursively. Optimizers consume this. For `TinyMLP(36, 16)` you'll see `net.0.weight (16, 36)`, `net.0.bias (16,)`, `net.2.weight (1, 16)`, `net.2.bias (1,)`, which total 609 parameters, the number from Day 21's formula.
- **Containers.** Use `nn.Sequential` for straight pipelines, `nn.ModuleList`/`nn.ModuleDict` for collections. A plain Python `list` of layers is *not* registered: its parameters are invisible to the optimizer and to `.to(device)`. This is a classic bug.
- **`nn.Linear(n_in, n_out)`** stores its weight as `(n_out, n_in)` and computes `x @ W.T + b`. (Day 21's NumPy version used `(n_in, n_out)`. Both are the same layer.)
- **`train()` and `eval()`** switch layers whose behaviour differs between training and inference. Dropout (Day 27) randomly zeroes units in training mode and is the identity in eval mode; batch normalization (Day 26) uses batch statistics in training and running statistics in eval. Forgetting `model.eval()` at inference is a top-three PyTorch bug, because the model still *runs* and returns plausible, slightly random, numbers.

**`state_dict`.** `model.state_dict()` returns an ordered dictionary from parameter names to tensors (plus buffers such as batch-norm statistics). It's the weights without the code. To restore, construct the same architecture, then `load_state_dict`. Recall the Month 1 distinction between weights and architecture: the `state_dict` is only the weights, so *you* must keep the class definition and constructor arguments consistent with it (the MLflow model format from Day 17 packages both for you).

> **In production.** Always load with `torch.load(path, weights_only=True)`. A `.pt` file written by plain `torch.save` of a whole model is a **pickle** file (Day 17 of Month 1 mentioned the risk), and unpickling an untrusted file can execute arbitrary code. `weights_only=True` restricts loading to tensors and simple containers, and has been the default since PyTorch 2.6. Day 41 covers pickle risks and the `safetensors` format properly. Treat downloaded model files like downloaded container images: check provenance.

### 6. The idiom you'll write for the rest of the course

Almost every PyTorch training script is this skeleton (Day 24 fleshes it out):

```python
model = Model(...).to(device)
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for xb, yb in loader:
    loss = loss_fn(model(xb.to(device)), yb.to(device))   # forward + loss
    opt.zero_grad()                                       # clear
    loss.backward()                                       # backward
    opt.step()                                            # update
```

Memorise the four lines in order: forward-and-loss, zero_grad, backward, step. Put `zero_grad` anywhere before `backward` and after the previous `step`; many people put it first.

## Build (55 min)

Reference: [day_023_pytorch_fundamentals.py](../../../labs/week_05/day_023_pytorch_fundamentals.py) and [torch_basics.py](../../../labs/week_05/torch_basics.py). Type each snippet yourself in a scratch file and predict the output before running.

```bash
uv run python labs/week_05/day_023_pytorch_fundamentals.py
```

### Step 1 — Tensors: shape, dtype, sharing (10 min)

Predict, then check, each line. Expected output (excerpt):

```text
torch 2.16.0+cpu
shape (2, 3) dtype torch.float32 device cpu
ints default to: torch.int64 | floats default to: torch.float32
from_numpy shares memory: True
torch.tensor copies:      True
view shares storage: True | transpose is a non-contiguous view: True
view on non-contiguous tensor fails -> view size is not compatible with input tensor's size and stride (at le ...
reshape copies when it must: torch.Size([12])
```

**What just happened?** `from_numpy` aliased the NumPy buffer, so writing `99.0` through NumPy showed up in the tensor, while `torch.tensor` took a copy that didn't change. The transposed view couldn't be flattened with `view` because its memory isn't contiguous in the new order, but `reshape` produced a copy. Your torch version may print a different version string.

### Step 2 — Broadcasting, and the shape bug (5 min)

```text
centered mean ~ 0: True
shape bug -> The size of tensor a (5) must match the size of tensor b (32) at non-singleton dimension 1
fix with col[:, None]: torch.Size([32, 5])
```

**What just happened?** PyTorch aligns shapes from the right. A `(32,)` vector against `(32, 5)` tries to match 32 with 5 and fails. Adding a length-1 axis with `[:, None]` makes the intended alignment explicit. When the sizes *happen* to match (batch size equal to the feature count, say), the same bug silently succeeds. Always test with a batch size different from every other dimension.

### Step 3 — Devices and a quick benchmark (5 min)

```text
selected device: cpu | cuda available: False | mps available: False
2048x2048 matmul on cpu: 129 ms (133 GFLOP/s)
```

Your number will differ. A 2048×2048 matrix multiplication is `2 × 2048³ ≈ 17 billion` floating-point operations (FLOP), so 129 ms is roughly 130 GFLOP/s (GFLOP/s: billions of FLOP per second). Keep that figure: Day 28 compares it with BF16 on the CPU and with what a GPU would do.

### Step 4 — Autograd (10 min)

```text
grad_fn: PowBackward0 | is_leaf: True
d loss/dw = [6.0, 8.0] (analytic: 2*(w.x-1)*x = [6, 8])
second backward() accumulates: [12.0, 16.0]
under no_grad, requires_grad = False
detach cuts the graph: True
```

**What just happened?** The first gradient matches the hand-derived `2 (w·x − 1) x = 2 × 1 × [3, 4]`. Calling `backward()` on a fresh graph without zeroing doubled the stored gradient: accumulation, again. Try the same operations inside `torch.no_grad()` and notice no `grad_fn` is attached.

### Step 5 — `nn.Module`, `state_dict`, train and eval (15 min)

```text
  net.0.weight (16, 36)   requires_grad=True
  net.0.bias   (16,)      requires_grad=True
  net.2.weight (1, 16)    requires_grad=True
  net.2.bias   (1,)       requires_grad=True
total parameters: 609 (Day 21 formula: 36*16+16+16+1 = 609)
state_dict keys: ['net.0.weight', 'net.0.bias', 'net.2.weight', 'net.2.bias']
round-trip gives identical outputs: True
train mode zeroes ~half: 0.5
eval mode is identity:   True
```

**What just happened?** The parameter names mirror the module tree (`net.0` is the first element of the `Sequential`), which is what `state_dict` keys are. The round trip proves the weights are all that is needed to reconstruct behaviour *given the same architecture*. The dropout demonstration shows `train()` vs `eval()` in action: about half the units zeroed in train mode (the exact fraction varies with the random draw), identity in eval mode.

Two exercises: (1) put the layers in a plain Python list instead of `nn.Sequential` and confirm `count_parameters` returns 0; (2) call `torch.load(..., weights_only=True)` on the saved file, then try without the flag on a file you pickled a custom class into, and read the warning.

### Step 6 — Logistic regression as a module (10 min)

Fit the Day 10 model with a single `nn.Linear(36, 1)` and L-BFGS (a full-batch optimizer; Day 24 introduces the mini-batch ones), then compare with scikit-learn on the CI data:

```text
validation ROC-AUC  torch: 0.6779   sklearn: 0.6779
max |p_torch - p_sklearn| = 0.0030
  ohe__runner_os_ubuntu        sklearn -0.588   torch -0.537
  ohe__branch_type_main        sklearn -0.350   torch -0.438
  num__tests_changed           sklearn -0.314   torch -0.315
```

**What just happened?** The two models rank runs identically to four decimal places, and predicted probabilities differ by at most 0.003. The coefficients on the one-hot columns differ (−0.588 vs −0.537) because those columns are perfectly collinear (the one-hot columns of a feature sum to the constant 1, which the bias also represents), so many weight vectors give the same predictions. The well-determined numeric column, `tests_changed`, agrees to three decimals (−0.314 vs −0.315). This is a classic reason not to interpret raw coefficients of collinear features.

## Reflect (15 min)

### Check your understanding

1. You write `self.layers = [nn.Linear(10, 10) for _ in range(3)]` in `__init__`. The model trains with no error, but the loss never moves. Why, and what's the fix?
2. A colleague's inference service returns slightly different predictions for the same input on repeated calls. What is the first thing you check in the PyTorch code?
3. What's the difference between `torch.from_numpy(a)` and `torch.tensor(a)`, and when would the first cause a bug?
4. Why is `total_loss += loss` (instead of `loss.item()`) in a training loop a memory leak?
5. `x` has shape `(32, 5)`. What are the shapes of `x - x.mean(dim=0)` and `x - x.mean(dim=1)`, and which one is an error?
6. Why does the lab's PyTorch logistic regression have the same AUC as scikit-learn but different one-hot coefficients?

<details>
<summary>Answers</summary>

1. A plain Python list doesn't register the layers as submodules, so `model.parameters()` is empty, the optimizer updates nothing, and the loss is constant. Use `nn.ModuleList` (or `nn.Sequential`).
2. Whether the model is in `eval()` mode. Dropout (and batch-norm) behave randomly or use batch statistics in train mode. Also check that inference runs under `torch.no_grad()`/`inference_mode()` and that no other source of randomness is active.
3. `from_numpy` shares memory with the NumPy array and `tensor` copies. With sharing, an in-place change to the NumPy array later (say, normalising it) silently changes the tensor you thought was fixed, which can corrupt a dataset that other code is still using.
4. `loss` carries its autograd graph. Adding it keeps every step's graph alive, so memory grows with each iteration. `loss.item()` (or `.detach()`) extracts a plain number.
5. `x - x.mean(dim=0)`: `(32, 5) - (5,)` → `(32, 5)`, fine. `x - x.mean(dim=1)`: `(32, 5) - (32,)` aligns 32 with 5 and raises an error. Use `keepdim=True` to get `(32, 1)`.
6. The model's predictions depend only on the sum of the one-hot weights and the bias, and one-hot columns are collinear with the bias, so infinitely many weight vectors give identical probabilities. The optimizers land at different, equally good points.

</details>

### Journal prompt

In `ml-lab/journal/day-023.md`: *"List three PyTorch behaviours today that surprised you as someone who writes infrastructure code (for example, shared memory, accumulation, train/eval modes). For each, write the one-line guard you'd add to a code review checklist."*

### Study with NotebookLM

Add to your Week 5 notebook:

- this session file,
- the official [PyTorch tutorial "Learn the Basics"](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) (as URLs for each page),
- the [Autograd mechanics note](https://docs.pytorch.org/docs/stable/notes/autograd.html).

Prompts to run:

1. "Generate ten short code-reading questions, each with a small PyTorch snippet containing a subtle bug (view vs copy, missing eval, accumulation, device mismatch), and ask me to find the bug."
2. "Contrast `torch.no_grad()`, `torch.inference_mode()` and `.detach()` in a table: what each one does and when to use it."
3. "Explain `state_dict` and why loading a pickled `.pt` is risky, in terms an infrastructure engineer will connect with container image provenance."

## Stretch goals (optional)

- Time `big @ big` for sizes 256, 512, 1024, 2048 and 4096 and plot GFLOP/s against size. Where does it flatten, and why?
- Write a small module with a `nn.Parameter` that isn't a Linear weight (a learnable temperature, say), and confirm it appears in `named_parameters()` and in the `state_dict`.
- Read PyTorch's [`torch.utils.data` docs](https://docs.pytorch.org/docs/stable/data.html) so tomorrow's `Dataset`/`DataLoader` is familiar.

## Further reading

- PyTorch tutorials, [Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) (tensors, datasets, autograd, optimization, saving models).
- PyTorch docs, [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) and [Serialization semantics](https://docs.pytorch.org/docs/stable/notes/serialization.html) (including `weights_only`).
- A. Paszke et al., [PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703) (NeurIPS 2019): the design rationale for eager execution.
- E. Stevens, L. Antiga, T. Viehmann, [Deep Learning with PyTorch](https://www.manning.com/books/deep-learning-with-pytorch) (Manning).
- A. Zhang et al., [Dive into Deep Learning, Preliminaries and Builders' Guide](https://d2l.ai/chapter_builders-guide/index.html).

## New terms

PyTorch, tensor, dtype, device, shape, view and copy (tensors), broadcasting, leaf tensor, `requires_grad`, `grad_fn`, `no_grad` / `inference_mode`, `detach`, `nn.Module`, `nn.Parameter`, `state_dict`, `train()` / `eval()` mode, collinearity
