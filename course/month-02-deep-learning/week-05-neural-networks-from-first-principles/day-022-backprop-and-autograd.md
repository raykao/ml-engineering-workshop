# Day 22 — Backpropagation and automatic differentiation: build a tiny autograd engine

> **Month 2 · Week 5 · Session 22 of 120** · ~2 hours
> **Prerequisites:** Day 21 (neurons, layers, activations), Day 8 (derivatives, the chain rule, gradient descent, gradient checking)
> **You will leave with:** a ~150-line scalar automatic differentiation engine that you can read in one sitting, a small neural network trained with it, and a gradient check proving it agrees with PyTorch to about 1e-17

## Learning objectives

- **Explain** backpropagation as the chain rule applied in reverse over a **computational graph**, and say why reverse order is efficient for a scalar loss with millions of parameters.
- **Derive** by hand the gradient of a small expression, including a node used twice, and match your numbers to code.
- **Implement** a scalar `Value` class with `+`, `*`, `**`, `exp`, `log`, `tanh`, `relu` and a `backward()` that uses a topological sort.
- **Verify** an autograd implementation against PyTorch, and explain why scalar autograd is about a thousand times slower than tensors.
- **Write** the matrix form of backpropagation through a dense layer and through binary cross-entropy with logits.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 21 |
| 0:10–0:50 | Learn | Why gradients; computational graphs; the chain rule backwards; fan-out; matrix form; forward vs reverse mode; how PyTorch does it |
| 0:50–1:45 | Build | Read and extend `micrograd.py`; train a scalar MLP; gradient-check against PyTorch |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Why can't a stack of dense layers without activation functions represent XOR?
2. How many parameters does a `[36 → 64 → 32 → 1]` network have?
3. What is the maximum value of the sigmoid derivative, and what does that imply for ten stacked sigmoid layers?
4. Why does the output layer of a binary classifier usually emit a logit rather than a probability?

<details>
<summary>Answers</summary>

1. Without non-linearities, the layers compose into a single linear map, and XOR is not linearly separable. A hidden layer with a non-linearity changes the representation so the output neuron can separate the classes.
2. `36×64+64 + 64×32+32 + 32×1+1 = 4,481`.
3. 0.25, at z = 0. Backpropagation multiplies one derivative per layer, so ten sigmoid layers pass back at most `0.25^10 ≈ 1e-6` of the gradient: the vanishing gradient problem.
4. The loss (`BCEWithLogitsLoss`) applies the sigmoid and the log together in a numerically stable way. A probability is only needed at inference time.

</details>

## Learn (40 min)

### 1. The problem: a gradient for every parameter

Training (Day 8) is gradient descent on a loss: nudge every parameter against the **gradient**, the vector of partial derivatives of the loss with respect to each parameter. For Day 21's `[36 → 64 → 32 → 1]` network that is 4,481 partial derivatives, every step. Modern models have billions.

There are three ways to get them:

1. **Numerical differentiation** (finite differences, Day 8). Nudge one parameter, re-run the forward pass, see how the loss moved. It costs two forward passes *per parameter*: about 9,000 for this tiny network, and a billion-fold more for a large model. Useful only as a test.
2. **Symbolic differentiation.** Derive a formula for each partial derivative on paper. Works for logistic regression (Day 10), but does not scale to arbitrary networks, and the formulas swell.
3. **Automatic differentiation (autodiff).** Record the arithmetic as the program runs and replay it backwards, applying the chain rule one small operation at a time. It is exact (to floating-point precision) and costs about as much as two or three forward passes, *regardless of the number of parameters*.

**Backpropagation** is autodiff applied to neural networks. Despite the mystique, there is no new mathematics beyond the chain rule from Day 8. The accomplishment is organisational: do it once per *operation*, not once per *network*, and reuse intermediate results.

### 2. The computational graph

Any computation is a graph of small operations. Take this expression from the lab (it is arbitrary, but it has every ingredient):

```text
d = a * b + c
e = tanh(d)
f = e * e + a
```

with `a = 2`, `b = -3`, `c = 10`. Draw each intermediate value as a node, with an arrow from each input to the operation that consumed it. This is the **computational graph**:

```mermaid
flowchart LR
    a((a = 2)) --> mul[*]
    b((b = -3)) --> mul
    mul --> add1[+]
    c((c = 10)) --> add1
    add1 -->|d = 4| tanh
    tanh -->|e = 0.99933| sq[e*e]
    sq --> add2[+]
    a --> add2
    add2 --> f((f = 2.99866))
```

The **forward pass** computes values left to right. Note that `a` is used twice: once in `a * b` and once in the final `+ a`. Keep that in mind.

> **Infra analogy.** This is a dependency DAG (directed acyclic graph), like a Bazel or Make build graph. The forward pass builds targets in dependency order. The backward pass walks the same graph in *reverse* dependency order, like computing "which downstream targets are affected by this input". **Where the analogy breaks:** a build can discard intermediate artifacts once consumers are done. Backward needs the intermediate *values* from the forward pass (the local derivatives depend on them), so training must keep every activation in memory until backward finishes. That is why training uses several times the memory of inference (Day 28).

### 3. The chain rule, backwards

Every operation node knows its **local derivative**: how its output changes when one input changes, holding the others fixed. For `y = x1 * x2`, `dy/dx1 = x2` and `dy/dx2 = x1`. For `y = tanh(x)`, `dy/dx = 1 - y²`.

The chain rule says that if `f` depends on `d` and `d` depends on `a`, then

```text
df/da = df/dd × dd/da
```

Read in plain English: *how much f changes per unit of a = (how much f changes per unit of d) × (how much d changes per unit of a)*. Backpropagation starts at the output with `df/df = 1` and walks backwards. Each node multiplies the gradient arriving from downstream (the "upstream gradient") by its local derivative and hands the result to its inputs. Let's do it for the example, rounding to 5 decimals:

```text
df/df = 1
f = e*e + a          →  df/de = 2e = 1.99866     (the e*e node)     and a gets 1 (direct path)
e = tanh(d)          →  de/dd = 1 - e² = 0.00134 →  df/dd = 1.99866 × 0.00134 = 0.00268
d = a*b + c          →  df/dc = 0.00268 × 1                = 0.00268
                        df/db = 0.00268 × a = 0.00268 × 2  = 0.00536
                        df/da (through d) = 0.00268 × b = 0.00268 × -3 = -0.00804
```

Now the **fan-out** rule: `a` influenced `f` by two routes, so the contributions *add*. The direct route contributes 1; the route through `d` contributes −0.00804. So `df/da = 1 − 0.00804 = 0.99196`.

That is the whole algorithm. In code, the "add" is `self.grad += ...` rather than `=`, and it's the most common bug when people write their first autograd engine. The lab prints these gradients next to PyTorch's: `0.991960, 0.005360, 0.002680`.

Notice that `tanh` is saturated here (`d = 4`, so `e ≈ 0.9993` and `1 - e²` is tiny), so the gradients to `b` and `c` are small. This is Day 21's saturation, now visible in a concrete number.

### 4. Why backwards? Forward mode vs reverse mode

You could also propagate derivatives forward: pick one input, say `a`, and carry "how does each value change per unit of `a`" alongside the values. That is **forward-mode** autodiff. One pass gives you the derivative of *every output with respect to one input*. **Reverse mode** (backpropagation) is the mirror image: one pass gives the derivative of *one output with respect to every input*.

Neural network training has one output (the scalar loss) and millions of inputs (the parameters). Reverse mode gets all the parameter gradients in one backward pass, at roughly the cost of one to three forward passes. Forward mode would need a pass per parameter. That asymmetry is why backpropagation, not forward mode, is the engine of deep learning.

### 5. The matrix form: what the framework really executes

A real framework doesn't track scalars; it tracks tensors, with the same logic applied to whole arrays. For a dense layer `Z = X @ W + b`, with upstream gradient `G = dL/dZ` of shape `(batch, n_out)`:

```text
dL/dW = Xᵀ @ G        shape (n_in, n_out)      "each weight's gradient sums (input × upstream) over the batch"
dL/db = G.sum(axis=0) shape (n_out,)
dL/dX = G @ Wᵀ        shape (batch, n_in)      "passes the gradient to the previous layer"
```

The shapes are your check: each gradient has the shape of the thing it is the gradient *of*. Backpropagation through a layer is therefore two more matrix multiplications of the same size as the forward one, which is why a training step costs about three times a forward pass: one forward matmul, and two backward.

For an elementwise activation, `dL/dZ = dL/dA ⊙ activation'(Z)` (⊙ is elementwise multiplication). ReLU's derivative is a 0/1 mask, so the gradient simply flows through positive units and is blocked at the dead ones.

The last step deserves a moment. For a sigmoid output and binary cross-entropy (log loss, Day 10), the loss on one example is `L = -[y log p + (1-y) log(1-p)]` with `p = sigmoid(z)`. Differentiating gives, after the sigmoid derivative cancels the log derivatives:

```text
dL/dz = p - y
```

In words: *the gradient at the logit is the prediction error*. Wrong by a lot → big push; right → almost none. (Averaged over a batch of `n`, divide by `n`.) This tidy result, and the numerical stability of computing it in one fused operation, is why `BCEWithLogitsLoss` takes logits.

### 6. How PyTorch does it, and how the toy works

PyTorch's autograd is exactly this design, built on tensors. When you run operations on tensors with `requires_grad=True`, each result carries a `grad_fn` that remembers its inputs and how to compute local derivatives (you'll see `PowBackward0` on Day 23). `loss.backward()` topologically sorts the recorded graph and calls each `grad_fn` in reverse, accumulating into `.grad`. Because the graph is recorded *as the Python code runs*, it's called **define-by-run** (or eager or dynamic): an `if` statement or a loop in `forward` just works, because the graph is whatever actually happened this time. That flexibility is why researchers adopted PyTorch.

Our engine, the `Value` class in `labs/week_05/micrograd.py`, has four ingredients:

1. `data` and `grad`: the value and `d(output)/d(this)`.
2. `_prev`: the nodes this one was computed from.
3. `_backward`: a closure that, given this node's `grad`, adds to its inputs' `grad`.
4. `backward()`: a topological sort of the graph, then calling `_backward` on nodes in reverse order.

The topological sort matters: a node's `grad` must be *complete* (all downstream contributions added) before it pushes gradient to its inputs. Reverse topological order guarantees that.

> **In production.** You will rarely write backward passes, but you'll meet autograd's consequences constantly: memory that grows with depth and batch size, "RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation", `no_grad()` for inference (no graph, no memory), `detach()` to cut a graph, and gradient accumulation (calling `backward()` several times before one optimizer step). Day 25 shows how to debug these.

### 7. Where autodiff can't help

Autodiff needs derivatives. Operations like `argmax`, rounding, integer indexing by a computed value, and thresholding have zero or undefined derivatives almost everywhere, so no gradient flows through them. That's why we train on a smooth surrogate (log loss) rather than on accuracy, and why a decision threshold is chosen *after* training (Day 12). Autodiff also can't fix exploding or vanishing gradients (Day 26), and a wrong hand-written backward (a custom `autograd.Function`) is a silent bug unless you gradient-check it (Day 25).

## Build (55 min)

Reference: [micrograd.py](../../../labs/week_05/micrograd.py) (the engine), [day_022_tiny_autograd.py](../../../labs/week_05/day_022_tiny_autograd.py) (the lab) and [test_day_021_022.py](../../../labs/week_05/test_day_021_022.py) (tests). Write your own `Value` class first if you can; the engine is short. The approach follows Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) video, listed under Further reading. Our version differs in using an iterative topological sort (so a deep graph can't blow the Python recursion limit), `pow`, `exp`, `log`, `sigmoid`, and a loss written with the stable `log(1 + e^z) − y·z` form.

### Step 1 — Skeleton and `+`, `*` (15 min)

```python
class Value:
    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._prev = tuple(_children)
        self._backward = lambda: None

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += out.grad          # d(a+b)/da = 1
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out
```

Then `backward()`: build the topological order, set the output's grad to 1, and walk it in reverse calling `_backward()`. Add `__pow__`, `exp`, `log`, `tanh`, `relu` the same way: each one only knows its local derivative.

### Step 2 — Run the reference lab (10 min)

```bash
uv run python labs/week_05/day_022_tiny_autograd.py
```

The first section reproduces the hand calculation and PyTorch's answer:

```text
f = 2.998659
ours : df/da=0.991960  df/db=0.005360  df/dc=0.002680
torch: df/da=0.991960  df/db=0.005360  df/dc=0.002680
the graph for f has 8 nodes; topological order (inputs first):
  op=leaf     data=   2.00000  grad=   0.99196
  ...
  op=tanh     data=   0.99933  grad=   1.99866
```

**What just happened?** The eight nodes are `a, b, c`, the product, the sum, `tanh`, `e*e` and the final sum. The `tanh` node's `grad` of 1.99866 is `df/de`, the number from your hand calculation. Match every number in the printout against §3.

### Step 3 — Train a scalar MLP (10 min)

The lab builds `MLP([2, 8, 8, 1], activation="tanh")` from `Neuron`, `Layer` and `MLP` classes that use only `Value` (105 parameters), and trains it on 100 points from the two-moons dataset with full-batch gradient descent. The loop is the one you'll use all month:

```python
loss = mean_loss(model, xs, ys)   # forward pass builds the graph
model.zero_grad()                 # reset grads (they accumulate!)
loss.backward()                   # backward pass fills p.grad
for p in model.parameters():
    p.data -= lr * p.grad         # gradient descent step
```

Expected output (approximately; the exact digits depend on your seed and library versions):

```text
parameters: 105
step   0  loss 0.4672  accuracy 0.760
step  15  loss 0.2865  accuracy 0.870
step  30  loss 0.2556  accuracy 0.890
step  45  loss 0.2339  accuracy 0.890
step  60  loss 0.2090  accuracy 0.930
61 full-batch steps on 100 points took 22.7s with scalar Values
```

**What just happened?** Your engine trained a network that carves up two interleaved moons from 76% to 93% training accuracy, using only the operations you wrote. (Training accuracy; we haven't split data because this is a mechanism demo, not a model.) The starting loss depends on the seed: a random network on two-dimensional data can already be mildly informative, so don't read anything into 0.47 versus the 0.69 chance level.

### Step 4 — Gradient check against PyTorch (10 min)

Copy the model's weights into a PyTorch network in float64 and compare every gradient:

```text
105 gradients compared; max |ours - torch| = 2.78e-17
```

This is the unit test for any autodiff engine: build a computation two independent ways and compare. A difference near `1e-17` (float64 rounding) means each local derivative is right. Run the pytest versions, which cover an expression with `tanh/exp/relu/pow`, a node used twice, and a full MLP:

```bash
uv run pytest labs/week_05/test_day_021_022.py -q
```

Now **break it on purpose**: in `__mul__`, change `self.grad +=` to `self.grad =`. Which tests fail, and why? (Assignment overwrites rather than accumulates, so any node used more than once, like `a` in the expression test and `x` in the shared-node test, gets the wrong gradient.)

### Step 5 — The price of scalars (5 min)

The last step runs the same 61 steps with PyTorch tensors:

```text
the same 61 steps with tensors: 16 ms (about 1,400x faster)
```

**What just happened?** The scalar engine creates a Python object and a closure per arithmetic operation, tens of thousands per step. The tensor version does a handful of matrix multiplications in optimised C++ (BLAS, Day 3's vectorisation). This ~1,000× gap is the reason PyTorch exists. Everything you wrote today still happens inside it, one tensor operation at a time. The exact ratio depends on your machine.

### Step 6 — Add an operation (5 min)

Add `sigmoid` to your engine if you didn't already, using `s(1-s)` as the local derivative, and gradient-check it against `torch.sigmoid`. This is how every new operation enters a framework: forward, plus a local derivative, plus a test.

## Reflect (15 min)

### Check your understanding

1. In the example, why is `df/da` computed as a *sum*, not a product, of two terms?
2. A model has 50 million parameters and a scalar loss. Roughly how many forward-pass-equivalents does a gradient cost with (a) finite differences, (b) reverse-mode autodiff?
3. Why must `backward()` process nodes in reverse topological order?
4. For a dense layer `Z = X @ W + b`, with `X` of shape `(32, 10)` and `W` of shape `(10, 4)`, what are the shapes of `dL/dZ`, `dL/dW` and `dL/dX`?
5. Why does training need much more memory than inference for the same model and batch size?
6. What is `dL/dz` for sigmoid plus binary cross-entropy, and what does it say in words?

<details>
<summary>Answers</summary>

1. Chain rule over multiple paths: when a value influences the output through several routes, the total derivative is the *sum* of the contributions of each route. Within a single route, derivatives multiply. `a` reaches `f` directly (contribution 1) and through `d` (−0.00804).
2. (a) About 2 × 50 million forward passes (one or two per parameter). (b) About 2 to 3 forward-pass equivalents in total, independent of the parameter count.
3. A node's gradient is only complete after every node that consumes its output has added its contribution. Reverse topological order guarantees all consumers are processed before the node pushes gradient to its own inputs.
4. `dL/dZ`: (32, 4). `dL/dW = Xᵀ @ dL/dZ`: (10, 4). `dL/dX = dL/dZ @ Wᵀ`: (32, 10). Each gradient has the shape of the thing it is the gradient of.
5. Backward needs the activations from the forward pass (to compute local derivatives), so they must be stored for every layer until backward runs. Inference can discard each layer's activations as soon as the next layer consumes them. (Training also stores gradients and optimizer state: Day 28.)
6. `dL/dz = p − y`: the gradient at the logit equals the prediction error, so confident mistakes push hard and correct, confident predictions barely push.

</details>

### Journal prompt

In `ml-lab/journal/day-022.md`: *"Describe backpropagation to a teammate who manages build systems, using the dependency-graph analogy. Where does the analogy fail, and what does that failure imply for GPU memory?"* Then write one sentence on what surprised you about how small the engine was.

### Study with NotebookLM

Add to your Week 5 notebook:

- this session file and [micrograd.py](../../../labs/week_05/micrograd.py) (upload the file),
- Karpathy's [micrograd repository](https://github.com/karpathy/micrograd) (as a URL),
- [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/) by Chris Olah.

Prompts to run:

1. "Walk me through reverse-mode autodiff on `f = (x*y + z)**2` for x=1, y=2, z=3, showing each local derivative and each accumulated gradient."
2. "What is the difference between forward-mode and reverse-mode autodiff, and which operations in deep learning are forward-mode friendly?"
3. "Quiz me on five bugs people commonly make when implementing backprop (accumulation, ordering, forgetting to zero grads, shared nodes, in-place edits), and have me explain the symptom of each."

## Stretch goals (optional)

- Implement `__repr__` for graphs: write a function that prints the graph as indented text, or use `graphviz` to render it.
- Add `softmax` plus cross-entropy over a vector of `Value` logits and gradient-check it against `torch.nn.functional.cross_entropy`.
- Vectorise the engine: write a tiny `Tensor` class over NumPy arrays with `matmul`, `relu` and `sum`, with the matrix-form backward from §5. Check it against torch and time it against the scalar version.

## Further reading

- A. Karpathy, [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0) (YouTube, 2.5 h), and the [micrograd repository](https://github.com/karpathy/micrograd).
- PyTorch docs, [A gentle introduction to `torch.autograd`](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html) and [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html).
- C. Olah, [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/) (2015).
- A. G. Baydin et al., [Automatic Differentiation in Machine Learning: a Survey](https://arxiv.org/abs/1502.05767) (JMLR 2018): forward vs reverse mode, rigorously.
- D. E. Rumelhart, G. E. Hinton, R. J. Williams, [Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0) (Nature, 1986): the paper that popularised backpropagation.

## New terms

computational graph, forward pass, backward pass, backpropagation, automatic differentiation (autodiff), local derivative, upstream gradient, fan-out (gradient accumulation), reverse-mode and forward-mode autodiff, topological order, define-by-run (eager) graph, gradient checking
