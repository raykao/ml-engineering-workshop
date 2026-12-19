# Day 7 — Linear algebra II: matrices as transformations

> **Month 1 · Week 2 · Session 7 of 120** · ~2 hours
> **Prerequisites:** Day 6 (vectors, dot products, standardization) and Day 3 (NumPy shapes and broadcasting)
> **You will leave with:** a dense layer and a 2-layer neural network forward pass written by hand in NumPy, run on a batch of 20,000 CI runs, with shapes verified, FLOPs counted and timings measured.

## Learning objectives

- **Explain** matrix-vector and matrix-matrix multiplication as "many dot products" and as "a function that transforms space".
- **Apply** the shape rule $(m \times n)(n \times p) \to (m \times p)$ to predict and debug shapes, including transposes.
- **Implement** a dense layer $\mathbf{y} = W\mathbf{x} + \mathbf{b}$ and a 2-layer forward pass, for one example and for a batch.
- **Explain** why neural networks need non-linear activation functions, and why an embedding is just a row lookup in a matrix.
- **Estimate** the cost of a matrix multiplication in floating-point operations (FLOPs) and relate it to CPU and GPU throughput.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 6 |
| 0:10–0:50 | Learn | Matrices, multiplication, shapes, transformations, dense layers, batching, embeddings, FLOPs |
| 0:50–1:45 | Build | Dense layer and 2-layer forward pass by hand; batch inference; FLOP counting and timing |
| 1:45–2:00 | Reflect | Check your understanding, journal, NotebookLM |

## Warm-up (10 min)

1. What is the cosine similarity of $(1, 0)$ and $(0, 3)$? What about $(2, 2)$ and $(5, 5)$?
2. Yesterday's raw-feature search matched runs almost entirely on one column. Which one, and why?
3. In yesterday's vectorized search, `X @ q` had `X` with shape `(20000, 11)` and `q` with shape
   `(11,)`. What shape did it return, and what was each entry?
4. For vectors normalized to length 1, why do cosine similarity and Euclidean distance give the same
   ranking?

<details>
<summary>Answers</summary>

1. $0$: they're orthogonal. Then $1$: same direction, and cosine ignores length.
2. `author_tenure_days`. Its standard deviation (about 503) dwarfs the other features, and distance
   sums *squared* differences, so it contributed about 94% of the squared distance.
3. Shape `(20000,)`. Entry $i$ is the dot product of row $i$ of `X` with `q`. Today you'll see why
   that's exactly what matrix-vector multiplication means.
4. $\|\mathbf{a}-\mathbf{b}\|^2 = 2 - 2\cos(\mathbf{a}, \mathbf{b})$ when both have length 1, so a
   smaller distance always means a larger cosine.

</details>

## Learn (40 min)

Yesterday a vector was a single data point. Today you stack vectors into **matrices**, and the
matrix becomes the most important object in deep learning. You'll see it in two ways: as a table
of numbers you multiply, and as a *function* that moves points around. A neural network layer is
exactly that function. Keep 3Blue1Brown's
[*Essence of linear algebra*](https://www.3blue1brown.com/topics/linear-algebra) chapters 3
("Linear transformations and matrices") and 4 ("Matrix multiplication as composition") handy.
They're the best 20 minutes you can spend on today's material.

### 1. A matrix is a grid of numbers with a shape

A **matrix** is a rectangular grid of numbers with $m$ rows and $n$ columns. Its **shape** is
$m \times n$ (NumPy: `A.shape == (m, n)`):

$$A = \begin{pmatrix} a_{11} & a_{12} & a_{13} \\ a_{21} & a_{22} & a_{23} \end{pmatrix} \in \mathbb{R}^{2 \times 3}$$

*Read it as:* "$A$ is a 2-by-3 grid of real numbers; $a_{ij}$ is the entry in row $i$, column $j$."
Capital letters are matrices, bold lowercase letters are vectors.

You already have one. Yesterday's CI data was a **data matrix** $X$ of shape $20000 \times 11$:
one row per run (an *example*), one column per feature. That's the universal ML convention:
**rows are examples, columns are features.** scikit-learn, pandas and PyTorch all assume it.

### 2. Matrix times vector: many dot products at once

To multiply a matrix $W$ ($m \times n$) by a vector $\mathbf{x}$ (length $n$), take the dot
product of each *row* of $W$ with $\mathbf{x}$. You get $m$ numbers:

$$W\mathbf{x} = \begin{pmatrix} \mathbf{w}_1 \cdot \mathbf{x} \\ \vdots \\ \mathbf{w}_m \cdot \mathbf{x} \end{pmatrix}$$

*Read it as:* "output $i$ is row $i$ of $W$ dotted with $\mathbf{x}$."

**By hand.** Let

$$W = \begin{pmatrix} 1 & 0 & 2 \\ 0 & 3 & -1 \end{pmatrix}, \quad \mathbf{x} = \begin{pmatrix} 1 \\ 2 \\ 3 \end{pmatrix}$$

- Row 1: $1 \cdot 1 + 0 \cdot 2 + 2 \cdot 3 = 7$
- Row 2: $0 \cdot 1 + 3 \cdot 2 + (-1) \cdot 3 = 3$

So $W\mathbf{x} = (7, 3)$. A $2 \times 3$ matrix turned a 3-vector into a 2-vector. Add a bias
$\mathbf{b} = (0.5, -0.5)$ and you get $W\mathbf{x} + \mathbf{b} = (7.5, 2.5)$. Remember that
result; it's the first thing the lab prints.

There's a second, equally useful view. $W\mathbf{x}$ is a **weighted sum of the columns** of $W$,
with the entries of $\mathbf{x}$ as the weights: $1 \cdot (1, 0) + 2 \cdot (0, 3) + 3 \cdot (2, -1) =
(7, 3)$. Same answer. The row view says "each output scores the input". The column view says "the
input mixes the matrix's columns". Both come back when you study embeddings and attention.

### 3. A matrix is a function that transforms space

Here's the picture that makes it click. A $2 \times 2$ matrix takes every point in the plane and
moves it somewhere else. It is a function from 2D to 2D, and a very well-behaved one: a
**linear transformation**. Grid lines stay straight, parallel and evenly spaced, and the origin stays
put.

The key fact: **the columns of the matrix tell you where the basis vectors land.** The basis
vectors are $\hat{\imath} = (1, 0)$ (one step along x) and $\hat{\jmath} = (0, 1)$ (one step along
y). Every other point follows, because any point is just "some amount of $\hat{\imath}$ plus some
amount of $\hat{\jmath}$".

| Matrix | Columns (where $\hat{\imath}$, $\hat{\jmath}$ land) | What it does to the plane |
| --- | --- | --- |
| $\begin{pmatrix} 2 & 0 \\ 0 & 0.5 \end{pmatrix}$ | $(2, 0)$, $(0, 0.5)$ | Stretch x by 2, squash y by half |
| $\begin{pmatrix} \cos 30° & -\sin 30° \\ \sin 30° & \cos 30° \end{pmatrix}$ | rotated basis | Rotate everything 30° |
| $\begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}$ | $(1, 0)$, $(1, 1)$ | Shear: slide rows sideways |
| $\begin{pmatrix} 1 & 2 \\ 0.5 & 1 \end{pmatrix}$ | $(1, 0.5)$, $(2, 1)$ | Squash the whole plane onto a line |

The last one is special. Its columns point in the same direction, so the whole 2D plane collapses
onto a 1D line and information is destroyed: you can't tell which point a squashed point came from.
That matrix has **rank** 1 (its output space is 1-dimensional) and a **determinant** of 0 (it
scales areas by zero). You don't need to compute either by hand. The intuition matters, and it
comes back when you study LoRA (Low-Rank Adaptation) on Day 83, where low-rank matrices are a
*feature*. The lab draws all of these transformations for you.

> **Infra analogy.** A matrix is like a pure, stateless function in a pipeline: same input, same
> output, no side effects, and you can compose them. **Where it breaks:** a matrix can only do
> *linear* things (stretch, rotate, shear, project). It can't bend a straight line into a curve,
> and section 6 shows why that limitation matters.

### 4. Matrix times matrix: composition, and the shape rule

Multiplying two matrices, $C = AB$, means: entry $c_{ij}$ is the dot product of **row $i$ of $A$**
with **column $j$ of $B$**:

$$c_{ij} = \sum_{k=1}^{n} a_{ik} \, b_{kj}$$

*Read it as:* "to get the entry in row $i$, column $j$ of the result, walk along row $i$ of $A$ and
down column $j$ of $B$, multiplying and adding."

For that walk to work, rows of $A$ and columns of $B$ must have the same length. That gives the
**shape rule** you'll use every day for the rest of the course:

$$\underbrace{(m \times n)}_{A} \; \underbrace{(n \times p)}_{B} \;\to\; \underbrace{(m \times p)}_{C}$$

*Read it as:* "the inner dimensions must match and then disappear; the outer dimensions are the
result's shape."

So `(2, 3) @ (3, 4)` gives `(2, 4)`, while `(3, 4) @ (2, 3)` is an error: the inner dimensions 4 and
2 don't match. "mat1 and mat2 shapes cannot be multiplied" will be one of the most common PyTorch
errors you ever see, and this rule is how you fix it.

**By hand (2×2).**
$\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix} \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix} = \begin{pmatrix} 2 & 1 \\ 4 & 3 \end{pmatrix}$:
row 1 · column 1 is $1 \cdot 0 + 2 \cdot 1 = 2$, and so on. Swap the order and you get
$\begin{pmatrix} 3 & 4 \\ 1 & 2 \end{pmatrix}$. **Matrix multiplication is not commutative:**
$AB \neq BA$ in general.

Geometrically, $AB$ is **composition**: apply $B$ first, then $A$ (read right to left, like
function composition $f(g(x))$). "Rotate then stretch" differs from "stretch then rotate", which is
why order matters.

Two more tools:

- The **transpose** $A^\top$ flips a matrix over its diagonal: rows become columns, so shape
  $(m \times n)$ becomes $(n \times m)$. In NumPy it's `A.T`. One identity to remember:
  $(AB)^\top = B^\top A^\top$ (the order reverses).
- The **identity matrix** $I$ has 1s on the diagonal and 0s elsewhere. $I\mathbf{x} = \mathbf{x}$:
  it's the "do nothing" transformation (`np.eye(n)`).

### 5. The dense layer: $\mathbf{y} = W\mathbf{x} + \mathbf{b}$

Now the payoff. A **dense layer** (also called a **fully connected** or **linear** layer, or
`nn.Linear` in PyTorch) is exactly a matrix-vector product plus a vector:

$$\mathbf{y} = W\mathbf{x} + \mathbf{b}, \qquad W \in \mathbb{R}^{m \times n},\; \mathbf{x} \in \mathbb{R}^{n},\; \mathbf{b},\mathbf{y} \in \mathbb{R}^{m}$$

*Read it as:* "take $n$ input numbers, produce $m$ output numbers. Output $i$ is a weighted sum of
all the inputs (row $i$ of $W$ dotted with $\mathbf{x}$), plus an offset $b_i$."

- $W$ holds the **weights**. Row $i$ is "what output $i$ looks for in the input".
- $\mathbf{b}$ holds the **biases**: one offset per output.
- Each output is one **neuron** (or *unit*). A layer with 16 outputs has 16 neurons.
- Weights and biases together are the layer's **parameters**: the numbers training adjusts.
  Training (Day 8 onwards) is "find the $W$ and $\mathbf{b}$ that make the outputs useful".

**Parameter count.** A dense layer from $n$ inputs to $m$ outputs has $m \cdot n$ weights plus
$m$ biases. From 11 CI features to 16 hidden units, that's $16 \times 11 + 16 = 192$ parameters.
When someone says "a 7B model", they mean about seven billion of these numbers, most of them in
weight matrices of dense layers.

> **Convention alert.** Math writes $W\mathbf{x}$ with $W$ shaped (outputs × inputs). PyTorch's
> `nn.Linear(in_features, out_features)` stores `weight` with shape `(out_features, in_features)`,
> the same as the math. But it computes `x @ weight.T + bias` because inputs arrive as *rows*
> (section 7). The reference lab follows the PyTorch convention so Day 23 feels familiar.

### 6. Why stacking linear layers isn't enough: activations

If one layer is good, two must be better? Not on their own. Two linear layers in a row are
$W_2(W_1\mathbf{x}) = (W_2 W_1)\mathbf{x}$, and $W_2 W_1$ is just *another matrix*. Composing linear
transformations gives a linear transformation. A 100-layer stack of pure matrix multiplies is
mathematically equivalent to **one** layer. The lab verifies this numerically.

The fix is to insert a simple non-linear function between layers: an **activation function**. The
most common is the **ReLU (rectified linear unit)**:

$$\text{ReLU}(z) = \max(0, z)$$

*Read it as:* "keep positive values, replace negatives with zero." Applied element-wise, it's the
"bend" that lets stacked layers represent curved decision boundaries, interactions ("big change
*and* no tests") and everything else that isn't a straight line.

For a yes/no output, the last layer often applies the **sigmoid** function,
$\sigma(z) = 1/(1 + e^{-z})$. It squashes any number into the range $(0, 1)$, so the output can be
read as a probability. You'll derive why on Day 10.

Put together, here's the 2-layer network you'll build today, a tiny **multilayer perceptron
(MLP)**:

```mermaid
flowchart LR
    X["x<br/>11 standardized<br/>CI features"] -->|"W1 (16×11), b1 (16)"| Z1["z1 = W1·x + b1<br/>16 numbers"]
    Z1 -->|ReLU| H["h = max(0, z1)<br/>16 hidden units"]
    H -->|"W2 (1×16), b2 (1)"| Z2["z2 = W2·h + b2<br/>1 number"]
    Z2 -->|sigmoid| P["p ∈ (0, 1)<br/>'failure score'"]
```

$$\mathbf{h} = \text{ReLU}(W_1\mathbf{x} + \mathbf{b}_1), \qquad p = \sigma(W_2\mathbf{h} + b_2)$$

*Read it as:* "transform the 11 features into 16 new features, zero out the negative ones, then
combine those 16 into one score and squash it into (0, 1)." Total parameters:
$(16 \times 11 + 16) + (1 \times 16 + 1) = 209$.

Running data through the network from input to output is the **forward pass**. Today's weights are
random, so the outputs are meaningless. Training them is Days 8, 10 and 21–24. But the
*mechanics* you build today are exactly what PyTorch does inside `model(x)`.

### 7. Batching: many inputs, one matrix multiply

Real systems don't process one input at a time. Stack $B$ input vectors as the rows of a matrix
$X$ (shape $B \times n$). The whole batch goes through the layer in one matrix-matrix multiply:

$$Y = XW^\top + \mathbf{b}$$

*Read it as:* "each row of $Y$ is one example's output; the bias row is broadcast (added) to every
row." Shapes: $(B \times n)(n \times m) \to (B \times m)$. The transpose is there because examples
are rows, while $W$'s rows are neurons.

This is a **batch**, and it's why ML lives on matrix multiplication. One big matmul is far faster
than $B$ small ones. The hardware streams through memory once, keeps every arithmetic unit busy, and
skips the per-call overhead. In the lab, scoring 20,000 runs as one batch is about 40× faster than
looping over them, and that's on a CPU with a tiny network.

> **Infra analogy.** Batching is like bulk inserts versus row-by-row `INSERT`s, or amortizing
> syscall overhead with bigger writes. **Where it breaks:** in online inference, a request that
> waits to join a batch pays extra latency. Model servers solve this with *dynamic batching*
> (Day 48) and LLM servers with *continuous batching* (Day 107). Throughput vs latency is the
> same trade-off you know from load balancers, applied to matmuls.

### 8. Embeddings are rows of a matrix

The CI data has categorical features like `repo` (12 values). How do you feed "svc-billing" into
$W\mathbf{x}$? One way is **one-hot encoding**: a 12-long vector of zeros with a single 1 in
position "svc-billing". Multiply a one-hot vector by a matrix $E$ (shape $12 \times 4$) and the
1 selects exactly one row of $E$:

$$\text{onehot}(i)^\top E = E_{i,:}$$

*Read it as:* "multiplying by a one-hot vector just picks out row $i$."

So instead of a wasteful multiply by mostly zeros, you *look up* row $i$ directly. That's an
**embedding layer**: a matrix of shape (number of categories × embedding dimension) whose rows are
learned vectors, accessed by index. `nn.Embedding` in PyTorch is literally this.

Why it matters:

- Training adjusts the rows so that categories that behave similarly end up with similar vectors.
  Yesterday's cosine similarity then measures "how alike are these two repos/words/users?" (Day 33).
- An LLM's first layer is a token embedding matrix with one row per token in its vocabulary. That's
  tens of thousands of rows, each hundreds to thousands of numbers wide. Text goes in as token IDs
  and comes out as rows of that matrix (Days 61–64).

### 9. What a matmul costs: FLOPs

Each entry of $C = AB$ with shapes $(m \times n)(n \times p)$ is a dot product of length $n$: $n$
multiplications and (about) $n$ additions. There are $m \times p$ entries, so the cost is about

$$\text{FLOPs} \approx 2mnp$$

*Read it as:* "two floating-point operations (a multiply and an add) for every combination of
row, column and inner index."

A **FLOP** is one floating-point operation. Hardware speed is quoted in **FLOP/s** (FLOPs per
second). Some numbers to anchor on:

| Work | FLOPs |
| --- | --- |
| Today's MLP on 20,000 CI runs: $2 \times 20000 \times (11 \cdot 16 + 16 \cdot 1)$ | ≈ 7.7 million |
| One $1024 \times 1024$ by $1024 \times 1024$ matmul | ≈ 2.1 billion |
| One token through a 7-billion-parameter LLM (≈ $2 \times$ parameters) | ≈ 14 billion |

A laptop CPU running NumPy (which calls an optimized BLAS (Basic Linear Algebra Subprograms)
library) manages tens to a couple of hundred **GFLOP/s** (billions per second). The lab measures
yours. A modern data-centre GPU does hundreds of **TFLOP/s** (trillions) at low precision. That gap
of three to four orders of magnitude is why deep learning runs on GPUs (Day 28). On Day 69 you'll
use a cousin of this formula, $\text{FLOPs} \approx 6ND$, to estimate the cost of training an LLM.

> **In production.** FLOPs are only half the story. A matmul also has to *move* the matrices
> through memory, and for small batches the arithmetic finishes before the data arrives. This
> "memory-bound vs compute-bound" distinction explains why LLM token generation is limited by memory
> bandwidth, not FLOPs (Day 73). It's also why batching helps so much: more arithmetic per byte
> moved.

## Build (55 min)

You'll implement matrix multiplication the slow way to prove you understand it, visualize matrices
as transformations, then build and benchmark a real dense layer and 2-layer forward pass on the CI
data.

**Reference solution:**
[`labs/week_02/day_007_dense_layer.py`](../../../labs/week_02/day_007_dense_layer.py), with helpers
in [`labs/week_02/dense.py`](../../../labs/week_02/dense.py) and tests in
[`labs/week_02/test_dense.py`](../../../labs/week_02/test_dense.py). Write your own version in your
`ml-lab` repository first, then compare.

### Step 1 — Matrix multiplication the slow way (10 min)

Write `naive_matmul(A, B)` with three nested loops: over rows $i$ of $A$, columns $j$ of $B$, and
the inner index $k$. Raise a `ValueError` with a helpful message if the inner dimensions differ.

```python
def naive_matmul(A, B):
    m, n = A.shape
    n2, p = B.shape
    if n != n2:
        raise ValueError(f"shape mismatch: ({m}x{n}) @ ({n2}x{p})")
    C = np.zeros((m, p))
    for i in range(m):
        for j in range(p):
            total = 0.0
            for k in range(n):
                total += A[i, k] * B[k, j]
            C[i, j] = total
    return C
```

Check it against the hand example and the shape rules:

```python
W = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, -1.0]])
x = np.array([1.0, 2.0, 3.0]); b = np.array([0.5, -0.5])
print(W @ x, W @ x + b)
```

Expected:

```text
W @ x      = [7. 3.]
W @ x + b  = [7.5 2.5]
naive_matmul agrees: True
(2x3) @ (3x4) -> (2, 4)
(3x4) @ (2x3) -> ValueError (inner dimensions 4 and 2 differ)
(A @ B).T == B.T @ A.T: True
I @ x == x: True
```

**Shape drill (2 min, no code).** Predict the result shape, or "error": `(32, 11) @ (11, 16)`;
`(16, 11) @ (32, 11)`; `(16, 11) @ (32, 11).T`; `(32, 11) @ (16, 11).T`. Then check in Python.
(Answers: `(32, 16)`; error; `(16, 32)`; `(32, 16)`.)

### Step 2 — See matrices as transformations (10 min)

Make a grid of 81 points covering the square from $-1$ to $1$, as an `(81, 2)` array with one point
per row. Apply each matrix from the table in section 3 with `grid @ M.T`, the batch form of
`M @ point`. Plot the moved points and draw the matrix's two columns as arrows.

```python
moved = grid @ M.T
ax.arrow(0, 0, *M[:, 0], color="red")    # where i-hat lands
ax.arrow(0, 0, *M[:, 1], color="blue")   # where j-hat lands
```

Open `labs/week_02/output/day007_transformations.png`. You should see the square stretched,
rotated, sheared into a parallelogram, and finally flattened onto a line, whose title shows
`det = 0.00`.

**What just happened?** In every panel the red and blue arrows, the matrix's columns, are exactly
where the corners $(1, 0)$ and $(0, 1)$ moved to. The rest of the grid followed, staying straight
and evenly spaced. That's what "linear" means. In the last panel, every point landed on one line.
Two different input points can now produce the same output, so the information that told them apart
is gone.

### Step 3 — Prove that linear layers collapse (3 min)

```python
rng = np.random.default_rng(0)
W1, W2 = rng.normal(size=(4, 3)), rng.normal(size=(2, 4))
x = rng.normal(size=3)
print(np.allclose(W2 @ (W1 @ x), (W2 @ W1) @ x), (W2 @ W1).shape)
```

Expected: `True (2, 3)`. Two layers (3 → 4 → 2) are exactly one $2 \times 3$ layer. Without an
activation in between, depth buys nothing.

### Step 4 — A dense layer and a 2-layer network on CI runs (12 min)

Write the building blocks. Follow PyTorch's convention: `W` has shape `(out, in)`, and inputs can
be a single vector or a batch with one example per row:

```python
def init_dense(n_in, n_out, rng):
    W = rng.normal(0.0, 1.0 / np.sqrt(n_in), size=(n_out, n_in))   # small random weights
    b = np.zeros(n_out)
    return W, b

def dense_forward(X, W, b):
    if X.shape[-1] != W.shape[1]:
        raise ValueError(f"input has {X.shape[-1]} features but W expects {W.shape[1]}")
    return X @ W.T + b                     # works for shape (n_in,) and (batch, n_in)

def relu(Z):
    return np.maximum(Z, 0.0)

def sigmoid(Z):
    return np.exp(-np.logaddexp(0.0, -Z))  # 1/(1+e^-z) without overflow warnings

def init_mlp(sizes, seed=0):               # e.g. sizes=[11, 16, 1] -> [(W1, b1), (W2, b2)]
    rng = np.random.default_rng(seed)
    return [init_dense(n_in, n_out, rng) for n_in, n_out in zip(sizes[:-1], sizes[1:])]

def mlp_forward(X, params):                # dense -> ReLU ... dense -> sigmoid
    H = X
    for W, b in params[:-1]:
        H = relu(dense_forward(H, W, b))
    W, b = params[-1]
    return sigmoid(dense_forward(H, W, b))
```

The $1/\sqrt{n_{in}}$ scale keeps the outputs a sensible size. That's **initialization**, which
gets a full treatment on Day 26. The `logaddexp` form of sigmoid avoids overflow warnings for very
negative inputs (try `1 / (1 + np.exp(1000))`).

Now load the CI data, standardize it as you did yesterday, and run the network:

```python
X = standardize(X_raw, *fit_standardizer(X_raw))    # (20000, 11)
params = init_mlp([11, 16, 1], seed=42)              # [(W1, b1), (W2, b2)]
(W1, b1), (W2, b2) = params
batch = X[:4]
H = relu(dense_forward(batch, W1, b1))
out = mlp_forward(batch, params)
```

Expected:

```text
W1 (16, 11) b1 (16,) | W2 (1, 16) b2 (1,)
parameters: 209
batch (4, 11) -> hidden (4, 16) -> output (4, 1)
first 4 scores (untrained, so meaningless): [0.664 0.771 0.793 0.643]
```

Trace the shapes by hand using the shape rule. `(4, 11) @ (11, 16)` gives `(4, 16)`; plus the bias
`(16,)` broadcast over rows gives `(4, 16)`; ReLU keeps the shape; `(4, 16) @ (16, 1)` gives `(4, 1)`.
Writing the shapes next to each line as comments is a habit that will save you hours in PyTorch.

### Step 5 — Batch inference vs one-at-a-time (8 min)

Score all 20,000 runs two ways: a Python loop calling `mlp_forward` on each row, and one call on the
whole matrix. Check they agree.

```python
looped = np.array([mlp_forward(row, params) for row in X]).reshape(-1, 1)
batched = mlp_forward(X, params)
```

Expected (timings vary by machine and load):

```text
20,000 rows | loop: ~130–160 ms | batched: ~3–4 ms | speed-up ~40x | same answer: True
```

**What just happened?** The arithmetic is identical; only the *packaging* changed. The loop pays
Python and NumPy call overhead 20,000 times and multiplies tiny `(11,)` by `(16, 11)` pieces. The
batched version makes two matmul calls that BLAS can run with vector instructions across all cores.
This is the core reason model servers batch requests.

### Step 6 — Count FLOPs and measure FLOP/s (10 min)

Write `matmul_flops(m, n, p)` returning `2 * m * n * p`, and `mlp_flops(batch, sizes)` that sums it
over the layers. Then compare the triple loop with NumPy on a $64 \times 64$ matmul, and measure
NumPy's throughput on bigger square matrices:

```python
for n in (256, 1024, 2048):
    A, B = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    A @ B                                  # warm-up
    t0 = time.perf_counter(); A @ B; dt = time.perf_counter() - t0
    print(n, matmul_flops(n, n, n) / dt / 1e9, "GFLOP/s")
```

Expected shape of the output (your numbers will differ):

```text
forward pass over 20,000 rows: 7,680,000 FLOPs (= 2*N*(11*16 + 16*1) = 2*20000*192)
64x64 matmul: naive Python ~90–170 ms, NumPy ~20 µs (~5,000x faster)
n=  256:    0.03 GFLOP in   ~0.2–3 ms -> ...
n= 1024:    2.15 GFLOP in  ~20–35 ms ->  ~60–110 GFLOP/s
n= 2048:   17.18 GFLOP in ~140–270 ms ->  ~60–120 GFLOP/s
```

**What just happened?** The naive loop and NumPy do the same 524,288 FLOPs for $64^3$, but NumPy
is thousands of times faster: compiled code, vector instructions, cache-aware blocking and multiple
cores. Small matrices (256) don't keep the hardware busy, so FLOP/s is lower and noisier. Large ones
approach the machine's peak. Write down your 1024 number. On Day 28 you'll run the same benchmark on
a GPU and compare.

Back-of-the-envelope: at about 100 GFLOP/s, today's whole 20,000-row forward pass (7.7 MFLOP) costs
well under a millisecond of pure arithmetic. The rest of the ~3 ms is memory traffic and overhead.
That's a small preview of "memory-bound" (Day 73).

### Step 7 — Embeddings as lookups (5 min)

Map each `repo` name to an integer ID (0–11), create a random embedding matrix `E` with shape
`(12, 4)`, and show that lookup equals one-hot multiplication:

```python
repo_ids = df["repo"].map({r: i for i, r in enumerate(REPOS)}).to_numpy()
E = rng.normal(size=(len(REPOS), 4))
print(np.allclose(E[repo_ids[:5]], one_hot(repo_ids[:5], 12) @ E))
```

Expected:

```text
repo ids: [ 4 11 10  1 11]
lookup == one_hot @ E: True | shape (5, 4)
```

Today `E` is random. Once it's trained (Month 2), two repos with similar failure behaviour would
end up with rows that have high cosine similarity: yesterday's tool applied to learned vectors.

### Step 8 — Test it (2 min)

Write tests for: `naive_matmul` matches `@` and rejects bad shapes; `dense_forward` gives the hand
result and the same answer for a single row and a batch; `relu`/`sigmoid` behave (including at
±1000); the MLP's output shape, parameter count and FLOP count; and embedding lookup equals one-hot
matmul.

```bash
uv run pytest labs/week_02/test_dense.py -q
```

Expected: `5 passed`. Run the full reference lab with
`uv run python labs/week_02/day_007_dense_layer.py`. It takes a few seconds.

## Reflect (15 min)

### Check your understanding

1. Compute $\begin{pmatrix} 2 & 1 \\ 0 & -1 \end{pmatrix}\begin{pmatrix} 3 \\ 4 \end{pmatrix}$ by
   hand, using both the row view and the column view.
2. A dense layer maps 768 inputs to 3,072 outputs. What is the shape of its weight matrix (PyTorch
   convention), how many parameters does it have, and how many FLOPs does it cost for a batch of 8?
3. Your forward pass `np.dot(X, W)` fails with "shapes (32,64) and (128,64) not aligned: 64 (dim 1)
   != 128 (dim 0)". The layer's weight has shape `(128, 64)` (`out, in`). What did you forget?
4. Why can't a 10-layer network with no activation functions learn anything a 1-layer network
   can't?
5. What does an embedding layer do, in one sentence, and why is it equivalent to multiplying by a
   one-hot vector?
6. Your batched inference service has great throughput but bad p99 latency at low traffic. Using
   today's ideas, explain the trade-off you're tuning.

<details>
<summary>Answers</summary>

1. Row view: $(2 \cdot 3 + 1 \cdot 4,\; 0 \cdot 3 + (-1) \cdot 4) = (10, -4)$. Column view:
   $3 \cdot (2, 0) + 4 \cdot (1, -1) = (6, 0) + (4, -4) = (10, -4)$.
2. Weight shape `(3072, 768)`. Parameters: $3072 \times 768 + 3072 = 2{,}362{,}368$. FLOPs:
   $2 \times 8 \times 768 \times 3072 \approx 37.7$ million. (This is the size of the MLP block in
   GPT-2 small, which you'll build in Month 4.)
3. The transpose. With inputs as rows you need `X @ W.T` (`(32, 64) @ (64, 128)`), not `X @ W`.
   The error message came from mixing up the two conventions.
4. Composition of linear maps is linear: $W_{10} \cdots W_2 W_1 = W$, a single matrix. Only
   non-linear activations between layers let depth represent curves and interactions.
5. It returns row $i$ of a learned matrix for category $i$. A one-hot vector has a single 1, so
   multiplying it by the matrix picks out exactly that row; the lookup just skips the multiplications
   by zero.
6. Batching raises throughput (more arithmetic per memory access and per call), but each request
   may wait for a batch to fill. At low traffic that wait dominates the tail. Servers cap the wait
   with a maximum queue delay, as in dynamic batching (Day 48).

</details>

### Journal prompt

Pick a system you know well (a load balancer, a CI pipeline, a metrics pipeline) and describe it as
a chain of functions $f_3(f_2(f_1(x)))$. Which stages are "linear" (scaling, summing, weighting)?
Which are "non-linear" (thresholds, max, if-statements)? What would the system lose if you removed
every non-linear stage?

### Study with NotebookLM

Add these sources to your Week 2 notebook:

- this session file,
- 3Blue1Brown's [matrix multiplication as composition](https://www.3blue1brown.com/lessons/matrix-multiplication) lesson,
- the [PyTorch `nn.Linear` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html),
- Horace He's [*Making Deep Learning Go Brrrr From First Principles*](https://horace.io/brrr_intro.html),
- your lab output (shapes, FLOP/s) and journal entry.

Prompts to run:

1. "Give me eight shape-rule drills of the form '(a, b) @ (c, d) → ?', including transposes and
   some that should error. Check my answers one at a time."
2. "Using my sources, explain why a neural network layer is $\mathbf{y} = W\mathbf{x} + \mathbf{b}$,
   why PyTorch computes `x @ W.T + b`, and why activations are needed. Then quiz me."
3. "Summarize the difference between compute-bound and memory-bound operations in a way an
   infrastructure engineer would recognize."

## Stretch goals (optional)

1. **Matmul as many dot products.** Rewrite `naive_matmul` with only two loops, computing each entry
   with `np.dot(A[i], B[:, j])`. Then with one loop over rows. Time all three against `@`. How much
   of the speed-up comes from each loop you remove?
2. **Roofline intuition.** For an $n \times n$ matmul, compute the *arithmetic intensity*: FLOPs
   divided by bytes moved ($3 \times n^2 \times 8$ bytes for float64). Plot it against $n$ next to
   your measured GFLOP/s. Where does throughput stop improving?
3. **float32 vs float64.** Repeat the 2048 benchmark with `rng.normal(size=(n, n)).astype(np.float32)`.
   Is it about 2× faster? (Day 28 explains why ML uses 32-, 16- and even 8-bit numbers.)

## Further reading

- 3Blue1Brown, [*Essence of linear algebra*](https://www.3blue1brown.com/topics/linear-algebra),
  chapters 3–4 (linear transformations; matrix multiplication as composition) and 5 (the
  determinant).
- Deisenroth, Faisal and Ong, [*Mathematics for Machine Learning*](https://mml-book.github.io/),
  chapter 2 (linear algebra: matrices, linear mappings). Free PDF.
- [NumPy linear algebra reference](https://numpy.org/doc/stable/reference/routines.linalg.html) and
  [`numpy.matmul`](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html), including how
  `@` broadcasts over stacked (batched) matrices.
- [PyTorch `torch.nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html):
  the production dense layer, with the exact shape conventions you used today.
- Horace He, [*Making Deep Learning Go Brrrr From First Principles*](https://horace.io/brrr_intro.html):
  compute, memory bandwidth and overhead explained for engineers.

## New terms

matrix, shape, data matrix, linear transformation, rank, determinant, shape rule, transpose,
identity matrix, dense layer (fully connected layer, linear layer), weights, biases, neuron,
parameters, activation function, ReLU (rectified linear unit), sigmoid, multilayer perceptron
(MLP), forward pass, batch, one-hot encoding, embedding layer, initialization, FLOP
(floating-point operation), FLOP/s, GFLOP/s, TFLOP/s
