# Day 3 — NumPy and the array mental model

> **Month 1 · Week 1 · Session 3 of 120** · ~2 hours
> **Prerequisites:** Day 2 (a working `uv` environment; you can run percent-format scripts)
> **You will leave with:** a correct mental model of arrays (memory, shape, dtype, strides), fluency with broadcasting and axis-wise reductions, a measured feel for why vectorized code is fast, and a set of vectorized features computed on the continuous integration (CI) dataset.

## Learning objectives

- **Describe** a NumPy array as a typed block of memory plus shape and strides, and predict whether an operation returns a view or a copy.
- **Apply** the broadcasting rules to predict the result shape of an operation, or the error it raises, before running it.
- **Use** `axis` and `keepdims` in reductions correctly.
- **Measure** the speed difference between a Python loop and a vectorized expression, and explain where it comes from.
- **Create** reproducible random numbers with `np.random.default_rng` and seeds.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Days 1–2 |
| 0:10–0:55 | Learn | Arrays, dtype, memory layout, views vs copies, vectorization, broadcasting, reductions, random generators |
| 0:55–1:45 | Build | Timing, broadcasting drills, shape-debugging drills, CI features |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. What does `uv.lock` contain that `pyproject.toml` doesn't?
2. A notebook shows output that you can't reproduce after **Restart and Run All**. What's the name
   for the cause?
3. Why can two virtual environments on the same machine still behave differently from a colleague's
   environment with the same lockfile?
4. On Day 1 you passed `X` (features) and `y` (labels) to `model.fit`. What kind of Python objects
   do you think scikit-learn turned them into internally?

<details>
<summary>Answers</summary>

1. Exact resolved versions and hashes of every transitive dependency, for every platform.
2. **Hidden state**: cells run out of order, or variables left over from deleted or edited cells.
3. A venv only isolates Python packages. The operating system (OS), C runtime, BLAS (Basic Linear Algebra
   Subprograms) library, central processing unit (CPU) and GPU (graphics processing unit) driver can all differ.
4. NumPy arrays. Almost every Python machine learning (ML) library (scikit-learn, pandas, PyTorch through
   `.numpy()`) speaks NumPy arrays at its boundary, which is why today matters.

</details>

## Learn (45 min)

### Why NumPy is the floor of the ML stack

Every number in ML (a feature, a label, a weight, a gradient, a pixel, a token embedding) ends
up in an **n-dimensional array**. NumPy's `ndarray` is the Python standard for that. pandas
columns are backed by NumPy arrays (or Apache Arrow arrays); scikit-learn's `fit(X, y)` converts
its inputs to NumPy arrays; and a PyTorch **tensor** is the same concept (typed memory + shape
+ strides) with two additions: it can live on a GPU, and it can record operations to compute
gradients automatically (Month 2). If the array mental model is solid, PyTorch will feel familiar
on Day 23.

### An array is a typed block of memory plus a shape

```python
a = np.arange(12, dtype=np.int64).reshape(3, 4)
```

```text
[[ 0  1  2  3]
 [ 4  5  6  7]
 [ 8  9 10 11]]
shape=(3, 4) ndim=2 dtype=int64 itemsize=8B nbytes=96B strides=(32, 8)
```

Three pieces of metadata describe the array:

- **`dtype`**: the type of *every* element (`int64`, `float32`, `bool`, ...). Unlike a Python
  list, an array is homogeneous: one dtype, fixed item size. That's what lets compiled code loop
  over it without checking types.
- **`shape`**: the size along each **axis** (dimension). `(3, 4)` is 3 rows × 4 columns. In ML
  the convention is that axis 0 is the **sample** (row, example) axis and axis 1 is the
  feature axis, so `X.shape == (n_samples, n_features)`.
- **`strides`**: how many *bytes* to jump to move one step along each axis. To go one row down,
  skip 4 elements × 8 bytes = 32 bytes. To go one column right, skip 8 bytes.

The data itself is one contiguous 96-byte buffer: `0, 1, 2, …, 11` in **row-major** (C) order.
Shape and strides are just a *view* of how to index that buffer. For an infra engineer, think of
the buffer as a block device and shape + strides as the filesystem's layout metadata.

```mermaid
flowchart LR
  subgraph Metadata
    S["shape (3, 4)"]
    T["strides (32, 8) bytes"]
    D["dtype int64 (8 bytes)"]
  end
  subgraph Buffer["Contiguous memory: 96 bytes"]
    B["0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11"]
  end
  Metadata --> Buffer
```

### Views vs copies

Because shape and strides are separate from data, many operations create a new header that
points at the **same buffer**. That's a **view**. Others allocate a new buffer: a **copy**.

| Operation | Result | Why |
| --- | --- | --- |
| Basic slicing `a[1, :]`, `a[:, ::2]` | View | Expressible as new offset + strides |
| `a.T`, `a.reshape(...)` (usually) | View | Transpose just swaps strides: `(32, 8)` → `(8, 32)` |
| Fancy indexing `a[[0, 2]]`, boolean masks `a[a > 5]` | Copy | Arbitrary element selection can't be described by strides |
| Arithmetic `a + 1`, `np.log1p(a)` | New array | Results need new memory |
| `a.copy()` | Copy | Explicit |

Views are why NumPy is fast and memory-efficient (slicing a 10 GB array is free). They're also a
classic bug: writing into a view writes into the original. In the lab, `row_slice[0] = 999`
changes `a[1, 0]` to 999. If a function "cleans" a slice of your training data in place, the
original data is modified too. When in doubt, `np.shares_memory(x, y)` tells you.

### dtypes bite

Arrays use fixed-width machine types, so they don't behave like Python's unbounded integers:

```text
int8 100 + 120 = -36 (silent overflow wraps around)
float32 1e8 + 1 == 1e8 ? True
[1, 2, nan] has dtype float64 once NaN appears
```

- Integers silently wrap on overflow: no exception, wrong answer.
- `float32` has about 7 significant decimal digits, so adding 1 to 100 million is lost. ML uses
  `float32` (and smaller: `float16`, `bfloat16`, `int8`) heavily because it halves memory and
  doubles throughput compared with `float64`. Month 6 is mostly about trading precision for
  speed on purpose (**quantization**).
- `NaN` ("not a number", the marker for missing floats) only exists for floating-point types, so
  a single missing value turns an integer column into `float64`. You'll see this in pandas
  tomorrow.

### Vectorization: why it's fast

A Python `for` loop over a million numbers runs the interpreter a million times: fetch the next
object, check its type, look up `+`, allocate a new Python float, increment reference counts.
**Vectorization** means expressing the computation on whole arrays (`np.log1p(added + deleted)`)
so that NumPy runs one tight loop in compiled C over a contiguous, homogeneous buffer. That loop
can use SIMD (single instruction, multiple data) CPU instructions that process 4–16 numbers per
instruction, and it doesn't create a Python object per element.

From the lab, on one machine (yours will differ):

```text
python loop :    262.7 ms
numpy       :     42.0 ms
speedup     :        6x   (same results: True)
sum of squares: loop 104.4 ms vs numpy 7.00 ms -> 15x
```

Across repeated runs on the reference machine the first speedup ranged from about 6x to 10x and
the sum-of-squares speedup from about 10x to several hundred x, depending on load and caching.
The lesson isn't a specific number; it's that **an order of magnitude or more is normal**, and
that the gap grows when NumPy can hand the work to a BLAS routine (`values @ values`).

**In production:** GPUs take this idea to the extreme. A GPU has thousands of simple cores that
execute the *same* instruction on different data. A model's forward pass is a handful of big
array operations (matrix multiplies, element-wise functions), which is precisely the workload GPUs
are built for. Code written as Python loops over elements can't use them at all. Thinking in whole
arrays is the habit that makes your Month 2 PyTorch code fast.

### Broadcasting

**Broadcasting** is how NumPy combines arrays with different shapes without copying data. The
rules:

1. Line the shapes up **from the right**.
2. Each pair of dimensions must be **equal**, or one of them must be **1**. (A missing leading
   dimension counts as 1.)
3. Dimensions of size 1 are stretched (virtually, with stride 0) to match.

| Left shape | Right shape | Result | Example use |
| --- | --- | --- | --- |
| `(5, 3)` | `(3,)` | `(5, 3)` | Subtract per-column means: `X - X.mean(axis=0)` |
| `(4, 3)` | `(4,)` | **Error** | Trying to scale each *row*: right-aligned, 3 ≠ 4 |
| `(4, 3)` | `(4, 1)` | `(4, 3)` | Scale each row: `X * w[:, None]` |
| `(24, 1)` | `(1, 3)` | `(24, 3)` | Outer comparison: every hour vs every threshold |
| `(4,)` | `(4, 1)` | `(4, 4)` | **Silent bug**: you wanted `(4,)` |

The last row is the dangerous one. Subtracting a column vector `(4, 1)` from a flat vector
`(4,)` gives a 4×4 matrix of every pairwise difference, with no error. If you then take the mean,
you get a plausible-looking number. This exact bug (predictions shaped `(n,)`, labels shaped
`(n, 1)`) silently breaks loss calculations in real training code. Defence: **print shapes**, and
assert them at function boundaries.

`None` (or `np.newaxis`) inside an index inserts a size-1 axis: `w[:, None]` turns `(4,)` into
`(4, 1)`. `x.ravel()` or `x.reshape(-1)` flattens back.

Standardizing features is the canonical broadcasting example (`standardize` in the lab):

```python
mean = X.mean(axis=0)          # (n_features,)
std = X.std(axis=0)            # (n_features,)
Z = (X - mean) / std           # (n, f) op (f,) -> (n, f)
```

### Axis-wise reductions

A **reduction** (sum, mean, max, std, argmax ...) collapses one or more axes. The `axis` argument
names the axis that **disappears**:

```text
m = [[1, 2, 3],
     [4, 5, 6]]
sum(axis=0) = [5 7 9]  shape (3,)     # collapse rows -> one value per column
sum(axis=1) = [ 6 15]  shape (2,)     # collapse columns -> one value per row
sum(axis=1, keepdims=True).shape = (2, 1)
```

`keepdims=True` keeps the collapsed axis with size 1, so the result broadcasts back against the
original: `m / m.sum(axis=1, keepdims=True)` normalizes each row to sum to 1. That's exactly the
last step of the **softmax** function you'll meet in Month 2, which turns a row of scores into
probabilities. In ML terms: `axis=0` on `X` gives
per-feature statistics; `axis=1` gives per-sample statistics.

### Random generators and seeds

ML uses randomness everywhere: train/test splits, weight initialization, data shuffling,
dropout, sampling from a language model. NumPy's modern application programming interface (API) is an explicit **generator** object:

```python
rng = np.random.default_rng(42)   # seeded: same numbers every run
rng.normal(size=3); rng.integers(0, 10, size=5); rng.permutation(100)
```

- A **seed** makes a run repeatable. That's the first of the "builds are nondeterministic" fixes
  from Day 1. (Full reproducibility also needs pinned data, code and library versions; Week 4.)
- Pass the generator into functions instead of using global state (`np.random.seed(...)` is
  the legacy API; avoid it). Independent components get independent streams via
  `rng.spawn(n)`, so adding a random call in one place doesn't shift the numbers everywhere else.
- Results that only hold for one seed aren't results. From Day 12 you'll report metrics across
  several seeds.

## Build (50 min)

The reference solution is
[`labs/week_01/day_003_numpy.py`](../../../labs/week_01/day_003_numpy.py) with tests in
[`labs/week_01/test_day_003.py`](../../../labs/week_01/test_day_003.py). Create your own
`notebooks/day_003_numpy.py` in `ml-lab` and write the code yourself, peeking only when stuck. Run
the reference at any point with:

```bash
uv run python labs/week_01/day_003_numpy.py
```

### Step 1 — Inspect memory (5 min)

Create `a = np.arange(12, dtype=np.int64).reshape(3, 4)` and print `shape`, `dtype`, `nbytes` and
`strides`. Then predict, *before running*, whether each of these shares memory with `a`:
`a[1, :]`, `a[[0, 2], :]`, `a.T`. Check with `np.shares_memory`. Write `999` into the slice and
print `a`.

Expected:

```text
slice shares memory : True
fancy shares memory : False
transpose strides   : (8, 32), C-contiguous? False
a[1, 0] after writing to the slice: 999
```

**What just happened?** The transpose has the same buffer but swapped strides, so walking along
a "row" of `a.T` jumps 32 bytes at a time. It's no longer **C-contiguous** (rows aren't adjacent
in memory). Some operations will copy it to make it contiguous; deep learning frameworks care
about this a lot for performance.

### Step 2 — Loop vs vectorized timing (10 min)

Write two functions that compute `log(1 + lines_added + lines_deleted)`: `log_churn_loop` with a
Python `for` loop and `math.log1p`, and `log_churn_vectorized` with `np.log1p` on whole arrays.
Generate a million random values with `rng = np.random.default_rng(42)` and time both with
`time.perf_counter()`, keeping the best of three runs. Check that the results match with
`np.allclose`.

Then time a sum of squares both ways: `sum(v * v for v in values_list)` vs `values @ values`.

Expected shape of the output (numbers vary by machine and load):

```text
python loop :    262.7 ms
numpy       :     42.0 ms
speedup     :        6x   (same results: True)
sum of squares: loop 104.4 ms vs numpy 7.00 ms -> 15x
```

**What just happened?** Same answer, an order of magnitude less time. Why the *best* of three
runs? The first run pays one-off costs (memory allocation, CPU caches warming up), and other
processes add noise. Benchmarking ML code has the same pitfalls as benchmarking any service:
warm up, repeat, report the distribution or the best case, and say which.

### Step 3 — Broadcasting drills (10 min)

1. Write `standardize(X)` that z-scores each column using broadcasting. Make constant columns
   (standard deviation 0) come out as 0 instead of dividing by zero. Test it on
   `X = rng.normal(loc=[10, 200, 3], scale=[2, 50, 1], size=(5, 3))`.
2. Build a `(24, 3)` boolean grid answering "is hour *h* earlier than threshold *t*?" for hours
   0–23 and thresholds `[6, 12, 18]`, with no loop.
3. Normalize each row of `m = [[1, 2, 3], [4, 5, 6]]` to sum to 1.

Expected:

```text
X.shape=(5, 3), X.mean(axis=0).shape=(3,) -> Z.shape=(5, 3)
column means after standardize: [0. 0. 0.]
column stds  after standardize: [1. 1. 1.]
outer comparison grid shape: (24, 3)
row-normalized:
[[0.16666667 0.33333333 0.5       ]
 [0.26666667 0.33333333 0.4       ]]
```

### Step 4 — Shape-debugging drills (15 min)

Each snippet below is broken. For each one, **write down the error you expect** (or the wrong
shape), then run it, then fix it. `batch = np.ones((4, 3))` is 4 CI runs × 3 features, and
`row_scale = np.array([1.0, 2.0, 3.0, 4.0])` is one number per run.

| Drill | Broken code | Goal |
| --- | --- | --- |
| D1 | `batch * row_scale` | Multiply each row by its own scale |
| D2 | `batch @ np.ones((4, 1))` | One score per run from a weight per feature |
| D3 | `np.concatenate([batch, np.ones(4)], axis=1)` | Add a 4th feature column of ones |
| D4 | `batch.reshape(5, -1)` | Split the 12 values into equal rows |
| D5 | `col - target` with `col.shape == (4,)`, `target.shape == (4, 1)` | Per-run error, shape `(4,)` |

<details>
<summary>Errors and fixes</summary>

```text
D1 scale each row : ValueError: operands could not be broadcast together with shapes (4,3) (4,)
                    fixed -> shape (4, 3)
D2 matmul weights : ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,
                    fixed -> shape (4, 1)
D3 stack features : ValueError: all the input arrays must have same number of dimensions, but the array at index 0 has 2 d
                    fixed -> shape (4, 4)
D4 reshape        : ValueError: cannot reshape array of size 12 into shape (5,newaxis)
                    fixed -> shape (2, 6)
D5 silent         : (col - target).shape = (4, 4)  (wanted (4,))
                    fixed -> shape (4,)
```

- **D1:** shapes align from the right: `(4, 3)` vs `(4,)` compares 3 with 4. Fix:
  `batch * row_scale[:, None]` → `(4, 3)` vs `(4, 1)`.
- **D2:** a matrix multiply needs the inner dimensions to match: `(4, 3) @ (3, 1)` (Day 7 covers
  matrix shapes properly). The weight
  vector needs one entry per *feature*, not per run. Fix: `batch @ np.ones((3, 1))`.
- **D3:** `concatenate` doesn't broadcast; both inputs need 2 dimensions. Fix: `np.ones((4, 1))`
  (or `np.column_stack`).
- **D4:** 12 elements can't fill rows of equal length when there are 5 rows. Fix: any divisor of
  12, such as `reshape(2, -1)` → `(2, 6)`. (`-1` means "work this dimension out".)
- **D5:** no error: `(4,)` vs `(4, 1)` broadcasts to `(4, 4)`. Fix: `col - target.ravel()`. Then
  add `assert err.shape == col.shape` so it can't come back.

</details>

### Step 5 — Vectorized features on the CI dataset (10 min)

Load the data with `load_ci_runs()` from `labs.common.data`, convert columns with `.to_numpy()`,
and build a feature matrix with `np.column_stack`, using **no Python loops**:

1. `log_churn` = `log1p(lines_added + lines_deleted)`.
2. `test_ratio` = `tests_changed / files_changed`, with 0 where `files_changed` is 0. Use
   `np.divide(..., where=...)` as in the reference `safe_ratio`.
3. `off_hours` = 1.0 if `hour_of_day` is 22–23 or 0–5, else 0.0.

Then compute the failure rate for off-hours vs daytime runs with a boolean mask, and the failure
rate for every hour at once with `np.bincount` (see `rate_by_group`).

Expected:

```text
feature matrix: shape=(20000, 3), dtype=float64, 469 KiB
first 3 rows [log_churn, test_ratio, off_hours]:
[[2.996 0.286 1.   ]
 [2.944 0.4   1.   ]
 [3.296 0.667 1.   ]]
standardized means ~0: True, stds ~1: True
failure rate off-hours : 25.5%  (6,650 runs)
failure rate daytime   : 20.5%  (13,350 runs)
hourly failure rate: min 18.7% (hour 19), max 27.7% (hour 22)
```

(KiB is a kibibyte, 1,024 bytes: 20,000 × 3 × 8 bytes = 469 KiB.)

**What just happened?** You did **feature engineering**: turning raw columns into numbers that
are more useful to a model. A log of churn tames huge values; a ratio captures "did this change
come with tests?"; a mask captures "was this a late-night run?". Off-hours runs fail more often
(25.5% vs 20.5%) in this dataset. That's an observation, not yet a reason; Day 4 is about
finding patterns like this systematically, and Day 15 is about building features properly.

Finally, run the tests:

```bash
uv run pytest labs/week_01/test_day_003.py -q
```

Copy one or two of them into `ml-lab/tests/`, adapted to your own function names, and push.

## Reflect (15 min)

### Check your understanding

1. `X` has shape `(1000, 8)`. What are the shapes of `X.mean(axis=0)`, `X.mean(axis=1)` and
   `X.mean(axis=1, keepdims=True)`?
2. You slice `train = data[:800]`, then run `train -= train.mean(axis=0)`. What has happened to
   `data`?
3. Which of these broadcast, and to what shape? `(3, 1)` with `(1, 4)`; `(5, 2)` with `(5,)`;
   `(8, 1, 6)` with `(7, 1)`.
4. Why is a Python loop over a NumPy array often *slower* than the same loop over a Python list?
5. Why would you pass an `rng` object into a function rather than calling `np.random.seed(0)` at
   the top of your script?
6. Your loss function returns a suspiciously large number. Predictions have shape `(256,)` and
   labels have shape `(256, 1)`. What happened?

<details>
<summary>Answers</summary>

1. `(8,)`, `(1000,)` and `(1000, 1)`.
2. `train` is a view (basic slicing), and `-=` is in place, so the first 800 rows of `data` were
   centred too. Use `data[:800].copy()` or a non-in-place `train = train - ...`.
3. `(3, 4)`; error (2 vs 5 from the right); `(8, 7, 6)`.
4. Each element access has to wrap a raw machine number in a new Python object, so you pay the
   interpreter overhead *plus* boxing. Either stay in Python lists or go fully vectorized.
5. Global seeding couples every random call in the program: adding one call anywhere shifts all
   later numbers. An explicit generator makes each component's randomness local, testable and
   independent (`spawn`).
6. `(256,) - (256, 1)` broadcast to `(256, 256)`, so the loss averaged every prediction against
   every label. Flatten the labels or assert shapes.

</details>

### Journal prompt

In `ml-lab/journal/day-003.md`: explain broadcasting to a platform engineer in three sentences
with no jargon (the Feynman check). Then write one infra analogy for views vs copies (hint:
copy-on-write, symlinks, or bind mounts) and say where it breaks.

### Study with NotebookLM

Add to your Week 1 notebook:

- this session file,
- the NumPy [broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) and
  [copies and views](https://numpy.org/doc/stable/user/basics.copies.html) pages (as web URLs).

Prompts to run:

1. "Generate 8 flashcards on broadcasting rules. Each front should be a pair of shapes and each
   back the result shape or 'error' with the reason."
2. "Using only the NumPy copies-and-views page, list which operations return views and which
   return copies, and explain the stride-based reason."
3. "Explain why vectorized NumPy code is faster than Python loops, then connect it to why GPUs are
   used for neural networks. Cite the passages you used."

## Stretch goals (optional)

- Read about `np.einsum` and rewrite `batch @ w` and the row normalization with it. You'll see
  `einsum` notation again in attention code in Month 4.
- Time `X.sum(axis=0)` vs `X.sum(axis=1)` for a large C-ordered `X` and for `np.asfortranarray(X)`.
  Explain the difference using strides and CPU caches.
- Work through the first chapters of Nicolas Rougier's free book *From Python to NumPy* (link
  below).

## Further reading

- NumPy, [NumPy: the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html).
- NumPy, [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) and [Copies and views](https://numpy.org/doc/stable/user/basics.copies.html).
- NumPy, [Random Generator](https://numpy.org/doc/stable/reference/random/generator.html). Why `default_rng` replaced the legacy API.
- C. R. Harris et al., [*Array programming with NumPy*](https://www.nature.com/articles/s41586-020-2649-2) (Nature, 2020). Readable overview of the array model by the maintainers.
- S. van der Walt, S. C. Colbert, G. Varoquaux, [*The NumPy array: a structure for efficient numerical computation*](https://arxiv.org/abs/1102.1523) (2011). Strides and views explained.
- N. P. Rougier, [*From Python to NumPy*](https://www.labri.fr/perso/nrougier/from-python-to-numpy/). Free book on vectorized thinking.

## New terms

n-dimensional array (ndarray), tensor, dtype, shape, axis, sample, strides, row-major (C order), view, copy, C-contiguous, quantization, NaN (not a number), vectorization, SIMD (single instruction, multiple data), broadcasting, reduction, softmax, generator (random), seed, feature engineering
