# Day 6 — Linear algebra I: vectors and similarity

> **Month 1 · Week 2 · Session 6 of 120** · ~2 hours
> **Prerequisites:** Day 3 (NumPy arrays, shapes, broadcasting, vectorization) and Day 4 (the CI-runs dataset: its skewed counts and the missing `cache_hit` values)
> **You will leave with:** a tested "find the 5 most similar past CI runs" search that uses cosine similarity and Euclidean distance on standardized vectors.

## Learning objectives

- **Explain** a vector in two ways, as an arrow in space and as a row of features, and translate between the two pictures.
- **Compute** L1 and L2 norms, Euclidean distance, the dot product and cosine similarity by hand and in NumPy.
- **Interpret** the dot product geometrically, and say when cosine similarity is the right measure and when distance is.
- **Diagnose** why unscaled features break distance-based methods, and fix it with standardization.
- **Implement** a vectorized nearest-neighbour search over 20,000 CI runs, with tests.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Week 1 |
| 0:10–0:50 | Learn | Vectors, norms, distance, dot product, cosine similarity, scaling |
| 0:50–1:45 | Build | "Find similar CI runs" search, raw vs standardized, cosine vs Euclidean, tests |
| 1:45–2:00 | Reflect | Check your understanding, journal, NotebookLM |

## Warm-up (10 min)

This week is "the math you actually need". It builds directly on the NumPy and pandas work from
Week 1, so start by pulling that back into memory. Answer from memory first, then check.

1. You have an array `X` with shape `(20000, 11)` and an array `m` with shape `(11,)`. What does
   `X - m` do, and what is the shape of the result?
2. In the CI-runs dataset, which column is "leaky", and why can't you use it to predict failure?
3. `lines_added` has a mean of about 52 but a median far lower. What does that tell you about its
   distribution, and what transform did you reach for?
4. What is the Feynman technique from Day 5, and how could you use it on today's material?

<details>
<summary>Answers</summary>

1. Broadcasting: NumPy stretches `m` across all 20,000 rows and subtracts it from each row. The
   result has shape `(20000, 11)`. You will use exactly this today to standardize every column at
   once.
2. `build_duration_sec`. It's only known after the run finishes, and failed runs stop early, so it
   reveals the label. A model that uses it looks brilliant offline and is useless in production.
3. The distribution is right-skewed: most changes are small, and a few huge ones drag the mean up.
   A log transform (`np.log1p`) pulls the long tail in.
4. Explain a concept in plain language as if to a newcomer, notice where you stumble, then go back
   and fill the gaps. Try it at the end of today on "what does a dot product measure?"

</details>

## Learn (40 min)

### How to approach math week

You probably last did linear algebra at university, as a pile of rules about rows and columns. This
week takes a different route. Every idea comes in three passes:

1. **A picture**: arrows, slopes, bell curves. If you can draw it, you understand it.
2. **A small example by hand**: two or three numbers you can check in your head.
3. **Notation, then NumPy**: the formula, read aloud in plain English, then the one line of code
   that does it for a million rows.

You don't need proofs. You need fluency: when a paper or a PyTorch error message says "dot
product", "norm" or "shape mismatch", you should picture what's happening. Two free resources pair
perfectly with this week. Watch them at 1.25× speed on your commute:

- 3Blue1Brown, [*Essence of linear algebra*](https://www.3blue1brown.com/topics/linear-algebra).
  Chapters 1–3 and 9 (dot products) for today, 3–4 for tomorrow.
- Deisenroth, Faisal and Ong, [*Mathematics for Machine Learning*](https://mml-book.github.io/)
  (free PDF). Chapter 3, sections 3.1–3.4 (norms, inner products, lengths, distances, angles) is
  today's reading if you want the formal version.

### 1. Two pictures of a vector

A **vector** is an ordered list of numbers. That's all. What makes vectors useful is that you can
see them in two ways at once.

**Picture 1: an arrow (or a point) in space.** The vector $(3, 4)$ is an arrow from the origin to
the point 3 units right and 4 units up. With two numbers you can draw it on paper. With three you
can imagine it in a room. With 11 or 768 numbers you can't picture it, but every rule you learn in
2D still holds. That's the trick of linear algebra: build intuition in 2D, trust the math in high
dimensions.

**Picture 2: a row of features.** In machine learning (ML), a vector is usually one *thing*
described by numbers. One CI (continuous integration) run from our dataset might be:

| lines_added | lines_deleted | files_changed | tests_changed | … | cache_hit |
| --- | --- | --- | --- | --- | --- |
| 409 | 14 | 3 | 0 | … | 1.0 |

That row is a **feature vector**: one point in an 11-dimensional space, one axis per feature. The
number of entries is the vector's **dimension**. Notation:

$$\mathbf{x} = (x_1, x_2, \dots, x_d) \in \mathbb{R}^d$$

*Read it as:* "$\mathbf{x}$ is a list of $d$ real numbers; $x_1$ is the first one." Bold lowercase
letters are vectors; plain letters with subscripts are single numbers (**scalars**).

The big idea for today is this: **once your data is a set of points in space, "similar" becomes
"close".** Two CI runs that are similar should sit near each other. A new run's nearest neighbours
are the past runs most like it. This idea runs through the whole course:

- k-nearest neighbours classifiers (later this month, as a baseline),
- **embeddings**: learned vectors for words, code, images and users (Day 7 intuition, Day 33 in
  depth),
- semantic search and retrieval-augmented generation (RAG) (Days 76–77), where "find relevant
  documents" means "find the nearest vectors",
- attention inside large language models (LLMs) (Day 63), which is literally a dot product between
  vectors to score "how relevant is this token to that one".

> **Infra analogy.** A feature vector is like a metrics sample at one timestamp: a fixed schema of
> numeric fields (CPU, memory, request rate…) for one entity. **Where it breaks:** a metrics sample
> is just a record. A vector lives in a *space* with geometry: lengths, angles and distances mean
> something, and the units of each field change that geometry. Hold that thought for section 5.

### 2. How long is a vector? Norms

A **norm** measures a vector's length (its "size"). There are several. Two matter most.

The **L2 norm** (Euclidean length) is the straight-line length of the arrow, Pythagoras in any
number of dimensions:

$$\|\mathbf{x}\|_2 = \sqrt{x_1^2 + x_2^2 + \dots + x_d^2} = \sqrt{\sum_{i=1}^{d} x_i^2}$$

*Read it as:* "square every component, add them up, take the square root."

The **L1 norm** (Manhattan or taxicab length) adds up absolute values, like walking city blocks:

$$\|\mathbf{x}\|_1 = \sum_{i=1}^{d} |x_i|$$

*Read it as:* "how far you walk if you can only move along the axes."

**By hand:** for $\mathbf{a} = (3, 4)$, $\|\mathbf{a}\|_2 = \sqrt{9 + 16} = 5$ and
$\|\mathbf{a}\|_1 = 3 + 4 = 7$. The crow flies 5; the taxi drives 7.

```python
import numpy as np
a = np.array([3.0, 4.0])
np.linalg.norm(a)          # 5.0  (L2 is the default)
np.linalg.norm(a, ord=1)   # 7.0
```

**Where norms show up later:** L1 and L2 regularization penalize large weight vectors (Day 13);
gradient clipping caps the L2 norm of the gradient so training doesn't explode (Month 2); and
embedding models often normalize vectors to length 1 (a **unit vector**) so only direction
matters (Day 76).

### 3. How far apart are two points? Distance

The **Euclidean distance** between two points is the L2 norm of their difference. Subtract
component by component to get the arrow from one point to the other, then measure it:

$$d(\mathbf{a}, \mathbf{b}) = \|\mathbf{a} - \mathbf{b}\|_2 = \sqrt{\sum_{i=1}^{d} (a_i - b_i)^2}$$

*Read it as:* "for each feature, how different are the two runs? Square those differences, add them
up, square-root the total."

**By hand:** $\mathbf{a} = (3, 4)$, $\mathbf{b} = (4, 3)$. The difference is $(-1, 1)$, so the
distance is $\sqrt{1 + 1} = \sqrt{2} \approx 1.414$.

Notice that the squared differences are *added*. A feature contributes to distance in proportion to
how much it varies, squared. That's the root of the scaling problem in section 5.

### 4. The dot product: how much do two vectors agree?

The **dot product** multiplies matching components and adds them up:

$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{d} a_i b_i = a_1 b_1 + a_2 b_2 + \dots + a_d b_d$$

*Read it as:* "pair up the entries, multiply each pair, sum the products." The result is a single
number.

**By hand:** $(3, 4) \cdot (4, 3) = 3 \times 4 + 4 \times 3 = 24$.

That definition is easy to compute but says nothing about *meaning*. The geometric definition does:

$$\mathbf{a} \cdot \mathbf{b} = \|\mathbf{a}\|_2 \, \|\mathbf{b}\|_2 \cos\theta$$

*Read it as:* "the dot product is the two lengths multiplied together, times the cosine of the angle
$\theta$ between the arrows." Both definitions always give the same number. 3Blue1Brown's dot
product chapter shows why, and it's worth 14 minutes.

So the dot product mixes two things: **how long** the vectors are and **how aligned** they are.

- Pointing the same way ($\theta = 0°$, $\cos\theta = 1$): large and positive.
- At right angles ($\theta = 90°$, $\cos\theta = 0$): exactly zero. The vectors are
  **orthogonal**; they share nothing.
- Pointing in opposite directions ($\theta = 180°$, $\cos\theta = -1$): large and negative.

Another way to see it: $\mathbf{a} \cdot \mathbf{b}$ measures how far $\mathbf{a}$ reaches *in the
direction of* $\mathbf{b}$ (its projection), scaled by $\mathbf{b}$'s length.

```mermaid
flowchart LR
    A["a · b > 0<br/>same general direction"] --- B["a · b = 0<br/>at right angles"] --- C["a · b < 0<br/>opposite directions"]
```

**Why you should care.** The dot product is the single most common operation in ML:

- A linear model's score for an input is $\mathbf{w} \cdot \mathbf{x} + b$: a dot product between
  learned weights and the features (Day 10).
- Every neuron in a neural network computes a dot product and then applies a non-linear function
  (Day 7, Day 21).
- Matrix multiplication is just many dot products at once (Day 7). That's what GPUs (graphics
  processing units) are built to do fast.
- In a transformer, the attention score between two tokens is a dot product between a "query"
  vector and a "key" vector (Day 63). When people say an LLM "attends" to a word, they mean that
  dot product was large.

### 5. Cosine similarity: direction only

Rearranging the geometric definition gives **cosine similarity**, the cosine of the angle between
two vectors:

$$\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \, \|\mathbf{b}\|_2}$$

*Read it as:* "take the dot product, then divide out both lengths so only the angle is left." It
always lies between $-1$ (opposite) and $+1$ (same direction), with 0 meaning unrelated
(orthogonal).

**By hand:** $\cos((3,4), (4,3)) = 24 / (5 \times 5) = 0.96$. Nearly the same direction.

Now take $\mathbf{c} = (6, 8)$, the same direction as $\mathbf{a}$ but twice as long:

- $\cos(\mathbf{a}, \mathbf{c}) = 1.0$. Cosine says they are identical.
- $d(\mathbf{a}, \mathbf{c}) = \|(-3, -4)\| = 5$. Distance says they are far apart.

Neither is wrong. They answer different questions:

| Question | Use |
| --- | --- |
| "Do these have the same *mix* or *pattern*?" | Cosine similarity (ignores magnitude) |
| "Are these the same *size* and *shape*?" | Euclidean distance (magnitude matters) |

For text, cosine is usually right: a long document and a short one about the same topic should
match, and length mostly reflects word count. For CI runs, magnitude matters. A 4,000-line change
touching 40 files is *not* "the same" as a 40-line change touching 4 files, even if the
proportions match. But as you'll see in the lab, on standardized data the two measures often agree.

**A useful identity.** Expand the squared distance and you get

$$\|\mathbf{a} - \mathbf{b}\|_2^2 = \|\mathbf{a}\|_2^2 + \|\mathbf{b}\|_2^2 - 2\,\mathbf{a} \cdot \mathbf{b}$$

*Read it as:* "squared distance is the two squared lengths minus twice the dot product." If every
vector is normalized to length 1, this becomes $2 - 2\cos(\mathbf{a}, \mathbf{b})$. So for unit
vectors, ranking by cosine, by dot product and by Euclidean distance gives *exactly the same
order*. That's why many embedding models normalize their outputs, and why vector databases let you
pick any of the three.

> **In production.** When you configure a vector index (Azure AI Search, pgvector, Qdrant…), you
> choose a similarity metric. It must match how the embedding model was trained. Use cosine or
> dot product for normalized sentence embeddings. Picking the wrong one doesn't throw an error; it
> silently gives worse search results. This is the kind of quiet failure ML systems are full of.

### 6. Why scale matters: standardization

Here is the trap. In the CI dataset, `author_tenure_days` has a standard deviation of about 503
(days), while `dependency_update` is 0 or 1 with a standard deviation of about 0.39. Distance adds
up *squared* differences, so a typical tenure difference of a few hundred days contributes
hundreds of thousands to the sum. A 0-vs-1 dependency flag contributes 1. In the lab you'll measure
it: on raw features, **about 94% of the squared distance between two random runs comes from
`author_tenure_days` alone**. The "similarity search" is really a "similar tenure" search.

> **Infra analogy.** It's like building one "node load score" by adding CPU in cores to memory in
> bytes. The bytes win, whatever the CPU is doing. **Where it breaks:** in infra you'd convert to
> percentages of capacity. In ML there's no natural "capacity", so you rescale by the data's own
> spread instead.

The standard fix is **standardization** (also called z-scoring). For each feature column, subtract
its mean and divide by its standard deviation:

$$z_i = \frac{x_i - \mu_i}{\sigma_i}$$

*Read it as:* "for feature $i$, how many standard deviations above or below average is this run?"
Here $\mu_i$ (mu) is the feature's mean and $\sigma_i$ (sigma) its standard deviation across the
dataset.

After standardizing, every column has mean 0 and standard deviation 1, so each contributes roughly
equally to distances (about 9–10% each, in the lab). A **z-score** of $+2$ on `lines_added` means
"two standard deviations bigger than a typical change", whatever the original units.

**By hand:** if tenure has $\mu = 505$ and $\sigma = 503$, a 355-day author gets
$z = (355 - 505)/503 \approx -0.30$: a bit less experienced than average.

Three details that will matter later:

1. **Fit on training data only.** $\mu$ and $\sigma$ are *learned from data*. In a real
   train/test workflow you compute them on the training set and reuse them on new data. If you
   compute them on everything, information from the test set leaks into training. Day 11 covers
   this data leakage trap; scikit-learn's `StandardScaler` stores the fitted values for you.
2. **Skew still hurts.** Standardizing doesn't fix a long tail. One 4,000-line change is still about
   34 standard deviations from the mean and will dominate any distance it's part of. Applying
   `np.log1p` first (Day 4) often helps. Try it in the stretch goals.
3. **Scaling matters far beyond search.** Gradient descent converges faster on standardized
   features (you'll see it dramatically on Days 8 and 10), and regularization penalties are only
   fair when features share a scale (Day 13).

**One more connection.** Cosine similarity on *standardized* vectors compares the *pattern* of
above/below-average values. The Pearson correlation you met on Day 4 is exactly the cosine
similarity of two mean-centred vectors. Same math, different clothes.

### 7. From "similar" to "predictive": nearest neighbours

Once you can find similar runs, you have a model. A **k-nearest neighbours (kNN)** classifier
predicts a new run's outcome by looking at the $k$ most similar past runs and taking a vote: if 4
of its 5 neighbours failed, predict failure. There's no training step at all; the "model" is the
stored data plus a distance function.

In the lab you'll test whether this works on CI runs: do failed runs tend to have failed
neighbours? (Spoiler: a little. The signal is real but weak, which tells you something about this
problem.)

Brute-force search compares the query with every stored vector: $N$ vectors of $d$ numbers is
about $N \times d$ multiply-adds per query. That's trivial for 20,000 runs. It's not trivial for a
billion document chunks. Production vector databases use **approximate nearest neighbour (ANN)**
indexes such as HNSW (Hierarchical Navigable Small World graphs), which trade a little accuracy
for orders-of-magnitude speed. You'll meet them on Day 76.

High dimensions also behave strangely. As $d$ grows, random points tend to be roughly the same
distance from each other, so "nearest" becomes less meaningful. This is called the curse of
dimensionality. Learned embeddings work because they put *meaningful* structure into the space,
not random noise.

> **In production.** "Find similar past incidents", "find duplicate flaky-test failures" and "find
> the documentation chunk most relevant to this question" are all the same operation: embed the
> thing as a vector, then run a nearest-neighbour search. Semantic code search and every
> RAG system you'll build in Month 4 rest on today's math.

## Build (55 min)

You'll build a similarity search over CI runs, find out why scaling matters by measuring it, and
compare cosine similarity with Euclidean distance.

**Reference solution:**
[`labs/week_02/day_006_vectors_and_similarity.py`](../../../labs/week_02/day_006_vectors_and_similarity.py),
with helpers in [`labs/week_02/similarity.py`](../../../labs/week_02/similarity.py) and tests in
[`labs/week_02/test_similarity.py`](../../../labs/week_02/test_similarity.py). Write your own
version in your `ml-lab` repository first (for example under `week_02/`), then compare. If your
`ml-lab` repo can't import `labs.common`, either copy the CSV from Day 4 or work in a clone of
this course repository, where `from labs.common.data import load_ci_runs` just works.

### Step 1 — Write the core functions (10 min)

Create `similarity.py` with these functions. Write them yourself from the formulas above before you
look at the reference:

```python
import numpy as np

def l1_norm(v): ...                 # sum of absolute values
def l2_norm(v): ...                 # sqrt of sum of squares
def dot(a, b): ...                  # sum of element-wise products
def euclidean_distance(a, b): ...   # l2_norm(a - b)
def cosine_similarity(a, b): ...    # dot / (norm * norm)

def fit_standardizer(X):            # returns (mean, std) per column; replace std 0 with 1
    ...
def standardize(X, mean, std):      # (X - mean) / std, broadcasting over rows
    ...
```

Two details: add a tiny `eps` (such as `1e-12`) to the cosine denominator so a zero vector doesn't
divide by zero, and replace a standard deviation of 0 with 1 so a constant column doesn't produce
`NaN`.

Check your functions against the hand calculations. The reference script's first cell prints:

```text
L1 norm of a: 7.0
L2 norm of a: 5.0
a . b      : 24.0
cos(a, b)  : 0.96
cos(a, c)  : 1.0 (same direction -> 1.0)
dist(a, b) : 1.4142
dist(a, c) : 5.0 (far apart, yet cosine says identical)
```

### Step 2 — Turn CI runs into vectors (5 min)

Load the dataset and build a matrix with one row per run and one column per numeric feature. Fill
the missing `cache_hit` values with the column mean for now. Week 3 treats imputation properly.

```python
from labs.common.data import load_ci_runs
from labs.common.make_ci_dataset import NUMERIC_FEATURES, TARGET

df = load_ci_runs()
frame = df[NUMERIC_FEATURES].astype(float)
frame["cache_hit"] = frame["cache_hit"].fillna(frame["cache_hit"].mean())
X_raw = frame.to_numpy()          # shape (20000, 11)
y = df[TARGET].to_numpy()
```

Print each column's standard deviation, sorted. Expected (approximately):

```text
author_tenure_days        503.07
lines_added               115.11
lines_deleted              90.58
hour_of_day                 6.90
files_changed               2.23
...
dependency_update           0.39
cache_hit                   0.39
```

The spreads differ by more than three orders of magnitude. Distance will notice.

### Step 3 — Measure who dominates the distance (10 min)

Pick 5,000 random pairs of runs. For each pair, compute the squared difference per feature, sum
over pairs, and divide by the grand total. That gives each feature's share of the squared distance.
Do it for raw and standardized data:

```python
rng = np.random.default_rng(0)
i, j = rng.integers(0, len(X_raw), size=(2, 5_000))

def distance_share(X):
    sq = (X[i] - X[j]) ** 2
    return sq.sum(axis=0) / sq.sum()

mean, std = fit_standardizer(X_raw)
X = standardize(X_raw, mean, std)
```

Expected (percent, approximately):

```text
                         raw  standardized
author_tenure_days      93.6           9.6
lines_added              4.6           9.0
lines_deleted            1.8           5.7
files_changed            0.0           9.4
tests_changed            0.0           9.3
...
cache_hit                0.0           9.5
```

**What just happened?** On raw data, three large-unit columns contribute essentially 100% of the
distance. Eight features, including `tests_changed` and `author_recent_failures`, which matter for
failure, are invisible. After standardization each feature gets a fair vote. `lines_deleted` gets
a bit less than its share because of its long tail: most pairs differ very little, and a few
differ enormously.

Also confirm the standardized matrix behaves: column means should be about $10^{-16}$ (zero up to
floating-point noise) and every standard deviation 1.0.

### Step 4 — Vectorized similarity and top-k search (10 min)

Comparing one query against 20,000 rows with a Python loop is slow. Do it with one matrix-vector
product instead. You'll study why `X @ q` computes all 20,000 dot products at once tomorrow.

```python
def cosine_similarities(query, X, eps=1e-12):
    return (X @ query) / (np.linalg.norm(X, axis=1) * np.linalg.norm(query) + eps)

def euclidean_distances(query, X):
    return np.linalg.norm(X - query, axis=1)     # broadcasting: (20000, 11) - (11,)

def top_k(query, X, k=5, metric="cosine", exclude=None):
    if metric == "cosine":
        scores = cosine_similarities(query, X)
        order = np.argsort(-scores, kind="stable")   # highest similarity first
    elif metric == "euclidean":
        scores = euclidean_distances(query, X)
        order = np.argsort(scores, kind="stable")    # smallest distance first
    else:
        raise ValueError(metric)
    if exclude is not None:
        order = order[order != exclude]              # don't return the query itself
    idx = order[:k]
    return idx, scores[idx]
```

Note the sign flip: higher cosine means *more* similar, but higher distance means *less* similar.
Mixing these up is a classic bug, so you'll write a test for it in Step 7.

### Step 5 — Search for runs like a risky one (10 min)

Choose a query: a large change (more than 400 lines added) that touched no tests and failed. The
reference picks the first such run, index 1737: 409 lines added, 14 deleted, 3 files, 0 tests, a
355-day author with 2 recent failures, at 09:00. Find its 5 nearest neighbours by each metric on
the **standardized** vectors:

```python
q = 1737
for metric in ("cosine", "euclidean"):
    idx, scores = top_k(X[q], X, k=5, metric=metric, exclude=q)
    print(df.loc[idx, show_columns].assign(score=scores.round(3)))
```

Expected, abbreviated:

```text
Top 5 by cosine:
       lines_added  lines_deleted  files_changed  tests_changed  author_tenure_days  ...  failed  cosine
6381           310             22              4              0                  12  ...       0   0.944
19723          437             10              5              0                  84  ...       1   0.933
10274          624             10              1              0                 236  ...       0   0.922
...
Top 5 by euclidean:
6381           310             22              4              0                  12  ...       0   1.323
19723          437             10              5              0                  84  ...       1   1.582
8320           372              8              5              1                 670  ...       0   1.702
...
overlap between the two top-5 lists: 4 of 5
```

**What just happened?** Both metrics found the same kind of run: a few hundred lines added, a
handful of files, no (or one) tests changed, recent failures by the author. They agree on 4 of 5
neighbours. On standardized data, where every vector is "distance from average", cosine and
Euclidean distance usually agree. They differ mainly for runs that are *extreme* in the same
direction: cosine treats "a bit above average on everything" and "far above average on
everything" as identical, while distance does not.

### Step 6 — Raw vs standardized: what does the search "see"? (5 min)

Run the same Euclidean search on `X_raw`. Expected:

```text
Top 5 by euclidean on RAW features:
       lines_added  lines_deleted  files_changed  tests_changed  author_tenure_days  author_recent_failures ...
19344          396             16              4              0                 342                       0
14295          430              1              4              0                 332                       0
1245           365              3              6              1                 368                       0
13704          390              6             11              3                 312                       0
1947           404              4             10              2                 306                       0
```

**What just happened?** The raw search matched `lines_added` (about 400) and `author_tenure_days`
(about 300–370) almost perfectly, the two big-unit features, and ignored everything else.
`author_recent_failures` is 0 for every neighbour although the query's is 2. One neighbour changed
11 files and 3 tests, which is nothing like the query. The search "worked", returned plausible
rows, and raised no error. It was just answering the wrong question.

### Step 7 — Is similarity predictive? A kNN preview (5 min)

For 1,000 random query runs, compute the failure rate among their 5 nearest neighbours, and compare
failed queries with passed ones:

```python
queries = rng.choice(len(X), size=1_000, replace=False)
neigh_rate = np.array([y[top_k(X[qi], X, k=5, metric="cosine", exclude=qi)[0]].mean()
                       for qi in queries])
print(neigh_rate[y[queries] == 1].mean(), neigh_rate[y[queries] == 0].mean())
```

Expected (approximately):

```text
base failure rate: 0.222
         metric  neighbour fail rate | query failed  neighbour fail rate | query passed
         cosine                               0.263                               0.204
      euclidean                               0.255                               0.199
euclidean (raw)                               0.246                               0.214
```

**What just happened?** Failed runs have slightly more failed neighbours (about 26%) than passed
runs do (about 20%), so similarity carries *some* signal. The gap is smaller on raw features, which
makes sense: the raw search mostly matches on tenure. The signal is weak because failure here is
noisy and depends on a few features plus interactions, while distance weights all 11 features
equally. Keep this number in mind. On Day 11 you'll compare real models against simple
baselines, and a nearest-neighbour vote is a legitimate one.

### Step 8 — Test it (5 min)

Create `test_similarity.py` and cover the hand-calculated values, the "cosine ignores length"
property, vectorized-vs-scalar agreement, standardization of a constant column, and the ordering
and `exclude` behaviour of `top_k`. Then run:

```bash
uv run pytest labs/week_02/test_similarity.py -q
```

Expected:

```text
......                                                                   [100%]
6 passed
```

Finally, the reference script's last cell times a Python loop against the vectorized version for
one query over 20,000 runs. Expect something like `loop: ~140 ms   vectorized: ~1 ms   same answer:
True`. Your numbers will differ, but expect a gap of about 100×. That's the Day 3 lesson again,
and it gets more dramatic tomorrow.

Run the full reference script any time with:

```bash
uv run python labs/week_02/day_006_vectors_and_similarity.py
```

It finishes in about 10 seconds; most of that is the 3,000 searches in Step 7.

## Reflect (15 min)

### Check your understanding

1. Compute by hand the L1 norm, L2 norm and the cosine similarity of $\mathbf{u} = (1, 2, 2)$ and
   $\mathbf{v} = (2, 0, 0)$.
2. Two vectors have a dot product of 0. What does that mean geometrically, and what is their cosine
   similarity?
3. Your colleague builds a "similar customers" feature using Euclidean distance over `age` (years)
   and `annual_spend` (dollars). Customers are matched almost entirely on spend. Why, and what's the
   fix?
4. You normalize all your embeddings to length 1. Will ranking by cosine similarity and ranking by
   Euclidean distance give different results? Why or why not?
5. Why must the mean and standard deviation for standardization be computed on training data only?
6. Name two places later in this course where a dot product is the core operation.

<details>
<summary>Answers</summary>

1. $\|\mathbf{u}\|_1 = 5$, $\|\mathbf{u}\|_2 = \sqrt{1+4+4} = 3$. $\mathbf{u} \cdot \mathbf{v} =
   2$, $\|\mathbf{v}\|_2 = 2$, so cosine $= 2 / (3 \times 2) \approx 0.333$.
2. They are orthogonal (at 90°). Their cosine similarity is 0: in that sense they share nothing.
3. Spend varies by thousands of dollars while age varies by tens of years, and distance sums
   squared differences, so spend dominates. Standardize both features (z-scores) first, and log-
   transform spend if it's skewed.
4. No. For unit vectors, $\|\mathbf{a}-\mathbf{b}\|^2 = 2 - 2\cos(\mathbf{a},\mathbf{b})$, so smaller
   distance always means larger cosine: same ranking.
5. They are learned from data. Using test data to compute them leaks information about the test
   set into the transformation, which makes offline results look better than production will be.
   In production you only have the statistics you computed at training time.
6. Any two of: a linear model's score $\mathbf{w}\cdot\mathbf{x}+b$ (Day 10); every neuron in a
   dense layer (Day 7, Day 21); matrix multiplication on GPUs (Day 28); attention scores between
   queries and keys in transformers (Day 63); embedding similarity search in RAG (Days 76–77).

</details>

### Journal prompt

Describe a system you've worked on (incidents, tickets, alerts, pull requests) where "find similar
past items" would have saved time. What would each item's vector contain, which features would
need scaling, and would you use cosine or distance? Why?

### Study with NotebookLM

Add these sources to your Week 2 notebook:

- this session file,
- 3Blue1Brown's [dot products chapter](https://www.3blue1brown.com/lessons/dot-products),
- *Mathematics for Machine Learning* chapter 3 (the [PDF](https://mml-book.github.io/book/mml-book.pdf)
  is large, so upload just the chapter if NotebookLM complains),
- your lab output and journal entry.

Prompts to run:

1. "Quiz me with five short questions mixing hand calculation and intuition about norms, dot
   products and cosine similarity. Wait for my answer before revealing each solution."
2. "Explain, using only my sources, why cosine similarity and Euclidean distance give the same
   ranking for normalized vectors. Then give me a case where they disagree for unnormalized vectors."
3. "Create an Audio Overview that connects today's vector similarity ideas to vector databases and
   retrieval-augmented generation."

## Stretch goals (optional)

1. **Fix the skew.** Apply `np.log1p` to `lines_added`, `lines_deleted` and `author_tenure_days`
   *before* standardizing. Rerun Step 3 and Step 7. Does the distance share even out further? Does
   the neighbour failure-rate gap grow?
2. **Add Manhattan distance.** Add `metric="manhattan"` (L1 distance) to `top_k`, with a test. How
   much do its top-5 lists overlap with Euclidean?
3. **Compare with scikit-learn.** Use `sklearn.neighbors.NearestNeighbors(n_neighbors=6,
   metric="cosine")` on the standardized matrix and check that it returns the same neighbours as
   your function. (It returns *distances* $1 - \cos$, so watch the sign.)

## Further reading

- 3Blue1Brown, [*Essence of linear algebra*](https://www.3blue1brown.com/topics/linear-algebra):
  chapters 1–3 and 9. The best visual introduction there is.
- Deisenroth, Faisal and Ong, [*Mathematics for Machine Learning*](https://mml-book.github.io/),
  chapter 3 (analytic geometry: norms, inner products, angles). Free PDF.
- [scikit-learn user guide: nearest neighbors](https://scikit-learn.org/stable/modules/neighbors.html),
  the production version of today's search, including tree-based indexes.
- [scikit-learn user guide: preprocessing and scaling](https://scikit-learn.org/stable/modules/preprocessing.html),
  covering `StandardScaler` and friends, which you'll use from Week 3.
- Mikolov et al., [*Efficient Estimation of Word Representations in Vector Space*](https://arxiv.org/abs/1301.3781)
  (word2vec, 2013). The paper that made "similar meaning = nearby vectors" famous. Skim the
  introduction now; it returns on Day 33.

## New terms

vector, scalar, feature vector, dimension, embedding, norm, L2 norm, L1 norm, unit vector,
Euclidean distance, dot product, orthogonal, cosine similarity, standardization, z-score,
k-nearest neighbours (kNN), approximate nearest neighbour (ANN)
