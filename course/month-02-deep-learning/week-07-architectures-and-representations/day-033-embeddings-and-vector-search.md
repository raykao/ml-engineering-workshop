# Day 33 — Embeddings and representation learning; vector similarity search

> **Month 2 · Week 7 · Session 33 of 120** · ~2 hours
> **Prerequisites:** Day 15 (one-hot encoding and feature engineering), Day 21 (linear layers), Day 24 (MLP vs XGBoost on CI runs), Day 31 (inductive bias)
> **You will leave with:** an understanding of an embedding as a learned lookup table (and proof that it equals a one-hot matrix multiply); entity embeddings for CI categoricals, honestly compared with one-hot; sentence embeddings with `all-MiniLM-L6-v2`; semantic search with faiss, measured against keyword search; and a feel for the exact-versus-approximate search trade-off

## Learning objectives

- **Define** an embedding and **show** that `nn.Embedding(i)` is the same as a one-hot vector times a weight matrix.
- **Train** entity embeddings for categorical features, handle unseen categories, and judge honestly whether they help.
- **Encode** text with a pretrained sentence-embedding model and **search** it with cosine similarity using faiss.
- **Evaluate** retrieval with precision@k against a defined notion of relevance, and compare it with a keyword baseline.
- **Choose** between exact and approximate nearest-neighbour search, and **state** what a vector index costs in recall, latency, build time and memory.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 32 |
| 0:10–0:45 | Learn | Embeddings, representation learning, similarity metrics, exact vs approximate search |
| 0:45–1:45 | Build | One-hot equivalence; entity embeddings on CI runs; commit-message search; flat vs HNSW |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Why does the gradient of a plain RNN with respect to an early input become tiny?
2. What does the forget gate of an LSTM do, and why does initializing its bias to 1 help?
3. What does a seq2seq decoder without attention know about its input?
4. In Day 32's reverse-the-digits table, which output positions were most accurate, and why?

<details>
<summary>Answers</summary>

1. It's a product of many Jacobians, each with a largest singular value below about 1 (and `tanh′ ≤ 1`), so it shrinks exponentially with the lag.
2. It scales the previous cell state by a value between 0 and 1. A bias of 1 starts the gate near 0.73 instead of 0.5, so memory is the default and gradients survive longer.
3. Only the encoder's final hidden state: one fixed-size vector.
4. The first outputs (the most recently read inputs), at 97% for position 1 at length 16, falling to about 30% for the digits read first.

</details>

## Learn (35 min)

### 1. An embedding is a learned lookup table

Models need numbers. Day 15 gave you one way to turn a categorical column (the repo name) into numbers: **one-hot encoding**, a vector with one 1 and the rest 0. It has two weaknesses: the vector is as long as the number of categories (a million users means a million columns), and all categories are *equally different* from one another (`svc-auth` is as far from `svc-billing` as from `svc-web`), so the model can't generalise between similar categories.

An **embedding** replaces the one-hot vector by a short, dense, *learned* vector: a table with one row per category, and a lookup to fetch the row. In PyTorch it's `nn.Embedding(num_categories, dim)`. The rows start random and are trained by backpropagation like any other weight, so similar categories end up with similar rows *if the task rewards it*.

There's no magic: an embedding lookup is exactly **one-hot times a weight matrix**. The row `W[i]` is what you'd get from `one_hot(i) @ W`. The lab proves it:

```text
max |Embedding(i) - one_hot(i) @ W| = 0.0e+00
```

So an embedding is a linear layer applied to a one-hot input, implemented without ever materialising the one-hot vector, which is what makes a million categories affordable. (Day 21's linear layer, again.)

> **Infra analogy.** An embedding table is a dimension table in a star schema, except the "attributes" are learned vectors rather than curated columns. Looking up a category is the join. Where the analogy breaks: the columns have no names. Dimension 3 does not mean "flakiness"; meaning is spread across dimensions, and you can only talk about distances and directions.

### 2. Representation learning

More generally, a neural network's hidden layers learn a **representation** of the input: a vector space in which the task becomes easy (for a linear model at the end). That's the idea of **representation learning**, and it is the reason that the activations of one model can be useful for *other* tasks (Day 34). Embeddings are the same idea made explicit: pick a layer, treat its output as a vector for the thing, use it elsewhere.

Where the embedding comes from decides what it means:

- **Trained on your task** (entity embeddings): captures whatever helps predict your target. Narrow, but exactly relevant.
- **Trained on a generic objective** (word2vec, sentence embeddings): captures general similarity. Broad, reusable, and not specific to your target.

### 3. Entity embeddings for tabular data

Guo and Berkhahn (2016) popularised **entity embeddings** for tabular data: give each categorical column its own embedding table, concatenate the vectors with the numeric features, and feed an MLP. A common rule of thumb for the dimension is `min(50, (cardinality + 1) // 2)`. This helps when cardinality is large (users, products, ZIP codes) or when categories are related. It helps little when a column has three values. Hold that thought: our CI data has 12 repos, 5 languages, 3 runner operating systems and 4 branch types, which are small numbers. We'll test it, and we should not expect a miracle.

Two engineering details matter more than the architecture:

- **Reserve an id for "unknown".** A repo created after training will show up at inference time. A lookup for an id the table doesn't have crashes; an id that exists but was *never updated* returns a random vector. The fix is to reserve index 0 for unseen categories and, during training, occasionally replace real categories by 0 ("category dropout") so that row 0 is trained to mean "I don't know this one".
- **Version the vocabulary with the model.** The mapping from string to id *is part of the model*. If it's rebuilt differently, every prediction is silently wrong. (Day 17's "the preprocessing travels with the model", again.)

### 4. Similarity search

If things are vectors, "find similar things" becomes "find nearby vectors". The usual measures:

| Measure | Formula | Notes |
| --- | --- | --- |
| **Cosine similarity** | `a·b / (‖a‖‖b‖)` | Ignores length, compares direction. The default for text |
| **Dot product** | `a·b` | Equal to cosine if the vectors are normalized to length 1 (we do this) |
| **Euclidean (L2) distance** | `‖a − b‖` | Equivalent ranking to cosine for unit vectors |

**Exact search** compares the query with every stored vector: cost proportional to `N × dim` per query. That is perfectly fine for thousands to a few million vectors, and is surprisingly competitive; Part C will measure it. **Approximate nearest neighbour (ANN)** indexes trade a little **recall** (the share of the true nearest neighbours that are found) for large speed-ups. The common families:

- **HNSW** (hierarchical navigable small world): a layered graph; a search walks from a coarse layer down to a fine one, always moving towards the query. Parameters: `M` (links per node), `efConstruction` (effort at build time) and `efSearch` (effort per query: the knob that trades recall for speed).
- **IVF** (inverted file): cluster the vectors, then search only the closest few clusters.
- **PQ** (product quantization): compress vectors into small codes to save memory, at some cost in accuracy.

A **vector database** is a service wrapping such an index together with storage, filtering by metadata, updates and replication. Examples are PostgreSQL with the `pgvector` extension, Azure AI Search, OpenSearch/Elasticsearch, Qdrant, Milvus and Pinecone. The core is still the same few index algorithms. **faiss** (Facebook AI Similarity Search) is the library for those algorithms, and it's the right tool to learn on because it exposes them directly.

> **In production.** Three things bite after the demo works. (1) **Embedding model version:** vectors from model A and model B are not comparable; changing the model means re-embedding the whole corpus, so store the model name and revision next to the vectors. (2) **Freshness and deletion:** some ANN indexes handle updates and deletes badly; check before you promise "delete my data" to a customer. (3) **Evaluation:** "the demo looked good" isn't a metric. You need labelled queries and a number such as precision@k, which is what we build today.

## Build (60 min)

Code: [`labs/week_07/embeddings.py`](../../../labs/week_07/embeddings.py) and [`day_033_embeddings.py`](../../../labs/week_07/day_033_embeddings.py). The first run downloads `sentence-transformers/all-MiniLM-L6-v2` (about 90 MB) from the Hugging Face Hub.

```bash
uv run python labs/week_07/day_033_embeddings.py
```

About 2 minutes in the reference run (2m15s) on a busy 16-core machine. The `faiss-cpu` and `sentence-transformers` packages are in the `month-02` dependency group (`uv sync --group month-02`).

### Step 1 — Entity embeddings vs one-hot (20 min)

The same CI-runs time split as Days 24 to 30. The comparison: the MLP from Day 24 on one-hot features, against an `EntityMLP` that uses the 19 numeric columns plus an embedding table per categorical column (dimensions 7, 3, 2 and 3 for repo, language, runner OS and branch type from the rule of thumb above, each table including a row for "unknown"). Early stopping on validation loss for both, three seeds each:

```text
cardinalities (incl. id 0 = unknown): {'repo': 13, 'language': 6, 'runner_os': 4, 'branch_type': 5}
seed 0: one-hot MLP AUC 0.7208   entity-embedding MLP AUC 0.7173
seed 1: one-hot MLP AUC 0.7199   entity-embedding MLP AUC 0.7157
seed 2: one-hot MLP AUC 0.7211   entity-embedding MLP AUC 0.7190
mean over 3 seeds:    one-hot 0.7206                    entity 0.7173
```

**What just happened?** The embeddings did **not** help; they were slightly worse on every seed (by 0.002 to 0.005 AUC). This is not a failure of the technique, and it's the right result to expect. Think about why:

- **The columns are tiny.** With 12 repos, 5 languages, 3 operating systems and 4 branch types, a one-hot encoding is already compact and loses nothing. An embedding is a *compression*, and there's nothing to compress.
- **The data is simple.** As Days 24 and 29 showed, this problem is close to additive in log-odds, and a logistic regression is nearly as good as any network. The categorical effects are already captured by one coefficient per category.
- **It is a different model with different optimization behaviour.** Differences of 0.003 are inside the ±0.01 seed noise we measured before, even though the sign is consistent across these three seeds. Don't over-read either direction.

When would embeddings win? With **high-cardinality** columns (hundreds of thousands of users or files), where one-hot is wasteful and rare categories need to borrow strength from similar ones. If you ever find yourself writing `pd.get_dummies` on a column with 50,000 values, that's the moment to reach for an embedding. A skill to practise today is recognising when a technique has nothing to offer.

Now look at what the repo embedding learned: nearest neighbours by cosine similarity, next to each repo's training failure rate.

```text
repo   -> nearest repos by cosine (train failure rate)
  svc-auth           0.249 -> svc-shipping (0.219), svc-search (0.187)
  svc-billing        0.233 -> svc-shipping (0.219), svc-inventory (0.196)
  svc-catalog        0.279 -> svc-notifications (0.221), svc-infra (0.258)
  svc-checkout       0.257 -> svc-inventory (0.196), svc-billing (0.233)
  ...
  svc-web            0.166 -> svc-search (0.187), svc-catalog (0.279)
```

(The lab prints all twelve.) **What just happened?** There is a faint tendency for neighbours to have similar failure rates (`svc-gateway` and `svc-search`, 0.193 and 0.187), but plenty of counter-examples (`svc-web` at 0.166 is next to `svc-catalog` at 0.279). We would be fooling ourselves if we named the "meaning" of these neighbourhoods. They come from 13,000 training rows and a signal that's small to begin with. **Embedding geometry is only as meaningful as the training signal behind it.** Inspect embeddings, but don't tell stories you haven't tested.

Finally, the unknown-category hazard. We train with and without 5% category dropout, then set *every* test row's repo to "unknown":

```text
unk_rate=0.00: normal test AUC 0.7173 | all repos unknown 0.7146
unk_rate=0.05: normal test AUC 0.7171 | all repos unknown 0.7147
```

**What just happened?** Almost nothing, for the same reason: the repo column carries little signal here (removing the repo identity entirely costs 0.003 AUC), so the untrained row 0 does no damage. The *mechanism* is still correct and matters on columns that carry signal; this is a case where the demo can't show the hazard, so we've learned the dataset rather than the failure. Verify it on a feature that matters before you drop the precaution.

### Step 2 — Semantic search over commit messages (25 min)

We need text with a known ground truth, so the lab generates 3,000 synthetic commit messages from eight categories (bugfix, feature, docs, dependency, performance, refactor, test, ci) and twelve topics ("login flow", "payment retries", ...). Templates are varied ("fix crash in ...", "resolve null pointer error in ...", "hotfix: ... returns wrong result"), 70% get a scope prefix and a PR number, and the **queries are written in different words**: "repair the broken behaviour of login flow", "stop payment retries from blowing up". A hit counts as relevant only if its category *and* topic both match the query's intent. That's a hard target: the same topic appears in all eight categories, so a search engine that only matches on the topic words scores poorly.

First, the keyword baseline: TF-IDF (term frequency–inverse document frequency) with cosine similarity. Then MiniLM sentence embeddings, normalized, searched with `faiss.IndexFlatIP` (exact inner product, equal to cosine on unit vectors):

```text
3000 messages, 96 queries. Example:
  doc  : [core] add unit tests for file uploads (#6734) [test / file uploads]
  query: repair the broken behaviour of login flow [bugfix / login flow]

keyword (TF-IDF) precision@10: 0.213
encoded 3000 messages -> (3000, 384) in 24.4s
semantic (MiniLM + faiss) precision@10: 0.646

category      TF-IDF  MiniLM
bugfix          0.05    0.36
ci              0.10    0.36
dependency      0.31    0.83
docs            0.28    0.88
feature         0.22    0.74
performance     0.53    0.93
refactor        0.16    0.56
test            0.05    0.51
```

**What just happened?** Semantic search found a relevant message for about 65% of its top-10 slots; keyword search for 21%. The keyword search succeeds only when a query happens to share words with the right category ("performance" and "dependency" queries overlap with the documents: *latency*, *versions*, *libraries*), and it fails when the intent is in different words ("stop ... from blowing up" shares nothing with "fix crash in ..."). The embeddings place paraphrases near each other.

Do not stop at the average, though. **Per-category precision** shows that semantic search is weak on `bugfix` and `ci` (0.36), where the vocabulary of the two categories overlaps in embedding space, and one query shows a concrete mistake:

```text
Query: 'stabilise unreliable checks for payment retries'
  0.670  correct off-by-one in payment retries
  0.669  speed up payment retries
  0.663  reduce latency of payment retries
  0.663  reduce latency of payment retries
  0.661  implement payment retries for users
```

The intent was the `test` category ("fix flaky test ..."), yet the engine returned bugfix, performance and feature messages that share the *topic*, and the similarity scores are all almost the same (0.661–0.670). **A flat similarity profile is a warning sign**: the model finds many things about equally close and can't discriminate. In a real product you'd log top-1 similarity and alert on low or flat scores, and consider a **reranker** or a hybrid of keyword and vector search (both are common in retrieval systems, and Month 4 returns to them).

Two cautions about this experiment: the corpus is synthetic and template-based (real commits are messier), and the relevance definition (category *and* topic) is ours. The *method* is what carries over: defined queries, defined relevance, a number, and a baseline.

### Step 3 — Exact vs approximate at 100,000 vectors (15 min)

Real MiniLM vectors for 100,000 documents would take minutes to encode, so the benchmark generates 100,000 random 384-dimensional unit vectors grouped into clusters (a crude stand-in for real embeddings), and measures a flat index and an HNSW index (`M=32`, `efConstruction=100`) at three `efSearch` settings. 500 queries, top 10, recall measured against the exact results. Two datasets: well separated clusters, and a "diffuse" one where neighbours are harder to tell apart.

```text
well-clustered (2000 clusters, noise 0.5)
index                                   build s  ms/query  recall@10
IndexFlatIP (exact)                         0.2     0.785      1.000
IndexHNSWFlat (M=32, efSearch=16)          27.6     0.043      0.992
IndexHNSWFlat (M=32, efSearch=64)          27.6     0.123      1.000
IndexHNSWFlat (M=32, efSearch=256)         27.6     0.552      1.000

diffuse (200 clusters, noise 0.7)
index                                   build s  ms/query  recall@10
IndexFlatIP (exact)                         0.3     0.743      1.000
IndexHNSWFlat (M=32, efSearch=16)          13.7     0.053      0.890
IndexHNSWFlat (M=32, efSearch=64)          13.7     0.086      0.997
IndexHNSWFlat (M=32, efSearch=256)         13.7     0.167      1.000
```

**What just happened?** Read it as an infra engineer:

- **The exact index is fast enough at this size**: under a millisecond per query (0.74 to 0.79 ms), with no build time. At 100,000 vectors, many applications should simply use a flat index. HNSW's advantage is **roughly 6 to 18 times lower latency** at 99%+ recall (0.043 vs 0.785 ms for `efSearch=16` on clustered data; 0.086 vs 0.743 ms for `efSearch=64` on diffuse data), and it will matter more at millions of vectors, where flat search grows linearly.
- **You pay at build time**: 14 to 28 seconds, against 0.2 for the flat index, and extra memory for the graph (roughly 2 × `M` × 4 bytes of links per vector at the base layer, about 25 MB here on top of 154 MB of raw float32 vectors: 100,000 × 384 × 4 bytes).
- **Recall depends on the data, and on `efSearch`**: with `efSearch=16` the diffuse set only reaches 0.890 recall, against 0.992 on clustered data. The setting that is "99% recall" on one dataset is "89%" on another, so tune `efSearch` on *your* vectors with *your* recall target, and don't copy a number from a blog post.
- **These timings are noisy.** The machine was shared with other jobs, and two runs gave HNSW build times of 31.7 s and 27.6 s for the same index. Compare the *ratios* and the recall; don't quote the absolute milliseconds.

The real answer to "should I use an ANN index?" is therefore a calculation: how many vectors, how many queries per second, what recall do you need, and what's the cost of building and memory?

### Experiments to try (optional)

1. In the entity-embedding experiment, change the embedding sizes (try 1 and 16 for every column) and see whether the gap to one-hot moves outside the seed noise.
2. Re-run Step 2 with `queries` written *with* the template vocabulary ("fix crash in login flow"). How much of the keyword baseline's gap closes?
3. Encode the corpus with a different model (for example `sentence-transformers/paraphrase-MiniLM-L3-v2`) and compare precision@10 and encoding time.

## Reflect (15 min)

### Check your understanding

1. Show that `nn.Embedding` is a one-hot matrix multiply. Why is the lookup form preferred?
2. Entity embeddings lost slightly to one-hot encoding on the CI data. Give two reasons, and say what kind of column they would help with.
3. Why reserve index 0 for "unknown", and what is category dropout for?
4. Why do we normalize embeddings to unit length before using inner-product search?
5. The semantic search had precision@10 of 0.65 overall but 0.36 on `bugfix` queries. What would you look at next?
6. Your team wants to put 2 million document vectors behind an ANN index. List the questions you'd ask before choosing parameters.

<details>
<summary>Answers</summary>

1. `W[i]` equals `one_hot(i) @ W`; the lab's difference is 0. The lookup avoids materialising a vector of length `num_categories` and doing a mostly-zero multiplication.
2. The columns have tiny cardinality, so one-hot is already compact and lossless; the problem is near-additive in log-odds, so there's little structure to learn; and the 0.003 difference is within noise. They help with high-cardinality columns, or where categories are related and rare ones need to borrow strength.
3. A category that's unseen at training time needs a defined representation. Category dropout (randomly replacing real values by 0 in training) trains row 0, so it holds a meaningful "unknown" vector rather than a random one.
4. For unit vectors, the inner product is the cosine similarity, which compares direction and ignores length, and the ranking is the same as for Euclidean distance. It lets us use the fast `IndexFlatIP`/HNSW inner-product indexes.
5. Look at the failures: which messages were returned for bugfix queries, whether the labels themselves are ambiguous (bugfix vs ci vs test), and whether a hybrid keyword + vector search or a reranker would help. Then check that the evaluation set is large enough (here, 12 queries per category) for the number to mean anything.
6. Recall target and how it's measured, query rate and latency budget, update and delete patterns, memory budget (vectors plus graph), build time and rebuild strategy, metadata filtering needs, which embedding model and how re-embedding will be handled on a model change, and whether a flat index would simply do.

</details>

### Journal prompt

In `ml-lab/journal/day-033.md`: *"Pick something in your world that you currently search by keywords (runbooks, incident reports, CI failure logs, Slack threads). What would 'relevant' mean for a query? Write five realistic queries and the documents you'd expect back: the beginning of an evaluation set. Then say what you would store next to each vector so that you can re-embed safely when the model changes."*

### Study with NotebookLM

Add to your Week 7 notebook: this session, the [Sentence Transformers documentation](https://sbert.net/) (quickstart and semantic search sections), the [faiss wiki](https://github.com/facebookresearch/faiss/wiki) (getting started and "Guidelines to choose an index") and Guo and Berkhahn's [Entity Embeddings of Categorical Variables](https://arxiv.org/abs/1604.06737).

Prompts to run:

1. "Explain HNSW search step by step as if I were a network engineer thinking about routing tables, then list its three parameters and the trade-off each controls."
2. "Make a decision table for choosing between flat, IVF, HNSW and PQ indexes by number of vectors, memory budget, update rate and recall requirement."
3. "Quiz me on embeddings: ten questions that mix the one-hot equivalence, unknown-category handling, and retrieval evaluation."

## Stretch goals (optional)

- Build a **hybrid** search: combine TF-IDF scores and embedding similarity with a weighted sum, and tune the weight on half of the queries, evaluating on the other half.
- Use `faiss.IndexIVFFlat` with `nlist=100` and `nprobe` in {1, 4, 16}. Plot recall against latency next to HNSW.
- Train a 2-D projection (PCA or UMAP) of the MiniLM vectors and colour it by category. Where do `bugfix`, `test` and `ci` overlap?
- Persist an index with `faiss.write_index` and store the model name and revision beside it. Write the loader so that it refuses a mismatch.

## Further reading

- Guo and Berkhahn, [Entity Embeddings of Categorical Variables](https://arxiv.org/abs/1604.06737).
- Reimers and Gurevych, [Sentence-BERT](https://arxiv.org/abs/1908.10084): where sentence embeddings come from (a model we meet properly in Month 4).
- Malkov and Yashunin, [Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs](https://arxiv.org/abs/1603.09320).
- [faiss documentation and wiki](https://github.com/facebookresearch/faiss/wiki), especially "Guidelines to choose an index".
- Hugging Face, [`sentence-transformers/all-MiniLM-L6-v2` model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
- Next: [Day 34](day-034-transfer-learning-hugging-face.md) fine-tunes a pretrained model.

## New terms

**embedding**, **entity embedding**, **representation learning**, **cosine similarity**, **dot product**, **exact search**, **approximate nearest neighbour (ANN)**, **recall@k**, **precision@k**, **HNSW (hierarchical navigable small world)**, **IVF (inverted file)**, **PQ (product quantization)**, **faiss**, **vector database**, **TF-IDF (term frequency–inverse document frequency)**, **category dropout**, **reranker**, **hybrid search**
