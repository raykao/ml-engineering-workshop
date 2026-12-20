# Day 76 — Embedding models and vector databases; semantic search

> **Month 4 · Week 16 · Session 76 of 120** · ~2 hours
> **Prerequisites:** Day 6 (vectors, dot product and cosine similarity), Day 33 (embeddings and vector similarity search), Day 61 (tokenizers), Day 64 (the transformer block), Day 71 (loading models from the Hub)
> **You will leave with:** a working semantic search over this course's own Month 1 notes; an understanding of how a sentence-embedding model turns text into one vector and what it can't see; measured recall, speed and memory for exact search and three approximate nearest-neighbour indexes in faiss; and a map of the vector-database landscape with the questions that matter when choosing one.

## Learning objectives

- **Explain** how a sentence-embedding model (a bi-encoder) is built and trained, and how it differs from a cross-encoder.
- **Embed** text with `all-MiniLM-L6-v2` and **interpret** cosine similarities, including the limits of the model's context window.
- **Build** a semantic search over Markdown files and **diagnose** a bad result.
- **Compare** exact (flat) search with IVF, HNSW and product-quantised indexes on recall@10, latency and bytes per vector, and **choose** parameters for a target recall.
- **Evaluate** vector-database options by what they add on top of an index library.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions on cosine similarity, embeddings and transformers |
| 0:10–0:45 | Learn | Sentence embeddings; bi-encoders vs cross-encoders; exact vs approximate search; IVF, HNSW, PQ; vector databases |
| 0:45–1:45 | Build | Embeddings and similarity; semantic search over Month 1; flat vs IVF vs HNSW vs IVF-PQ at 100,000 vectors |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Two vectors have a dot product of 6 and lengths 2 and 5. What is their cosine similarity?
2. If every vector in a collection is normalised to length 1, how do ranking by dot product and ranking by cosine similarity compare?
3. A decoder-only GPT produces one hidden vector per token. Name two ways you could turn those into one vector for a whole sentence.
4. On Day 33 you searched for nearest neighbours by computing similarity to every item. How does the cost of that grow with the number of items?

<details>
<summary>Answers</summary>

1. cos θ = 6 / (2 × 5) = 0.6.
2. They are identical. Cosine similarity is the dot product divided by both lengths; with unit vectors the denominator is 1. That's why vector indexes usually normalise once and then use the cheaper inner product.
3. Use the hidden state of one special token (the last token in a causal model, or a `[CLS]` token in an encoder), or average the token vectors (**mean pooling**). Sentence-embedding models are trained so that the chosen pooling gives a useful vector; a raw language model's pooled vectors are much weaker for similarity.
4. Linearly: one similarity per item per query, so O(N × d) work for N items of dimension d. Fine at thousands, expensive at hundreds of millions. That's today's second half.

</details>

## Learn (35 min)

### 1. From tokens to one vector

A **sentence-embedding model** maps a piece of text to a single fixed-length vector so that texts with similar meaning land close together. The model you'll use, `sentence-transformers/all-MiniLM-L6-v2`, is a good example of the standard recipe:

1. **An encoder transformer.** A 6-layer BERT-style encoder (Day 72's encoder-only family) with hidden size 384, about 22.7M parameters. It reads WordPiece tokens (Day 61), with bidirectional attention: every token sees every other token.
2. **Pooling.** Average the 384-dimensional output vectors of all tokens, ignoring padding (mean pooling).
3. **Normalisation.** Scale the result to length 1, so cosine similarity is a plain dot product.
4. **Contrastive training.** Starting from a pretrained MiniLM, the model was fine-tuned on about a billion sentence pairs (question and answer, title and body, paraphrases). For each pair in a batch, the model must pick the true partner out of every other sentence in the batch. These **in-batch negatives** come free: a batch of 1,024 pairs gives each example 1,023 wrong answers. The loss is cross-entropy over scaled cosine similarities, the same softmax-over-candidates idea as next-token prediction (Day 62).

The model card states that input longer than 256 word pieces is truncated, and that training used sequences of at most 128 tokens. Both limits matter for retrieval: a chunk longer than 256 tokens is embedded from its first 256 tokens only, and quality may already decline past 128. You'll measure how many of your chunks exceed the limit on Day 77.

### 2. Bi-encoders and cross-encoders

An embedding model is a **bi-encoder**: the query and each document are encoded *separately*, and only their vectors meet, in a dot product. That's what makes search scale: embed a million documents once, offline, and each query costs one forward pass plus a vector search.

A **cross-encoder** reads the query and a document *together* as one input (`[CLS] query [SEP] document [SEP]`), so attention can compare every query token with every document token, and outputs one relevance score. It is usually more accurate, but it can't precompute anything: scoring a million documents means a million forward passes per query. So the standard pattern is a **two-stage retriever**: a bi-encoder (or BM25) retrieves the top 20–100 candidates cheaply, and a cross-encoder **reranks** them. Day 77 builds that, with `cross-encoder/ms-marco-MiniLM-L6-v2`, a reranker of the same size trained on Bing search queries (the MS MARCO dataset).

The idea comes from Sentence-BERT (Reimers and Gurevych, 2019), which also created the `sentence-transformers` library you'll use.

### 3. What "similar" means, and what it doesn't

An embedding model encodes whatever its training pairs taught it to treat as "related". That's mostly topic and paraphrase. It is *not* reliable for:

- **Negation and small factual differences.** "The test passed" and "the test did not pass" share almost all their content, so their vectors are close.
- **Exact identifiers.** Error codes, version numbers, function names and command flags are split into word pieces that carry little meaning. A keyword search often does better; Day 77 measures this.
- **Word senses.** "Model" in "deploy the model" and "fashion model" share a token. Step 1 shows how much that matters.
- **Your domain's jargon**, if it wasn't in the training data.

Similarity scores are also only comparable *within* one model, and the scale differs between models: 0.5 might be a strong match for one model and weak for another. Don't hard-code thresholds without measuring them on your data.

### 4. The landscape of embedding models (December 2026)

`all-MiniLM-L6-v2` dates from 2021. It's small, fast on CPU, Apache-2.0 licensed and still one of the most downloaded models on the Hub, which makes it ideal for learning. Newer models are better at retrieval, particularly multilingual and long-document retrieval, at the cost of size. Some open-weight families you'll meet, with their Hub licences:

| Family (example checkpoint) | Released | Licence | Notes |
| --- | --- | --- | --- |
| E5 (`intfloat/multilingual-e5-large`) | 2023 | MIT | Expects `query:` / `passage:` prefixes |
| BGE-M3 (`BAAI/bge-m3`) | Jan 2024 | MIT | Multilingual; dense, sparse and multi-vector outputs; 8,192-token inputs |
| Nomic Embed (`nomic-ai/nomic-embed-text-v1.5`) | Feb 2024 | Apache-2.0 | Matryoshka: truncate the vector to fewer dimensions |
| GTE-ModernBERT (`Alibaba-NLP/gte-modernbert-base`) | Jan 2025 | Apache-2.0 | ModernBERT encoder, long inputs |
| Qwen3-Embedding (`Qwen/Qwen3-Embedding-0.6B`) | Jun 2025 | Apache-2.0 | Built from a decoder LLM; 0.6B to 8B sizes; matching Qwen3-Reranker models |
| EmbeddingGemma (`google/embeddinggemma-300m`) | 2025 | Gemma terms | 300M parameters, aimed at on-device use |

Hosted APIs (OpenAI, Cohere, Google, Voyage and others) offer embedding models too. To compare models, start with the **MTEB** (Massive Text Embedding Benchmark) leaderboard, then evaluate the top few on *your* queries and documents: leaderboard rank and your-data rank often differ. Day 79 shows how.

Two properties to check before you choose:

- **Dimension.** Memory and search cost scale with it: 384 floats is 1.5 KiB a vector; 1,024 is 4 KiB. **Matryoshka** models are trained so that the first 256 (or 128, or 64) dimensions are a usable embedding on their own, letting you trade quality for memory.
- **Re-embedding cost.** Vectors from different models (or versions) are not comparable. Switching models means re-embedding the whole corpus, so record the model name and version next to every index.

### 5. Exact vs approximate nearest-neighbour search

**Exact search** (a **flat index**) compares the query with every vector. For N = 100,000 vectors of 384 dimensions, that's 38 million multiply-adds per query: about half a millisecond on a CPU, as you'll measure. At a billion vectors it's 10,000 times more. **Approximate nearest-neighbour (ANN)** indexes trade a little recall for a lot of speed by not looking at most vectors. The quality metric is **recall@k against exact search**: of the true 10 nearest neighbours, how many did the index return?

Three families cover most production systems:

- **IVF (inverted file index).** Cluster the vectors with k-means into `nlist` lists, each with a centroid. At query time, find the `nprobe` nearest centroids and search only those lists. Recall rises with `nprobe`; so does cost. Quick to build, and memory is the vectors plus a list id.
- **HNSW (hierarchical navigable small world) graph.** Each vector is a node linked to about `M` near neighbours, in several layers from sparse (long jumps) to dense. A query greedily walks the graph towards the target, keeping a candidate list of size `efSearch`. Excellent recall–latency trade-off and the default in many vector databases, but slower to build, more memory (the links), and deletes are awkward.
- **PQ (product quantisation).** Compress each vector: split its 384 dimensions into `m` sub-vectors, and replace each sub-vector with the id of its nearest of 256 learned centroids (1 byte). With m = 48, a 1,536-byte vector becomes 48 bytes. Distances are computed approximately from lookup tables. Usually combined with IVF (**IVF-PQ**), and often followed by **re-ranking with exact distances** on the top candidates, if the full vectors are kept somewhere.

| Index | Memory per vector | Build | Main knob |
| --- | --- | --- | --- |
| Flat | 4 × d bytes | none | — (exact) |
| IVF-Flat | 4 × d + id | k-means (fast) | `nprobe` |
| HNSW | 4 × d + links (~8 × M bytes) | graph construction (slow) | `efSearch` (and `M`) |
| IVF-PQ | m bytes + id | k-means + codebooks | `nprobe`, `m` |

All of them return *candidates*. The application still decides how many to fetch, whether to rerank, and what to do when the best score is low.

### 6. Vector databases

**faiss** (Facebook AI Similarity Search, from Meta) is a *library*: it builds and searches indexes in memory. A **vector database** wraps an index with the things you'd expect from any database:

- inserts, updates and deletes while serving queries;
- **metadata filtering** ("only chunks from Month 1, written after March"), ideally inside the index search rather than after it, so a strict filter doesn't leave you with zero results;
- persistence, replication, backups, sharding and multi-tenancy;
- **hybrid search**: keyword (BM25) and vector scores combined in one query (Day 77);
- access control and observability.

As of December 2026 the options fall into three groups:

| Group | Examples | When it fits |
| --- | --- | --- |
| Libraries | faiss, hnswlib, ScaNN, USearch | Batch jobs, embedded use, or building your own service |
| Vector search in a database you already run | PostgreSQL + **pgvector** (HNSW and IVFFlat indexes), Elasticsearch / OpenSearch k-NN, Redis, Azure AI Search | You want one system, transactions and joins with your other data, and familiar operations |
| Purpose-built vector databases | Qdrant, Weaviate, Milvus, Chroma, LanceDB, Vespa; managed services such as Pinecone | Very large collections, heavy filtering and hybrid features, or a team that wants a dedicated service |

For an infrastructure engineer, the decision is mostly operational. If you already run PostgreSQL well and have fewer than tens of millions of vectors, pgvector is a sensible default. Ask any candidate how it handles filtering during ANN search, how recall is affected by updates, how index builds affect serving, and how you back it up. Benchmarks published by vendors rarely match your data and filters; measure recall and p99 latency yourself, as you will now.

## Build (60 min)

The library code is in [`labs/week_16/retrieval.py`](../../../labs/week_16/retrieval.py) (chunking, embeddings, retrievers) and [`labs/week_16/vector_index.py`](../../../labs/week_16/vector_index.py) (faiss indexes and recall measurement). The script is [`labs/week_16/day_076_embeddings.py`](../../../labs/week_16/day_076_embeddings.py):

```bash
uv run python labs/week_16/day_076_embeddings.py
```

It took about a minute in the reference run, on a shared CPU limited to 4 threads. The first run downloads `all-MiniLM-L6-v2` (about 90 MB) and caches the Month 1 embeddings under `labs/week_16/output/cache/`. Timings vary with load: compare ratios, not absolute numbers.

### Step 1 — What an embedding model gives you (15 min)

The `embed` helper wraps `SentenceTransformer.encode` with normalisation and an on-disk cache keyed by a hash of the model name and texts:

```python
vecs = embedder(name).encode(texts, batch_size=64, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False)
```

The script embeds six sentences and prints the cosine similarity matrix:

```text
model: all-MiniLM-L6-v2, dimension 384, max 256 word-piece tokens, similarity: cosine
vector norms: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

cosine similarity (rows and columns in sentence order)
  s0:  1.00  0.50  0.13  0.07  0.12  0.00   The build failed because a unit test timed o
  s1:  0.50  1.00  0.21  0.02  0.02 -0.02   CI broke: one of the tests exceeded its time
  s2:  0.13  0.21  1.00  0.14  0.17 -0.01   Our pipeline passed every check this morning
  s3:  0.07  0.02  0.14  1.00  0.32  0.22   The model is deployed behind a load balancer
  s4:  0.12  0.02  0.17  0.32  1.00  0.04   We serve the classifier from three replicas.
  s5:  0.00 -0.02 -0.01  0.22  0.04  1.00   A fashion model walked down the runway.

560-token text vs its first 200 tokens + unrelated text: cosine 0.947  (the model sees at most 256 tokens)
```

**What just happened?**

- **Paraphrases score highest.** s0 and s1 describe the same event with almost no shared words ("build failed … test timed out" vs "CI broke … exceeded its time limit") and score 0.50, the highest off-diagonal value. A keyword search would struggle to connect them.
- **Topic, not truth.** s2 ("pipeline passed every check") is the *opposite* of s0 and s1, yet scores 0.13–0.21 with them: same topic, CI. Embeddings don't encode whether something passed or failed with any reliability.
- **Shared words still leak in.** "The model is deployed" (s3) scores 0.22 with "a fashion model walked" (s5), but only 0.04 between s4 (serving a classifier) and s5. The word "model" alone carries s3 towards s5. The serving pair s3–s4, with no shared content words, scores 0.32.
- **Absolute values are small.** Unrelated sentences sit near 0, related ones around 0.3–0.5 for this model. Other models use different ranges, which is why thresholds must be measured per model.
- **The model can't see past 256 tokens.** The long text is 560 tokens; everything after token 256 was silently dropped (transformers prints a warning about the length, which here is expected). The second text, its first 200 tokens plus a sentence about pasta, still scores 0.947: mean pooling over 200 tokens dilutes one off-topic sentence. Both effects argue for chunks well under 256 tokens, each about one thing.

### Step 2 — Semantic search over the course notes (15 min)

`load_chunks("markdown")` splits the 21 Month 1 files into 892 heading-aware chunks (Day 77 explains the chunker). `DenseRetriever` embeds them and stores the vectors in a `faiss.IndexFlatIP`, an exact inner-product index:

```python
self.vectors = embed([c.text for c in chunks], name)
self.index = faiss.IndexFlatIP(self.vectors.shape[1])
self.index.add(self.vectors)
...
q = embed([query], self.name, cache=False)
scores, ids = self.index.search(q, k)
```

```text
uncached embedding speed: 20 chunks/s on 4 CPU threads (~44 s for all 892; later runs read the cache)

892 chunks from Month 1 indexed in 0.0 s (vectors from the cache); index holds 892 x 384 float32 = 1.31 MiB

Q: how do I stop my model from memorising the training data?   (10 ms)
  0.446  Day 5 — Your learning system + Week 1 review > Learn (30 min) > The learning journal habit
  0.434  Day 11 — The supervised learning workflow > Session plan
  0.424  Day 1 — The ML landscape for an infrastructure engineer > Learn (40 min) > The four ways a mode

Q: my CI job should fail if the new model is worse   (9 ms)
  0.580  Day 10 — Putting it together: regression from scratch > Build (70 min) — Week project: regressi
  0.522  Day 13 — Generalization and overfitting > Learn (40 min) > 3. Diagnosing underfitting vs overfi
  0.506  Day 19 — GitHub Actions for ML > Learn (40 min) > Eval gates: model quality as a CI check

Q: keep large datasets out of git   (10 ms)
  0.680  Day 18 — Data and artifact versioning with DVC > Learn (40 min) > Why Git isn't enough for data
  0.596  Day 18 — Data and artifact versioning with DVC > Learning objectives
  0.582  Day 18 — Data and artifact versioning with DVC > Learn (40 min) > Why Git isn't enough for data
```

**What just happened?**

- **Embedding is the slow part.** 20 chunks a second on 4 busy CPU threads; about 44 s for Month 1. That's an offline cost, paid again whenever the corpus or the model changes. A query is one short text: about 10 ms including the search.
- **The index is tiny.** 892 × 384 × 4 bytes is 1.31 MiB. At this size, exact search is the right choice; there's nothing to approximate.
- **One good result.** "Keep large datasets out of git" found Day 18's "Why Git isn't enough for data" with no shared words beyond "git" and "data". That's semantic search working.
- **One acceptable result.** The CI query put the right section, Day 19's "Eval gates", third, behind two sections that talk about models getting worse in other senses.
- **One failure.** "Memorising the training data" means overfitting, which Day 13 covers in depth. The model matched "memorising" with the learning-journal habit (memorising as a *study* activity) and returned nothing about overfitting. The scores, 0.42–0.45, are lower than in the good queries, a hint you'll use on Day 77 to decide when not to answer.
- **What to do about it.** Better chunking, a hybrid with keyword search, reranking, query rewriting, or a stronger embedding model. You'll measure each option instead of guessing: Days 77 and 79.

### Step 3 — Exact vs approximate search at 100,000 vectors (25 min)

The Month 1 index is too small to need ANN, so Step 3 uses 101,000 synthetic unit vectors of dimension 384: 100,000 to index and 1,000 queries. They're drawn around 10,000 random cluster centres, because real embeddings cluster by topic. The script first checks that the synthetic data is about as "clustered" as the real course embeddings:

```text
mean cosine to 1st / 10th nearest neighbour: real Month 1 chunks 0.715 / 0.589; synthetic 0.645 / 0.423
```

The synthetic neighbours are a little less similar than real ones, especially by the 10th neighbour, which makes this a somewhat *harder* test than real data. Then it builds each index and compares it with exact search:

```python
index = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist, faiss.METRIC_INNER_PRODUCT)
index.train(xb)          # k-means on the vectors to find nlist centroids
index.add(xb)
index.nprobe = 8         # lists to search per query
_, ids = index.search(xq, 10)
recall = mean(len(set(found) & set(true)) / 10 for found, true in zip(ids, exact))
```

```text
index                                   build s  ms/query  recall@10  bytes/vector
Flat (exact)                                0.0     0.478      1.000          1536
IVF nlist=256 nprobe=1                      1.1     0.018      0.507          1548
IVF nlist=256 nprobe=8                      1.1     0.129      0.725          1548
IVF nlist=256 nprobe=32                     1.1     0.494      0.865          1548
HNSW M=32 efSearch=16                      19.5     0.057      0.852          1808
HNSW M=32 efSearch=64                      19.5     0.186      0.944          1808
HNSW M=32 efSearch=256                     19.5     0.638      0.973          1808
IVFPQ nlist=256,m=48 nprobe=8               5.0     0.033      0.665            64
IVFPQ nlist=256,m=48 nprobe=32              5.0     0.118      0.772            64
IVFPQ+refine nlist=256,m=48 nprobe=8        5.1     0.029      0.719          1600
IVFPQ+refine nlist=256,m=48 nprobe=32       5.1     0.106      0.844          1600

flat index written: 146.5 MiB on disk
```

`ms/query` is the median over three runs of searching all 1,000 queries in one batch, divided by 1,000.

**What just happened?**

- **Exact search is fast at this size.** Half a millisecond per query for 100,000 vectors. Below about a million vectors, a flat index (or pgvector without an index) is often good enough and gives perfect recall. Don't add ANN complexity until you've measured that you need it.
- **IVF: recall is bought with probes.** Searching 1 of 256 lists is 26 times faster than flat but finds only half the true neighbours. At 32 lists (12.5% of the data) recall is 0.865 and the speed advantage is gone. Data with many small clusters, like this, spreads each query's neighbours over several lists. IVF shines on much larger collections, where `nlist` is in the thousands and each probe is a small fraction of the data.
- **HNSW gives the best trade-off here.** 0.944 recall at 2.6 times the speed of flat (efSearch 64), and 0.973 at efSearch 256. The price is build time, 19.5 s against 1.1 s for IVF, and 18% more memory for the graph links (1,808 vs 1,536 bytes). In a database that rebuilds or merges indexes while serving, build cost matters.
- **PQ trades recall for memory.** IVF-PQ stores 64 bytes per vector (48 code bytes, an 8-byte id and a little shared overhead), 24 times less than flat, with recall 0.77 at nprobe 32. At a billion vectors that's 64 GB instead of 1.5 TB.
- **Re-ranking with exact vectors recovers recall.** `IndexRefineFlat` fetches 4 × k candidates with PQ and re-scores them exactly: recall rises from 0.772 to 0.844. It only works if the full vectors are stored (hence 1,600 bytes here); in practice they often sit on disk or in a separate store, while the compressed codes stay in memory.
- **Every knob is a recall–latency dial.** For a real system, fix a recall target (say 0.95 against exact), then pick the cheapest index and setting that meets it, measured on a sample of *your* queries. Re-check after the data grows.
- **Persistence.** `faiss.write_index` saved the flat index: 146.5 MiB, exactly 100,000 × 1,536 bytes plus a small header. faiss doesn't manage files, updates or concurrency for you; a vector database does.

## Reflect (15 min)

### Check your understanding

1. Why can a bi-encoder search a million documents in milliseconds while a cross-encoder can't? What does the cross-encoder gain in return?
2. `all-MiniLM-L6-v2` truncates at 256 word pieces. What happens to the second half of a 500-token chunk, and how would you notice in search results?
3. In Step 1, why did "The model is deployed behind a load balancer" score higher with a sentence about a fashion model than "We serve the classifier from three replicas" did?
4. You switch to a newer embedding model with 1,024 dimensions. Name two things you must change or redo besides the model name.
5. An IVF index with nlist = 1,024 gives recall@10 of 0.70 at nprobe = 4. List two ways to raise recall and what each costs.
6. Compute the memory for 50 million 768-dimensional float32 vectors in a flat index, and in IVF-PQ with m = 96.
7. A product team asks for "only results from documents the user can access" in a 10-million-chunk index where each user can see 0.1% of the chunks. Why might "search top 10, then filter" return nothing, and what should you look for in a vector database?
8. When is a flat index the right production choice?

<details>
<summary>Answers</summary>

1. A bi-encoder embeds every document once, offline; a query is one forward pass plus a vector search, which ANN indexes make sublinear. A cross-encoder scores (query, document) pairs jointly, so each query needs one forward pass per document. In return, its attention compares query and document tokens directly, which gives more accurate relevance. Hence: bi-encoder for recall, cross-encoder to rerank the top candidates.
2. It's ignored: the vector represents only the first 256 tokens. A query about something in the second half won't match that chunk, even though the text is there. You'd notice when known answers are never retrieved; checking chunk lengths in tokens (Day 77) finds it before users do.
3. Because they share the word "model". Embeddings are built from token representations, and a shared, ambiguous token pulls vectors together even across senses. s4 has no word in common with s5.
4. Re-embed the entire corpus with the new model (vectors from different models are not comparable), and rebuild the index with the new dimension; memory roughly 2.7 times higher. Also re-measure any similarity thresholds, re-run your retrieval evals, and record the model version with the index.
5. Increase nprobe (more lists searched, so higher latency, roughly linear). Or re-train with different nlist, or switch to HNSW (higher build time and memory). Re-ranking a larger candidate set exactly also helps if full vectors are available.
6. Flat: 50M × 768 × 4 = 153.6 GB (143 GiB). IVF-PQ with m = 96: 96 code bytes + 8 id bytes = 104 bytes × 50M ≈ 5.2 GB, plus centroids and codebooks (a few MB).
7. The ANN search returns the 10 (or 100) nearest chunks overall; on average only 0.1% of them belong to the user, so after filtering there's usually nothing left. Look for **filtered search inside the index** (filters applied during the graph or list traversal), per-tenant indexes or partitions, and documentation of how recall behaves with selective filters.
8. When the collection is small enough that exact search meets the latency target (often up to around a million vectors on a CPU), when perfect recall matters, or as the ground truth for measuring an ANN index. It also needs no training and handles updates trivially.

</details>

### Journal prompt

Think of a search system you've operated or used at work: log search, a wiki, a ticket system, code search. Write half a page: which of its queries would semantic search improve, which would it make worse (identifiers, exact error strings, negation), and what would you need to measure before switching?

### Study with NotebookLM

Create a **Week 16** notebook in NotebookLM (or Gemini Notebook, notebook.google.com). Add this session file, [`labs/week_16/retrieval.py`](../../../labs/week_16/retrieval.py), [`labs/week_16/vector_index.py`](../../../labs/week_16/vector_index.py), and the Sentence-BERT and HNSW papers from Further reading.

Prompts:

- "Using my notes, explain the difference between a bi-encoder and a cross-encoder to an infrastructure engineer, with an analogy from caching. Then quiz me with three questions."
- "Walk me through an HNSW search step by step on a tiny example, and explain what M and efSearch change."
- "Give me three capacity-planning problems for vector indexes (number of vectors, dimension, index type) and check my memory estimates."

## Stretch goals (optional)

1. **Index the real embeddings.** Embed all Month 1, 2 and 3 notes (or any large Markdown collection you have), build flat and HNSW indexes, and measure recall@10 and latency on 200 held-out chunks used as queries. Compare with the synthetic results.
2. **A second model.** Repeat Step 2 with a newer embedding model from the table (check its licence and whether it needs query/passage prefixes). Do the three queries improve? How much slower is embedding?
3. **pgvector.** Run PostgreSQL with pgvector in a container (name it `mlw-m04-pgvector`, port 18432), load the Month 1 chunks and vectors, and run the same queries with an HNSW index. Add a metadata filter on the source file.
4. **Matryoshka or int8.** Truncate a Matryoshka model's vectors to 128 dimensions, or quantise MiniLM vectors to int8 with faiss's scalar quantiser (`IndexScalarQuantizer`), and measure recall against full precision.

## Further reading

- Reimers and Gurevych, [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/abs/1908.10084) (2019).
- Model card for [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): training data, objective and limits.
- Malkov and Yashunin, [Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs](https://arxiv.org/abs/1603.09320) (2016).
- Jégou, Douze and Schmid, [Product Quantization for Nearest Neighbor Search](https://doi.org/10.1109/TPAMI.2010.57) (2011).
- Douze et al., [The Faiss library](https://arxiv.org/abs/2401.08281) (2024), and the [faiss wiki](https://github.com/facebookresearch/faiss/wiki) on choosing an index.
- Muennighoff et al., [MTEB: Massive Text Embedding Benchmark](https://arxiv.org/abs/2210.07316) (2022), and the [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard).
- Kusupati et al., [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) (2022).
- [pgvector](https://github.com/pgvector/pgvector) README: index types, filtering and tuning.

## New terms

sentence embedding, mean pooling, contrastive learning, in-batch negatives, bi-encoder, cross-encoder, reranking, two-stage retrieval, semantic search, MTEB (Massive Text Embedding Benchmark), Matryoshka embeddings, flat index, approximate nearest neighbour (ANN), recall@k (against exact search), IVF (inverted file index), nlist, nprobe, HNSW (hierarchical navigable small world), efSearch, product quantisation (PQ), IVF-PQ, exact re-ranking (refinement), vector database, metadata filtering, filtered search, pgvector
