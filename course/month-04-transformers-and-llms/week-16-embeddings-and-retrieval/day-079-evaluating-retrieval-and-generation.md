# Day 79 — Evaluating retrieval and generation: recall@k, MRR (mean reciprocal rank), faithfulness

> **Month 4 · Week 16 · Session 79 of 120** · ~2 hours
> **Prerequisites:** Day 9 (bootstrap confidence intervals), Day 12 (metrics and your first evals), Day 51 (evaluation strategy and golden sets), Day 77 (the RAG pipeline and its retrievers)
> **You will leave with:** a golden set for the course's RAG system; hand-checked implementations of hit rate@k, recall@k, MRR and nDCG (normalised discounted cumulative gain); a measured comparison of two chunking strategies and four retrievers, with bootstrap intervals; two CPU-only faithfulness checks (lexical overlap and an NLI, natural language inference, model) whose failure modes you've seen; and a clear picture of what an LLM judge would add and what it would cost.

## Learning objectives

- **Design** a small golden set for retrieval and RAG, including unanswerable questions, and **explain** how its labels can be wrong.
- **Compute** hit rate@k, recall@k, reciprocal rank and nDCG@k by hand, and **choose** the right one for a given use.
- **Compare** retrievers and chunking strategies with bootstrap confidence intervals, and **judge** whether a difference is real.
- **Distinguish** faithfulness, correctness and refusal, and **implement** two automatic faithfulness checks.
- **Explain** what an LLM-as-a-judge evaluation adds over these checks, and what it costs.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions on metrics, bootstrap and RAG failures |
| 0:10–0:45 | Learn | Golden sets; retrieval metrics; what to evaluate in generation; automatic checks; LLM judges |
| 0:45–1:45 | Build | Metrics by hand; 7 retrieval configurations; per-question misses; generation evals; when the checks disagree |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. From Day 12: precision is "of what I flagged, how much was right?" What's recall?
2. From Day 9: you have one score per test question for 24 questions. How does the bootstrap give you a confidence interval for the mean?
3. From Day 77: list the three stages where a RAG system can fail, from retrieval to answer.
4. From Day 77: the reranker put a "Stretch goals" chunk above the section that defines `uv lock --check`. Was that wrong?

<details>
<summary>Answers</summary>

1. Of everything that should have been found, how much was found. Retrieval uses both, at a cut-off k: precision@k and recall@k.
2. Resample the 24 scores with replacement many times (here 2,000), compute the mean of each resample, and take the 2.5th and 97.5th percentiles of those means.
3. Chunking and retrieval (the right passage isn't retrieved), ranking (it's retrieved but too low to be used), and generation (the model ignores, misreads or goes beyond the passages, or doesn't refuse).
4. It depends on what you count as relevant, which is exactly what a golden set must define. The Stretch goals chunk mentions the command but doesn't explain it. Today's labels distinguish "highly relevant" from "partially relevant" for that reason.

</details>

## Learn (35 min)

### 1. A golden set for RAG

A **golden set** (Day 51) is a fixed set of inputs with known-good answers, used to compare system versions. For RAG it needs three things per question: the question, **relevance labels** (which chunks answer it), and something to check the answer against.

This course's golden set, in [`labs/week_16/golden_set.py`](../../../labs/week_16/golden_set.py), has 26 questions about Month 1:

- **24 answerable questions**, each naming the file that answers it and one or more key phrases. They're **paraphrased**: "Should I log parameters and metrics by hand or let the library capture them automatically?" rather than "What is autologging?". Real users don't know your headings.
- **2 unanswerable questions** (speculative decoding; GPUs for a 70B model), which a good system should refuse.
- **Answer keywords**: any one of them should appear in a correct answer (for example "alias" for the champion question).

Relevance is graded by a rule, so labels don't depend on how the corpus is chunked:

| Grade | Rule |
| --- | --- |
| 2 (relevant) | The chunk comes from the gold file *and* contains a key phrase |
| 1 (partially relevant) | From the gold file, without a key phrase |
| 0 (irrelevant) | From any other file |

That makes it cheap and lets you compare chunkers, but it's a **silver** standard, not gold: a chunk in another file that answers the question perfectly still gets grade 0. In information retrieval this is the problem of **unjudged documents**: an unlabelled result isn't necessarily irrelevant. Step 3 finds real cases. Large benchmarks (TREC, MS MARCO, BEIR) live with the same problem; their fix is pooling the top results of many systems and having humans judge them.

How big should a golden set be? Big enough that the confidence intervals answer your question. 24 questions will show a large difference between retrievers, not a small one. Start with 30–50 questions drawn from real user queries if you have logs, covering your main topics and the query types from Day 77 (paraphrase, exact term, vague), and grow it every time a user reports a bad answer.

### 2. Retrieval metrics

For one question, a retriever returns a ranked list. With a set of relevant chunks R (here, grade 2):

| Metric | Definition | Answers the question |
| --- | --- | --- |
| **Hit rate@k** (success@k) | 1 if any relevant chunk is in the top k, else 0 | "Did the generator see *anything* useful?" |
| **Recall@k** | \|top k ∩ R\| / \|R\| | "What fraction of the relevant material was found?" |
| **Precision@k** | \|top k ∩ R\| / k | "How much of the context is useful?" |
| **Reciprocal rank (RR)** | 1 / rank of the first relevant chunk (0 if none) | "How high is the first useful chunk?" |
| **nDCG@k** | DCG of the ranking / DCG of the ideal ranking | "How good is the whole ranking, with graded relevance?" |

Averaged over questions, reciprocal rank becomes **MRR (mean reciprocal rank)**. For nDCG, the **discounted cumulative gain** sums each result's gain, discounted by position:

$$\text{DCG@k} = \sum_{r=1}^{k} \frac{2^{g_r} - 1}{\log_2(r + 1)}, \qquad \text{nDCG@k} = \frac{\text{DCG@k}}{\text{ideal DCG@k}}$$

where g_r is the grade at rank r. A grade-2 chunk at rank 1 adds 3; at rank 3 it adds 3/2 = 1.5.

Which matters for RAG? The generator sees the top k chunks (k = 3 in Day 77), and usually only needs *one* good one. So **hit rate@k at your k** and **MRR** are the most useful. Recall@k matters when answers need several pieces (multi-hop questions, "list all…") and is capped when many chunks are relevant, as you'll see. nDCG is the standard summary in search research and uses graded labels.

### 3. What to evaluate in generation

A RAG answer can go wrong in different, independent ways, so evaluate them separately:

- **Faithfulness** (groundedness): is every claim in the answer supported by the retrieved passages? An unfaithful answer adds things the passages don't say. This is the closest thing to "hallucination" you can measure automatically.
- **Correctness**: does the answer actually answer the question correctly? A faithful answer can be wrong (the passages were wrong or irrelevant) and a correct answer can be unfaithful (the model knew it from pretraining).
- **Answer relevance**: does it address the question, rather than summarising the passages?
- **Refusal behaviour**: does it refuse unanswerable questions, and *not* refuse answerable ones?
- **Citation accuracy**: if it cites [2], does passage 2 support that sentence?

Together with retrieval relevance, the first and third make up the "RAG triad" (context relevance, groundedness, answer relevance) popularised by the TruLens project. RAGAS (Es et al., 2023) defines automatic versions of faithfulness, answer relevance, context precision and context recall using an LLM.

### 4. Automatic faithfulness checks that run on a CPU

Both of today's checks score each answer **sentence** for support, then report the fraction of supported sentences:

- **Lexical support.** The fraction of a sentence's content words (lower-cased, stopwords removed) that occur anywhere in the context. A sentence is supported at 0.7 or above. It's instant, transparent and deterministic. It can't see negation ("does not store" has the same content words as "stores") and penalises legitimate paraphrase.
- **NLI support.** A **natural language inference** model reads a premise and a hypothesis and outputs probabilities for *entailment*, *contradiction* and *neutral*. Here `cross-encoder/nli-deberta-v3-xsmall` (a 70.8M-parameter cross-encoder trained on the SNLI and MultiNLI datasets) scores each answer sentence (hypothesis) against windows of three consecutive context sentences (premises). The sentence is supported if any window entails it with probability at least 0.5. NLI sees negation and paraphrase, but small NLI models were trained on short, everyday sentences, not on Markdown about NumPy, so they make mistakes. Using three-sentence windows instead of whole 150-word chunks helps: the model was trained on short premises.

Correctness uses the golden set's answer keywords: crude, but it catches "the answer doesn't mention aliases at all". Refusal uses a list of refusal phrases.

### 5. What an LLM judge adds, and what it costs

**LLM-as-a-judge** means asking a strong model to grade an output against a rubric: "List each claim in the answer. For each, say whether the passages support it, quoting the supporting text. Then give a score." Compared with today's checks, a strong judge:

- handles paraphrase, negation, numbers and multi-sentence reasoning far better;
- can grade **correctness** against a reference answer, not just keywords;
- can explain its verdict, which speeds up error analysis;
- can grade things with no simple automatic check: tone, completeness, whether the refusal was appropriate.

It also brings problems you must manage (Zheng et al., 2023, and Day 93):

- **Biases**: preferring the first of two answers (position bias), longer answers (verbosity bias) and answers from its own model family (self-preference).
- **Cost and latency**: one or more large-model calls per answer, on every evaluation run.
- **Nondeterminism and drift**: hosted judges change when the provider updates them; pin versions and re-check.
- **It needs its own evaluation**: measure agreement with human labels on a sample before trusting it.

The cheap checks don't go away. They're deterministic, run in CI in seconds, and catch regressions; the LLM judge runs less often, on a sample, for depth. Day 93 builds an LLM judge; Day 94 runs one with MLflow's GenAI evaluation tools.

## Build (60 min)

The metrics and checks are in [`labs/week_16/evals.py`](../../../labs/week_16/evals.py), the golden set in [`labs/week_16/golden_set.py`](../../../labs/week_16/golden_set.py), and the script is [`labs/week_16/day_079_evals.py`](../../../labs/week_16/day_079_evals.py):

```bash
uv run python labs/week_16/day_079_evals.py
```

It took about 5 minutes on the reference machine, mostly reranking and generation. The first run downloads the NLI model (about 280 MB).

### Step 1 — The metrics on one ranking you can check by hand (10 min)

Before trusting metric code on 24 questions, check it on one example you can compute on paper. A retriever returned chunks [7, 3, 9, 1, 4]. Chunks 3, 4 and 8 are relevant, with grades 2, 1 and 1; chunk 8 wasn't retrieved.

```python
def reciprocal_rank(ranked, relevant, k=None):
    for rank, i in enumerate(ranked[:k] if k else ranked, start=1):
        if i in relevant:
            return 1.0 / rank
    return 0.0

def dcg(gains):
    return sum((2**g - 1) / math.log2(r + 1) for r, g in enumerate(gains, start=1))
```

```text
ranking [7, 3, 9, 1, 4], relevant [3, 4, 8] with grades {3: 2, 4: 1, 8: 1}
  hit@1 0  hit@5 1  recall@5 0.667  RR 0.500  nDCG@5 0.552
```

**What just happened?**

- **Hit@1 is 0** (chunk 7 isn't relevant) and **hit@5 is 1** (chunk 3 is in the top 5).
- **Recall@5 = 2/3**: chunks 3 and 4 were found, 8 wasn't.
- **RR = 1/2**: the first relevant chunk is at rank 2.
- **nDCG@5 = 0.552.** By hand: DCG = (2² − 1)/log₂3 + (2¹ − 1)/log₂6 = 1.893 + 0.387 = 2.280. The ideal ranking puts grades 2, 1, 1 first: 3/1 + 1/log₂3 + 1/2 = 4.131. 2.280 / 4.131 = 0.552. The code agrees with the paper version, and `test_week16.py` checks these values.

### Step 2 — Seven retrieval configurations (20 min)

The script evaluates BM25, dense and hybrid retrieval on both chunkings, plus hybrid + rerank on Markdown chunks, over the 24 answerable questions. Binary metrics use grade-2 chunks; nDCG uses both grades.

```python
grades = relevance(item, chunks)                    # {chunk_id: 1 or 2}
rel = {i for i, g in grades.items() if g == 2}
ids = [i for i, _ in retriever.search(item.question, 10)]
row = {"hit@5": hit_rate_at_k(ids, rel, 5), "MRR@10": reciprocal_rank(ids, rel, 10),
       "nDCG@10": ndcg_at_k(ids, grades, 10), ...}
```

```text
24 answerable questions; grade-2 Markdown chunks per question: median 13, min 7, max 49

chunks    retriever         hit@1    hit@5 recall@5   MRR@10  nDCG@10   s/query
fixed     BM25              0.333    0.792    0.120    0.533    0.392     0.004
fixed     dense             0.583    0.917    0.182    0.713    0.515     0.363
fixed     hybrid            0.458    0.875    0.174    0.647    0.511     0.019
markdown  BM25              0.417    0.750    0.133    0.564    0.414     0.005
markdown  dense             0.708    0.917    0.188    0.791    0.551     0.018
markdown  hybrid            0.542    0.875    0.178    0.702    0.531     0.026
markdown  hybrid+rerank     0.458    0.917    0.164    0.638    0.475     2.524

95% bootstrap intervals for MRR@10 (Markdown chunks):
  BM25           0.564  [0.410, 0.722]
  dense          0.791  [0.655, 0.917]
  hybrid         0.702  [0.556, 0.839]
  hybrid+rerank  0.638  [0.498, 0.771]
  paired difference dense - BM25: +0.226  [+0.046, +0.412]
```

**What just happened?**

- **Recall@5 is low for a structural reason.** A typical question has 13 grade-2 chunks (the key phrase recurs throughout its day), so even a perfect top 5 scores at most 5/13 ≈ 0.38. Here recall@5 measures the labels more than the retriever. Hit rate and MRR are the meaningful numbers.
- **Dense retrieval wins on this golden set**: 92% of questions get a relevant chunk in the top 5, 71% at rank 1 with Markdown chunks.
- **Markdown chunking helps every retriever** on hit@1 and MRR: BM25 +0.031 MRR, dense +0.078, hybrid +0.055. The heading path is doing work. (The intervals are too wide to call each of these differences certain on 24 questions.)
- **Hybrid is *worse* than dense here.** On Day 77, hybrid looked like the safe choice. But these questions were deliberately paraphrased, which is BM25's weakness, and RRF lets BM25's wrong answers pull dense's right ones down. On a golden set with many exact-term queries (error codes, commands), the result could flip. *Your query mix decides*, which is why the golden set should come from real queries.
- **The reranker didn't help top-rank quality** (MRR 0.638 against 0.702 for its own first stage, and hit@1 0.458), while costing 2.5 s per query on this CPU. Step 3 looks at why.
- **Only one difference is clearly real.** The paired bootstrap interval for dense − BM25, [+0.046, +0.412], excludes zero, so dense is better than BM25 here. The other intervals overlap heavily: with 24 questions, you can't claim dense beats hybrid or the reranker by these amounts. A **paired** comparison (resampling questions and computing the difference within each resample) is more sensitive than comparing two separate intervals, because both systems face the same hard and easy questions.
- **Latency:** BM25 about 5 ms, dense about 20 ms, rerank 2.5 s. (Fixed-chunk dense shows 0.363 s because the first query loaded the embedding model; the vectors themselves came from the cache.)

### Step 3 — What the numbers hide (10 min)

Aggregates hide which questions fail and why. The script lists every question where the reranker's top chunk isn't grade 2:

```text
questions where hybrid+rerank's top chunk is not grade 2 (gold file + key phrase):
  q03 (gold: 011) top: 013 '7. The "don't tune on test" rule, and ne' grade 0
  q04 (gold: 012) top: 001 'Warm-up (10 min)' grade 0
  q06 (gold: 015) top: 013 '5. Cross-validation' grade 0
  q10 (gold: 019) top: 002 'CI from day one' grade 0
  q11 (gold: 008) top: 008 'The problem today solves' grade 1
  q12 (gold: 009) top: 012 '8. Reporting with uncertainty' grade 0
  q13 (gold: 009) top: 019 'Check your understanding' grade 0
  q14 (gold: 011) top: 013 '7. The "don't tune on test" rule, and ne' grade 0
  q16 (gold: 002) top: 001 'Step 1 — Install uv and clone the course' grade 0
  q17 (gold: 001) top: 011 '7. Data leakage, in depth' grade 0
  q19 (gold: 020) top: 017 'Study with NotebookLM' grade 0
  q20 (gold: 007) top: 008 'Warm-up (10 min)' grade 0
  q21 (gold: 006) top: 006 '1. Two pictures of a vector' grade 1

q16: Which tool does the course use to manage Python versions, virtual environments and lockfiles?
  top chunk (day-001-the-ml-landscape): Day 1 — The ML landscape for an infrastructure engineer > Build (55 min) > Step 1 — Install uv and clone the course (10 min)
[uv](https://docs.astral.sh/uv/) manages Python versions, virtual environments and dependencies. Day 2 explains it properly; today you  ...
```

**What just happened?**

- **Some "misses" are label gaps.** q16's top chunk, from Day 1, literally says "uv manages Python versions, virtual environments and dependencies". It's a perfect answer, graded 0 because the label names Day 2. q12's top chunk is Day 12's "Reporting with uncertainty", which explains the bootstrap; the label names Day 9. The reranker was *right* and the metric penalised it. **Unjudged isn't irrelevant.**
- **Some are near misses.** q11 and q21 put a grade-1 chunk from the right day first: the right section, without the exact key phrase.
- **Some are real failures.** Warm-up and "Study with NotebookLM" chunks are lists of questions about many topics, and the reranker, trained on web search, likes their density of matching words. q04 ("Why is a 99% accurate classifier not necessarily any good?") got a Day 1 Warm-up first.
- **What to do with this.** Fix the labels (add Day 1 to q16's acceptable sources; accept Day 12 for q12), and consider excluding Warm-up and Check-your-understanding blocks from the index, or down-weighting them. Then *re-measure*: you'd expect the reranker's numbers to improve more than dense's, because its "misses" were more often label gaps. Reading the failures is how evaluation improves the system, not just scores it.
- **Rule:** never ship a retriever change on an aggregate alone. Look at the per-question differences.

### Step 4 — Generation evals: faithfulness, correctness, refusals (15 min)

Now the full pipeline: hybrid + rerank retrieval, the Day 77 retrieval gate at −7.0, SmolLM2-360M-Instruct with 64 new tokens, on six answerable and both unanswerable questions. Each answer gets lexical and NLI faithfulness, a keyword check and a refusal check:

```python
a = rag.ask(item.question, max_new_tokens=64)
ctx = [c.text for c in a.chunks]
rec = {"lexical": lexical_faithfulness(a.answer, ctx),
       "nli": judge.faithfulness(a.answer, ctx) if not a.gated else 1.0,
       "keywords": mentions_any(a.answer, item.answer_keywords), "refused": is_refusal(a.answer)}
```

```text
qid   gen s  lexical    NLI  keywords  refused  answer
q02     8.9     1.00   0.00     False    False  The slicing a NumPy array shares memory with the original when it crea
q07    19.1     0.50   0.50     False    False  Based on the context passages, it seems that you should log parameters
q08    18.2     0.67   0.67      True    False  To point a deployment at whichever registered model version is current
q09    11.2     1.00   1.00      True    False  DVC stores data files so identical content is only kept once by storin
q12     9.4     1.00   1.00      True    False  You can get a confidence interval for a metric by resampling your test
q16    10.1     0.00   1.00      True    False  The course uses the `uv` tool to manage Python versions, virtual envir
q25     0.0     0.00   1.00         -     True  I don't know based on the course notes.
q26     0.0     0.00   1.00         -     True  I don't know based on the course notes.

answerable: mean lexical faithfulness 0.69, mean NLI faithfulness 0.69, keyword correctness 0.67, wrongly refused 0/6
unanswerable: correctly refused 2/2

sentence-level view of the least-supported answer (q02):
  NLI windows 0.04 (whole chunks 0.03)  lexical 0.92  The slicing a NumPy array shares memory with the original when it creates a new header tha
```

**What just happened?**

- **The averages agree; the questions don't.** Mean lexical and NLI faithfulness are both 0.69, but they disagree completely on q02 and q16.
- **q02, an NLI false negative.** The answer ("slicing shares memory with the original when it creates a new header…") closely follows Day 3's text, "many operations create a new header that…". Lexical support is 0.92; NLI gives 0.04. The small NLI model doesn't follow the technical paraphrase.
- **q16, a lexical false negative.** "The course uses the `uv` tool to manage Python versions, virtual environments and lockfiles" is correct and supported, but the context says "manages" and "lockfile", and exact word matching scores the sentence below 0.7. NLI handles the inflection.
- **q07, a faithful-looking wrong answer.** Both checks give 0.5, and the keyword check catches it: the answer says to log by hand and never mentions autologging. Faithfulness and correctness are different things.
- **Refusals are right.** Both unanswerable questions were gated (0.0 s of generation) and no answerable question was refused. On these 6 + 2 questions, the gate made no mistakes; that's a very small sample.
- **Unanswerables score 1.0 NLI by convention** (a refusal makes no claims), and 0.00 lexical because the refusal's words aren't in the context. Exclude refusals from faithfulness averages, as the summary line does.
- **Six answers aren't a benchmark.** This step shows how to measure; a real generation eval needs dozens of questions and a stronger generator. Day 80 turns these into regression thresholds.

### Step 5 — When the two checks disagree (5 min)

To see each check's blind spots, score four hand-written claims against the top three dense chunks for the DVC question: copied from the context, paraphrased, negated, and unsupported:

```text
context: top-3 dense chunks for q09 ('How does DVC store data files so identical content is only kept once?')
  copied       lexical 0.70  NLI whole chunks 0.78  3-sentence windows 0.98  DVC stores each file in its cache under a name derived from a hash of its content.
  paraphrased  lexical 0.44  NLI whole chunks 0.69  3-sentence windows 0.70  Identical data is saved only once because files are addressed by a checksum.
  negated      lexical 0.67  NLI whole chunks 0.00  3-sentence windows 0.01  DVC does not store files under a name derived from a hash of their content.
  unsupported  lexical 0.43  NLI whole chunks 0.00  3-sentence windows 0.00  DVC compresses every file with gzip before uploading it to S3.
```

**What just happened?**

- **Lexical overlap can't see negation.** The negated claim scores 0.67, almost the same as the copied one (0.70). Adding "not" changes the meaning but not the content words.
- **Lexical overlap punishes paraphrase.** The paraphrase is true but scores 0.44, about the same as the unsupported claim (0.43). Only the *threshold* keeps lexical support usable at all.
- **NLI separates all four**: 0.98 and 0.70 for the supported claims, 0.01 and 0.00 for the others.
- **Windows help NLI.** The copied claim goes from 0.78 against whole chunks to 0.98 against three-sentence windows: the evidence isn't diluted by 150 words of other material. In development, windows also fixed false negatives on real answers (q12 rose from 0.24 to 0.9). They aren't free of errors: in one exploratory run with different context chunks, a window scored the negated claim 0.80. Always look at a sample of sentences, not just the score.
- **Use both.** Lexical support is a cheap, explainable smoke alarm; NLI catches negation and paraphrase; neither checks correctness. An LLM judge would add correctness and reasoning, at the cost Learn §5 described.

## Reflect (15 min)

### Check your understanding

1. A retriever returns [12, 5, 8, 3, 9] and the relevant set is {8, 9, 20}. Compute hit@1, hit@3, recall@5, reciprocal rank and precision@5.
2. Why is hit rate@3 usually more useful than recall@3 for a RAG system that passes three chunks to the generator?
3. Why did recall@5 stay below 0.19 for every retriever, even the best?
4. Dense MRR is 0.791 [0.655, 0.917] and hybrid MRR is 0.702 [0.556, 0.839]. Can you conclude dense is better? What would you compute instead?
5. The reranker's hit@1 was lower than dense's. Give two reasons from Step 3 why that number may be unfair to the reranker, and one reason it may be fair.
6. What's the difference between faithfulness and correctness? Give an example of an answer that's faithful but wrong.
7. Which check, lexical or NLI, would catch "the test set should be used many times during tuning" if the context says it should be used once? Why?
8. Name two things an LLM judge would add to Step 4, and two risks you'd need to manage.

<details>
<summary>Answers</summary>

1. hit@1 = 0 (12 isn't relevant); hit@3 = 1 (8 is at rank 3); recall@5 = 2/3 (8 and 9 found, 20 not); RR = 1/3; precision@5 = 2/5 = 0.4.
2. Because the generator usually needs just one passage that contains the answer, and sees all three anyway. Recall@3 penalises the retriever for not returning *every* relevant chunk, which doesn't matter if one is enough. Recall matters more for questions that need several pieces.
3. Many chunks are relevant per question (median 13 grade-2 chunks), so five results can cover at most 5/13 of them. The metric is capped by the labels, not the retriever.
4. No: the intervals overlap a lot, and with 24 questions the difference could be noise. Compute a paired bootstrap interval for the per-question difference (dense − hybrid), as the script does for dense − BM25, and see whether it excludes zero. Better still, add questions.
5. Unfair: label gaps (q16 and q12 top chunks answer the question but are in a different file); near misses with grade-1 chunks from the right section (q11, q21). Fair: it really did prefer Warm-up and NotebookLM question lists for several questions, which would give the generator worse context.
6. Faithfulness: every claim is supported by the retrieved passages. Correctness: the answer is right. If retrieval returns an outdated passage saying "use stages for promotion" and the model repeats it, the answer is faithful and wrong. q07's answer was partly faithful (0.5) and wrong.
7. NLI: the claim contradicts the context, and NLI models are trained to detect contradiction. Lexical overlap would find "test", "set", "used", "tuning" in the context and likely score it as supported.
8. Adds: correctness against a reference answer; handling of paraphrase and reasoning; explanations for each verdict; grading of things like completeness. Risks: biases (position, verbosity, self-preference); cost and latency; nondeterminism and model drift; the need to validate it against human labels.

</details>

### Journal prompt

You've been asked to sign off a RAG assistant for your organisation's internal documentation. Write down the evaluation you'd require before launch: how the golden set is built (sources of questions, how many, how labelled, who reviews), which retrieval and generation metrics, what thresholds, and what you'd monitor after launch. Which of today's pitfalls (label gaps, small samples, cheap checks' blind spots) worries you most?

### Study with NotebookLM

Add this session file, [`labs/week_16/evals.py`](../../../labs/week_16/evals.py), and the RAGAS and LLM-as-a-judge papers (Further reading) to your **Week 16** notebook.

Prompts:

- "Give me three ranked lists with relevance labels and ask me to compute hit@k, MRR and nDCG for each. Check my working."
- "Compare the faithfulness metric in RAGAS with the lexical and NLI checks in my notes. When would each fail?"
- "What biases do LLM judges have, and how would I detect each one in my own evaluation?"

## Stretch goals (optional)

1. **Fix the labels.** Let a `GoldenItem` accept several source files, add Day 1 for q16 and Day 12 for q12, and re-run Step 2. How much does each retriever's MRR change? Does the reranker gain most?
2. **Paired comparisons.** Add paired bootstrap intervals for dense − hybrid and hybrid+rerank − hybrid. Which differences are real?
3. **Filter the index.** Drop Warm-up, Check your understanding and NotebookLM sections from the chunks, and re-measure. Is there a cost (questions whose best chunk was in a Warm-up answer)?
4. **Grow the golden set.** Write 10 more questions, including 4 exact-term questions (commands, flags, file names) and 2 more unanswerable ones. Does hybrid overtake dense?
5. **An LLM judge.** If you have API access, write a judge prompt that extracts claims and checks each against the passages, run it on Step 4's answers and compare with the NLI scores. Note the cost and time.

## Further reading

- Manning, Raghavan and Schütze, [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/), chapter 8, "Evaluation in information retrieval" (free online).
- Thakur et al., [BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663) (2021): nDCG@10, and why in-domain winners don't always transfer.
- Es et al., [Ragas: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217) (2023).
- Zheng et al., [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) (2023): agreement with humans, and position, verbosity and self-enhancement biases.
- Model card for [`cross-encoder/nli-deberta-v3-xsmall`](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall).

## New terms

golden set (for RAG), relevance label, graded relevance, silver labels, unjudged documents, hit rate@k (success@k), recall@k, precision@k, reciprocal rank, MRR (mean reciprocal rank), DCG (discounted cumulative gain), nDCG (normalised discounted cumulative gain), paired bootstrap, faithfulness (groundedness), correctness, answer relevance, citation accuracy, RAG triad, RAGAS, lexical support, natural language inference (NLI), entailment, premise, hypothesis, LLM-as-a-judge, position bias, verbosity bias, self-preference bias
