# Day 81 — Dataset design: instruction formats, chat templates, deduplication, contamination

> **Month 5 · Week 17 · Session 81 of 120** · ~2 hours
> **Prerequisites:** Day 80 (the Month 4 capstone: you can tokenize text, run a causal language model and explain next-token cross-entropy loss); Day 12 (evals, baselines and why held-out data must stay held out)
> **You will leave with:** a reproducible issue-triage dataset (train / eval / test) for the whole month, rendered with a real chat template, with an assistant-only loss mask, deduplicated and checked for train–test contamination

## Learning objectives

- **Explain** the two instruction-data formats used by Hugging Face TRL (Transformer Reinforcement Learning), conversational and prompt-completion, and how a chat template turns either into the exact token stream the model sees.
- **Implement** an assistant-only loss mask and say why fine-tuning on prompt tokens wastes capacity.
- **Implement** exact deduplication with content hashes, and near-duplicate detection with shingles, Jaccard similarity and MinHash with locality-sensitive hashing (LSH).
- **Diagnose** train–test contamination with n-gram overlap and nearest-neighbour similarity, and **compare** their false-positive behaviour on templated text.
- **Produce** clean, versioned splits that every later lab in the month reuses.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Month 4 |
| 0:10–0:50 | Learn | The month's task; instruction formats; chat templates; loss masking; deduplication; contamination |
| 0:50–1:45 | Build | Generate the issue dataset, render chat templates, build the loss mask, dedup, decontaminate |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. A causal language model (LM) is trained to minimise cross-entropy on the next token. What exactly is the "label" for position $t$ in a training sequence?
2. Why does the tokenizer matter when you move a prompt from one model family to another?
3. On Day 12 you held out a test set and used it once. Name two ways information from the test set can leak into training without anyone "looking at" it.
4. Your Month 4 capstone retrieval-augmented generation (RAG) demo had evals. What did they measure, and what did they *not* measure?

<details>
<summary>Answers</summary>

1. The token at position $t+1$. Inputs and labels are the same sequence shifted by one, so every position is a training example. Today you'll switch some of those positions off.
2. Each family has its own vocabulary and its own special tokens (start and end of turn, system markers). A prompt formatted for one family can be tokenized into meaningless fragments by another, or miss the markers entirely.
3. Duplicates (the same item appears in both splits, often with tiny edits), and preprocessing fitted on all the data (Day 11). For LLMs (large language models) there's a third: the test items were in the pretraining or fine-tuning corpus.
4. Typically retrieval hit rate and answer quality on a small golden set. They didn't measure robustness, safety, cost, or behaviour on inputs unlike the golden set. This month makes evals the core discipline.

</details>

## Learn (40 min)

### 1. The month's task: triage GitHub issues

For the next 20 days you'll fine-tune and evaluate a small open model on a task you know well: **issue triage**. Given an issue's title and body, reply with one label: `bug`, `feature`, `docs` or `question` (and, later in the month, a priority). It's a real workload. Large repositories get hundreds of issues a week, and a wrong label sends work to the wrong team.

It's also a good teaching task. The answer is short and checkable, so evaluation is exact. Yet the inputs are messy free text, the labels are partly subjective (is "how do I configure X?" a `question` or a `docs` gap?), and there's an easy classical baseline to keep you honest.

We use a **synthetic, seeded** dataset so the whole month runs offline and reproducibly: [`labs/week_17/issues.py`](../../../labs/week_17/issues.py). It renders issues from 17 templates across four fictional repositories (`octo-cli`, `octo-web`, …) and plants the traps real data has:

- **Exact and near-duplicates**: the same issue filed twice, verbatim or with a bumped version number, a shouted title, an appended "+1, same here" comment or a "Re-filing because…" note.
- **Contamination**: a few eval and test issues are lightly edited copies of training issues.
- **Label noise**: 6% of training labels are flipped. The hidden column `_clean_label` keeps the answer key for Day 99.
- **Ambiguous and held-out templates**: some templates are genuinely ambiguous, and some appear only in eval and test, so you can measure generalisation to unseen phrasings.

> **In production.** You'd export real issues with the GitHub REST or GraphQL API and use their current labels as targets. Those labels are noisier than you expect: many people applied them, conventions drifted, and some were applied by bots. Day 93 covers building a small "golden" set whose labels are checked carefully.

### 2. Instruction data: two formats

**Instruction tuning**, also called supervised fine-tuning (SFT), teaches a pretrained model to follow a specific instruction format by training on (instruction, desired response) pairs. The model doesn't change shape; only the data does. Two dataset formats dominate, and TRL accepts both.

The **conversational format** is a list of messages with roles:

```python
{"messages": [
    {"role": "system", "content": "Triage this GitHub issue. Reply with one label: bug, feature, docs, question."},
    {"role": "user", "content": "Title: Feature request: use OIDC instead of long-lived tokens\n\n..."},
    {"role": "assistant", "content": "feature"},
]}
```

The **prompt-completion format** is the same conversation split into what the model is given and what it should produce:

```python
{"prompt": [{"role": "system", ...}, {"role": "user", ...}],
 "completion": [{"role": "assistant", "content": "feature"}]}
```

The split is the point. Prompt-completion makes explicit which tokens are the "answer", and TRL uses that to compute loss on the completion only (§4). A third, older style, plain `{"text": "..."}`, trains on every token. It's still used for continued pretraining on raw documents.

The **system prompt** is the instruction that frames the whole conversation. Keep it short and *identical* at training and inference time. If you train with one system prompt and serve with another, you've built a small **training–serving skew** (Day 18).

### 3. Chat templates: the model's wire protocol

A model never sees "roles". It sees tokens. A **chat template** is the function that serialises a message list into the exact string (and so the tokens) the model was trained on. It's stored as a Jinja template in the tokenizer's config, and `tokenizer.apply_chat_template(messages)` renders it.

SmolLM2, our base model this month, uses **ChatML (Chat Markup Language)**, a format introduced by OpenAI and now common in open models:

```text
<|im_start|>system
Triage this GitHub issue. Reply with one label: bug, feature, docs, question.<|im_end|>
<|im_start|>user
Title: ...<|im_end|>
<|im_start|>assistant
feature<|im_end|>
```

`<|im_start|>` and `<|im_end|>` are **special tokens**: single vocabulary entries that ordinary text can't produce by accident. Two details catch people out:

- **`add_generation_prompt=True`** appends `<|im_start|>assistant\n`, so that at inference the model's next token *is* the answer. Training renders the full conversation; inference renders the prompt plus this opener, the **generation prompt**. Get it wrong and the model may first generate the role marker, or a whole new user turn.
- **Templates inject defaults.** SmolLM2's template adds "You are a helpful AI assistant named SmolLM, trained by Hugging Face" whenever you don't pass a system message. You'll see this in the lab. Always render and *read* a few examples before training.

> **Infra analogy.** A chat template is a wire protocol, like the framing of a gRPC message: both ends must agree byte for byte. **Where it breaks:** a protocol mismatch usually fails loudly. A template mismatch fails quietly, as slightly worse answers, which is why you only find it with evals.

Different families use different templates. Llama 3 uses `<|start_header_id|>` headers, Qwen3 uses ChatML plus "thinking" markers, Gemma has its own turn markers. Never hand-write the format. Always call `apply_chat_template` on the tokenizer you'll train and serve with.

### 4. Assistant-only loss masking

In plain causal-LM training every position contributes loss. For instruction tuning that's wasteful and often harmful. Our prompts are about 95 tokens of issue text and the answer is one word. If every token counted, 97% of the gradient would teach the model to *write GitHub issues*, not to *triage* them.

The fix is a **loss mask**. When PyTorch's cross-entropy loss sees the label value −100 (`ignore_index`), it skips that position. So you copy `input_ids` into `labels` and overwrite every non-assistant position with −100:

$$
\mathcal{L} = -\frac{1}{|A|}\sum_{t \in A} \log p_\theta(x_t \mid x_{<t})
$$

Read it as: average the negative log-probability of each token, *only over the set $A$ of assistant-answer positions*. The prompt still flows through the model as context (it's in the input); it just isn't a target.

TRL 1.x gives you two ways to get this:

- **Prompt-completion data** with `completion_only_loss=True`, the default for that format. TRL tokenizes prompt and completion separately and masks the prompt. This works with any model.
- **Conversational data** with `assistant_only_loss=True`. This relies on `{% generation %}` markers inside the chat template that tell the tokenizer which characters are assistant output. SmolLM2's template doesn't have them, so the option wouldn't work for us. That's why this month uses prompt-completion data.

In the lab you'll build the mask yourself: render the prompt (with the generation prompt) and the full conversation, and mask the common prefix. On our example, 93 of 96 tokens are masked. The three trained tokens are `feature`, `<|im_end|>` and a newline. Training on `<|im_end|>` matters: it's how the model learns to *stop*.

### 5. Deduplication: exact, then near

Duplicates hurt in three ways. They overweight some examples (the model memorises them), they waste compute, and when a duplicate straddles the train/test boundary they inflate your eval. Lee et al. (2021) found that deduplicating pretraining corpora cut the rate at which models emit memorised training text roughly tenfold, and that models reached the same quality in fewer training steps.

**Exact deduplication** normalises the text (lowercase, collapse whitespace, strip punctuation), hashes it with SHA-256 and keeps one row per hash. It's cheap, linear in the number of documents, and catches copy-paste duplicates. It misses "the same issue with a different version number".

**Near-duplicate** detection represents each document as a set of **shingles**: overlapping word *k*-grams (we use $k=5$). Two documents' similarity is the **Jaccard similarity** of their shingle sets:

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

That's the fraction of all distinct shingles that the two documents share: 1 for identical sets, 0 for no overlap. Changing one word in a 60-word issue changes about 5 of its ~56 shingles, so $J \approx 0.8$.

Comparing every pair is $O(n^2)$: fine for 800 issues, impossible for 800 million web pages. **MinHash** makes it scale. Apply a random hash function to every shingle in a document and keep the minimum. The probability that two documents share the same minimum equals their Jaccard similarity. Do this with 128 different hash functions and the fraction of matching minimums estimates $J$. Each document becomes a fixed 128-number **signature**, whatever its length.

**Locality-sensitive hashing (LSH)** then avoids comparing every signature with every other. Split each signature into bands (we use 32 bands of 4 values) and bucket documents by each band's hash. Only documents that collide in at least one band become candidate pairs, which you then verify. Similar documents collide with high probability; dissimilar ones rarely do.

> **Infra analogy.** Exact dedup is content-addressed storage, like container image layers keyed by digest. MinHash + LSH is closer to rsync's rolling checksums: cheap fingerprints that find *similar* blocks without comparing everything byte by byte. **Where it breaks:** layer digests are exact. MinHash is probabilistic, so you tune bands and rows to trade missed duplicates against false candidates, then verify candidates exactly.

Union-find (disjoint sets) groups the confirmed pairs into clusters, and you keep one representative per cluster. Two cautions:

- **Dedup within each split, then check across splits.** Within train it's hygiene. Across splits it's contamination control (§6).
- **The threshold is a judgement call.** At $J \ge 0.7$ most of our planted duplicates are caught, but on short issues an appended sentence changes a large share of the shingles, and those slip under it. You'll see this in the lab ("12 of 82 groups still hold more than one copy"). Lower the threshold and you start merging genuinely different issues that share boilerplate.

### 6. Contamination: is your test set in your training set?

**Contamination** means eval items (or close variants) were seen in training. The model's score then measures memory, not skill. It's the LLM-era version of Day 11's leakage, and it's everywhere: public benchmarks get scraped into pretraining corpora, and teams paste eval examples into fine-tuning data while debugging.

Two families of checks:

- **n-gram overlap.** Collect all word *n*-grams from the training data, then for each eval item compute the fraction of its *n*-grams that appear in that set. The GPT-3 paper (Brown et al., 2020) flagged a benchmark item as potentially contaminated if it shared any 13-gram with the training corpus. It's cheap and scales with Bloom filters or suffix arrays.
- **Nearest-neighbour similarity.** For each eval item, find its most similar training document (Jaccard on shingles, or embedding cosine similarity) and flag it above a threshold.

They behave differently on our data, and that's today's most important lesson. Issue templates share boilerplate ("Steps to reproduce", "Request ID"), so *corpus-level* n-gram overlap flags many clean items: any 13-gram of boilerplate exists *somewhere* in train. *Document-level* nearest-neighbour similarity asks a sharper question, "is there one training issue that this is a copy of?", and it separates leaks from clean items much better. You'll measure both against the planted leaks.

What to do with a flagged item: **decontaminate** by removing it from the eval set, not by removing the training item. The eval set is the smaller, more precious artifact. A few false positives just mean a slightly smaller eval set; a false negative means an inflated score.

> **In production.** You rarely know what's in a base model's pretraining data, so you can't fully check contamination against it. Mitigations: build private eval sets from your own recent data (issues filed after the model's training cutoff can't be in its pretraining data), keep eval sets out of public repositories, and treat suspiciously high public-benchmark scores with suspicion. Day 91 returns to this.

### 7. Splits you can trust

Put it together and the month's data contract is:

1. Generate (or export) raw splits with a fixed seed.
2. Dedup the training split, exact then near.
3. Drop eval and test items whose nearest training issue has Jaccard ≥ 0.6.
4. Freeze the result. Every lab calls the same function, [`load_clean_splits()`](../../../labs/week_17/dataprep.py), so all numbers this month are comparable.

That last step is what Month 1's data versioning was for. Treat the clean splits as a versioned artifact and log their fingerprint (a hash of the content) with every run. You'll do that on Day 85.

## Build (55 min)

You'll generate the dataset, render it with SmolLM2's chat template, build the loss mask by hand, then deduplicate and decontaminate. The reference solution is [`labs/week_17/day_081_dataset_design.py`](../../../labs/week_17/day_081_dataset_design.py). The reusable code is in [`labs/week_17/issues.py`](../../../labs/week_17/issues.py) (generator) and [`labs/week_17/dataprep.py`](../../../labs/week_17/dataprep.py) (formats, dedup, contamination), with tests in [`labs/week_17/test_dataprep.py`](../../../labs/week_17/test_dataprep.py).

```bash
uv sync --group month-05        # once: TRL, PEFT, datasets, lm-eval, inspect-ai ...
uv run python labs/week_17/day_081_dataset_design.py
```

It runs in under a minute; the first run downloads SmolLM2's tokenizer from the Hugging Face Hub.

### Step 1 — Meet the data (5 min)

Read `issues.py` top to bottom first: the templates, the slot fillers, and how `generate()` plants duplicates, leaks and noise. Then generate and look:

```text
train  800 rows  labels={'bug': 294, 'feature': 201, 'question': 165, 'docs': 140}
eval   160 rows  labels={'bug': 57, 'feature': 38, 'question': 38, 'docs': 27}
test   240 rows  labels={'bug': 101, 'feature': 57, 'question': 51, 'docs': 31}

Example issue:
Title: Feature request: use OIDC instead of long-lived tokens

Use case: our team wants to use OIDC instead of long-lived tokens. Proposed API: a new option in the config loader.

Request ID: a31cf85c.
-> label=feature  priority=p2
```

**What just happened?** The classes are imbalanced (bugs are about 37%), like real trackers. A model that always says `bug` scores about 37% accuracy, the floor for the zero-shot baseline you'll measure on Day 84. The request ID is random noise. It makes exact duplicates rarer, just as real issues differ in timestamps and log snippets.

### Step 2 — Formats and the chat template (10 min)

Write `to_messages(row)` and `to_prompt_completion(row)` in `dataprep.py`, then render one example:

```python
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
print(tok.apply_chat_template(msgs, tokenize=False))
print(tok.apply_chat_template(msgs[1:], tokenize=False))   # no system message
```

```text
Rendered with SmolLM2's chat template (ChatML):
<|im_start|>system
Triage this GitHub issue. Reply with one label: bug, feature, docs, question.<|im_end|>
<|im_start|>user
Title: Feature request: use OIDC instead of long-lived tokens

Use case: our team wants to use OIDC instead of long-lived tokens. Proposed API: a new option in the config loader.

Request ID: a31cf85c.<|im_end|>
<|im_start|>assistant
feature<|im_end|>

Without a system message the template injects its default one:
  You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
```

**What just happened?** The template wrapped each message in `<|im_start|>role` … `<|im_end|>`. When you dropped the system message, the template quietly added its own. If your training data had no system prompt and your serving code did (or the reverse), the model would see two different distributions. Print the rendered string; don't trust your mental model of the template.

### Step 3 — Build the assistant-only mask (10 min)

Implement `tokenize_with_assistant_mask(tokenizer, messages)`:

1. Render the prompt (all messages but the last) with `add_generation_prompt=True`, and render the full conversation.
2. Assert that the full rendering starts with the prompt rendering. If a template ever breaks this, you want to know.
3. Tokenize both. `labels` is a copy of the full `input_ids` with the first `len(prompt_ids)` positions set to −100.

```text
96 tokens in the conversation, 3 carry loss: 'feature<|im_end|>\n'
masked fraction = 96.9%
```

**What just happened?** Only the answer and the end-of-turn marker are targets. Without the mask, almost all of the gradient would go to predicting issue text. TRL does exactly this when you give it prompt-completion data. Now you know what it's doing and can check it.

### Step 4 — Exact and near-duplicate removal (12 min)

Implement `normalize`, `content_hash` and `exact_dedup`. Then implement `shingles(text, k=5)`, `jaccard`, a `MinHasher` (128 seeded hash functions; `signature()` keeps the minimum per function), `lsh_candidates` (32 bands) and `near_dedup` (verify candidates with exact Jaccard, then union-find). Run them on the training split:

```text
train rows: 800  planted duplicates: 88
exact dedup removed 47; near dedup removed 30 more (30 pairs with Jaccard >= 0.7)
removed 77 rows; planted duplicate groups still holding >1 copy: 12 (of 82)

Example near-duplicate pair (Jaccard 0.80):
  A: Title: Missing documentation for Docker image settings  The Getting started page does not explain how the Dock
  B: Title: Missing documentation for Docker image settings  The Getting started page does not explain how the Dock
  exact Jaccard=0.800  MinHash estimate=0.820
```

**What just happened?** Exact dedup caught the verbatim copies, plus the re-filed issues whose only change was a lower-cased, shouted title (normalisation strips case and punctuation). MinHash + LSH caught 30 more with a bumped version, an appended comment or a "Re-filing" prefix; the two printed issues differ further along than the 110 characters shown. The MinHash estimate (0.82) is close to the true Jaccard (0.80). With 128 hash functions its standard error is about $\sqrt{J(1-J)/128} \approx 0.035$. And 12 planted duplicate groups survive: on short issues an appended sentence changes enough shingles to push Jaccard below 0.7. That's normal: dedup reduces duplication, it doesn't eliminate it.

### Step 5 — Contamination checks (12 min)

Implement `contamination_report(train_texts, eval_texts, n, threshold)` (the fraction of each eval item's word *n*-grams found anywhere in train) and `nearest_train_jaccard(train_texts, eval_texts)`. The generator's `contaminated` column marks the 16 planted leaks in test, so you can score the detectors:

```text
test rows: 240  (planted leaks: 16)
  13-gram overlap >= 0.5: flagged  46  true leaks caught 15  clean items flagged  31
  13-gram overlap >= 0.8: flagged  13  true leaks caught 10  clean items flagged   3
  nearest-train Jaccard >= 0.6: flagged  23  true leaks caught 16  clean items flagged   7
  nearest-train Jaccard >= 0.7: flagged  12  true leaks caught 12  clean items flagged   0
```

**What just happened?** Corpus-level 13-gram overlap can't separate leaks from templated boilerplate. At 0.5 it flags 31 clean items; raising the threshold to 0.8 cuts the false alarms but misses 6 leaks. Nearest-train Jaccard at 0.6 catches all 16 leaks at the cost of 7 clean items; at 0.7 it's perfectly precise but misses 4. For decontamination you want *recall* (an undetected leak inflates your score; a dropped clean item barely matters), so we use 0.6.

### Step 6 — Save the clean splits (6 min)

`load_clean_splits()` packages steps 4–5, and it's what every later lab imports:

```text
saved train=723  eval=149  test=217 -> labs/week_17/output/data/
contaminated rows left in test: 0
```

Run the tests:

```bash
uv run pytest labs/week_17/test_dataprep.py -q
```

They check that the generator is deterministic and plants its traps, that normalisation and exact dedup behave, that MinHash estimates track exact Jaccard, that the near-duplicate and contamination checks catch planted copies, and that the mask covers exactly the assistant tokens with SmolLM2's real chat template.

## Reflect (15 min)

### Check your understanding

1. Why does prompt-completion data make assistant-only loss easy, while conversational data needs special template support?
2. You fine-tuned with SmolLM2's template, but your serving code builds prompts with an f-string: `f"System: {sys}\nUser: {issue}\nAssistant:"`. What happens, and how would you detect it?
3. Two issues have shingle sets of size 50 and 60 and share 40 shingles. What's their Jaccard similarity? Would they be merged at a 0.7 threshold?
4. Why do we remove contaminated items from the *eval* set rather than from the training set?
5. A colleague reports that corpus 13-gram overlap flags 20% of your eval set as contaminated. Before deleting 20% of the eval set, what would you check?
6. Why does it matter that the trained tokens include `<|im_end|>`?

<details>
<summary>Answers</summary>

1. Prompt-completion data already says which part is the answer, so the trainer masks everything before the completion. With a single message list, the trainer must know which *characters* of the rendered string came from assistant messages. That needs `{% generation %}` markers in the template, which many templates (including SmolLM2's) lack.
2. The model sees a format it was never trained on: no `<|im_start|>`/`<|im_end|>` tokens, different role words. It will often ramble or ignore the instruction. Detect it with an eval that runs through the *serving* code path (not a training-side helper), and by logging rendered prompts. Fix it by calling `apply_chat_template` in serving.
3. $|A \cup B| = 50 + 60 - 40 = 70$, so $J = 40/70 \approx 0.571$. Not merged at 0.7.
4. The eval set must measure generalisation to unseen data, so the eval item is the compromised one. Removing a few eval items costs little; keeping a leaked one inflates the score. You can remove the training copy too, but you still need a clean eval set.
5. Whether the flagged n-grams are shared boilerplate (templates, signatures, licence headers) rather than content. Check document-level similarity to the *nearest* training item, read a sample of flagged pairs, and consider stripping boilerplate before computing overlap.
6. The model must learn to end its turn. Without loss on the end-of-turn token it learns the label but not when to stop, so generation runs on until `max_new_tokens`.

</details>

### Journal prompt

Think of a dataset at work you'd want to fine-tune on: issues, incident postmortems, support tickets or pull request descriptions. Where would its duplicates come from? How could it get contaminated with whatever you'd evaluate on? Who would decide what the labels mean?

### Study with NotebookLM

Add to your **Week 17** notebook: this session file; Hugging Face's [chat templating guide](https://huggingface.co/docs/transformers/en/chat_templating); TRL's [dataset formats page](https://huggingface.co/docs/trl/en/dataset_formats); Lee et al., [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499).

Prompts:

- "Quiz me on the difference between conversational and prompt-completion formats, and on when `assistant_only_loss` works."
- "Explain MinHash and LSH with a content-addressed storage analogy, then tell me where the analogy breaks."
- "Give me five realistic ways an eval set gets contaminated in a company, and a check for each."

## Stretch goals (optional)

1. **Tune LSH.** With $b$ bands of $r$ rows, two documents with Jaccard $s$ become candidates with probability $1 - (1 - s^r)^b$. Plot that S-curve for $(b, r) = (32, 4), (16, 8), (64, 2)$. Which puts the steep part nearest 0.7?
2. **Embedding-based contamination check.** Use the Month 4 embedding model to compute cosine similarity between issues, and compare it with Jaccard on the planted leaks. Which catches reworded leaks better?
3. **Strip boilerplate.** Remove lines that occur in more than 5% of training issues before computing 13-gram overlap. How far does the false-positive count fall?

## Further reading

- Hugging Face, [Chat templates](https://huggingface.co/docs/transformers/en/chat_templating): rendering, `add_generation_prompt` and `{% generation %}` markers.
- Hugging Face TRL, [Dataset formats and types](https://huggingface.co/docs/trl/en/dataset_formats).
- Lee et al., [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) (ACL 2022).
- Leskovec, Rajaraman and Ullman, [Mining of Massive Datasets](http://www.mmds.org/), chapter 3: shingling, MinHash and LSH (free online).
- Brown et al., [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (2020), appendix C: the 13-gram contamination analysis.

## New terms

issue triage, conversational format, prompt-completion format, system prompt, ChatML (Chat Markup Language), special tokens, generation prompt (`add_generation_prompt`), loss mask (assistant-only loss, completion-only loss), exact deduplication, near-duplicate, shingle, Jaccard similarity, MinHash, LSH (locality-sensitive hashing), n-gram overlap, decontamination, label noise
