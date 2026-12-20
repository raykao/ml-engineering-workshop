# Day 61 — Tokenization: BPE (byte-pair encoding), WordPiece, SentencePiece; build a BPE tokenizer

> **Month 4 · Week 13 · Session 61 of 120** · ~2 hours
> **Prerequisites:** Phase 1 (Days 1–60), especially Day 33 (embeddings) and Day 10 (log loss); PyTorch basics from Month 2
> **You will leave with:** your own byte-level BPE tokenizer, trained on tiny Shakespeare and tested for lossless round trips, plus a measured comparison with tiktoken and three Hugging Face tokenizers.

## Learning objectives

- **Explain** why language models read token IDs rather than characters or words, and what a tokenizer's vocabulary size trades off.
- **Implement** byte-level byte-pair encoding (BPE): training (learning merges), encoding and decoding, with a test proving that `decode(encode(text)) == text`.
- **Compare** BPE, WordPiece and SentencePiece's Unigram algorithm: how each is trained, how each segments a new word, and which well-known models use which.
- **Measure** tokenizer efficiency (bytes per token) across tokenizers and languages, and connect it to cost, latency and context length.
- **Diagnose** common tokenizer-caused surprises: unknown tokens, leading spaces, numbers, code and non-English text.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Phase 1 |
| 0:10–0:50 | Learn | Text → bytes → tokens; BPE training and encoding; byte-level BPE; WordPiece; SentencePiece and Unigram; special tokens; why tokenization matters in production |
| 0:50–1:45 | Build | Write `bpe.py`, train it, test round trips, compare with tiktoken and Hugging Face tokenizers |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

Phase 2 starts today. These questions reach back across Phase 1 to the ideas you'll lean on this month.

1. On Day 33 you met **embeddings**. What is an embedding layer, mechanically, and what does it take as input?
2. Log loss (Day 10) is the negative log of the probability the model gave to the true class. What happens to it when the model gives the true class probability 1.0? Probability 0.0?
3. In your Phase 1 capstone (Day 60), what was the contract between the client and the model server: what went in, and what came out?
4. A model file holds weights and (implicitly or explicitly) an architecture (Day 41). If you shipped the weights but not the preprocessing code, what would break?

<details>
<summary>Answers</summary>

1. An embedding layer is a lookup table: a matrix with one learned row per ID. It takes integer IDs and returns the corresponding rows. So something must first turn raw input into integer IDs. For text, that something is today's topic, the tokenizer.
2. At probability 1.0 the loss is −log(1) = 0. At probability 0.0 it's −log(0) = infinity. You'll see the same behaviour in Day 62's language-model loss, and it's why smoothing matters.
3. A JSON (JavaScript Object Notation) payload of features in, a probability or label out, with a schema both sides agreed on. For language models, the agreed-on schema includes the tokenizer: client text must become exactly the IDs the model was trained on.
4. Training–serving skew: the model would receive inputs encoded differently from training, and its predictions would be silently wrong. A tokenizer is preprocessing, and it is *part of the model*. Ship and version it with the weights.

</details>

## Learn (40 min)

### 1. Models eat integers

A neural network computes with tensors of numbers. Text is a string. The **tokenizer** is the deterministic program that converts a string into a list of integer **token IDs** and back. It is learned once, before the model is trained, and then frozen. Each ID indexes a row of the model's embedding table (the same lookup table as Day 33), and the model's final layer produces one score per entry in the **vocabulary** (the fixed list of all tokens the model knows).

```mermaid
flowchart LR
    A["'The pod was evicted'"] -->|tokenizer.encode| B["[791, 7661, 574, 3721, 13060]"]
    B -->|embedding lookup| C["5 × d_model tensor"]
    C --> D[transformer]
    D --> E["scores over vocabulary"]
    E -->|pick next ID| F["[...]"]
    F -->|tokenizer.decode| G["text"]
```

(Those are the real `cl100k_base` IDs: `'The'`, `' pod'`, `' was'`, `' ev'`, `'icted'`.)

So what should a token be? There are three obvious choices, and each has a problem:

| Unit | Vocabulary size | Sequence length | Problem |
| --- | --- | --- | --- |
| Characters (or bytes) | ~100 (256 for bytes) | Long: one token per character | Attention cost grows with the square of length (Day 63); the model must learn spelling from scratch |
| Words | Hundreds of thousands, still incomplete | Short | New words, typos, names, code and other languages fall outside the vocabulary: the **out-of-vocabulary (OOV)** problem |
| **Subwords** | 30k–260k, chosen by you | Medium (about 4 English characters per token) | The tokenizer must be *learned* from data, and it has quirks |

Every modern language model uses subwords. Frequent words get a single token (`" the"`, and `" Kubernetes"` in newer vocabularies), rare words are built from pieces (`" k" + "ub" + "ectl"`), and nothing is ever truly unknown. The three main algorithms for learning subwords are BPE, WordPiece and Unigram.

> **Infra analogy.** A tokenizer is like a compression dictionary that client and server must share, such as a zstd dictionary trained on your log lines. **Where it breaks:** compression only cares about size. A tokenizer also shapes what the model can easily learn. Splitting `"1234"` as `"123" + "4"` versus `"1" + "234"` changes how hard arithmetic is for the model, even though both compress equally well.

### 2. Byte-pair encoding (BPE)

BPE started life as a data-compression algorithm (Gage, 1994). Sennrich, Haddow and Birch (2016) adapted it for neural machine translation, and it now underpins GPT-2 through GPT-4o, Llama 3, Qwen, Mistral and most other open models.

**Training** learns an ordered list of **merges**:

1. Start with a base vocabulary of single symbols. Split the training text into those symbols.
2. Count every adjacent pair of symbols in the corpus.
3. Merge the most frequent pair into a new symbol, append the merge to the list, and replace every occurrence in the corpus.
4. Repeat until the vocabulary reaches your target size.

A worked example on the string `aaabdaaabac`:

| Step | Most frequent pair | New token | Corpus afterwards |
| --- | --- | --- | --- |
| 0 | | | `a a a b d a a a b a c` |
| 1 | `a a` (4 times) | `Z = aa` | `Z a b d Z a b a c` |
| 2 | `Z a` (2 times) | `Y = Za` | `Y b d Y b a c` |
| 3 | `Y b` (2 times) | `X = Yb` | `X d X a c` |

Three merges turned 11 symbols into 5. (At step 2, `Z a` and `a b` are tied at 2 occurrences each. Any deterministic tie-break works, as long as it's always the same one; picking `a b` instead gives a different but equally valid vocabulary.) The **vocabulary size** is a hyperparameter: base symbols plus the number of merges you choose to learn.

**Encoding** new text replays the merges *in the order they were learned*. Split the text into base symbols. Then, among all adjacent pairs that have a merge, apply the one learned earliest (its **merge rank**), and repeat until no pair has a merge. **Decoding** is trivial: look up each token's string and concatenate.

Two details matter in practice:

- **Pre-tokenization.** Before BPE runs, the text is split into chunks with a regular expression: roughly words with their leading space, runs of digits, punctuation and whitespace. Merges never cross chunk boundaries, so you don't get tokens like `"dog."` or `"the cat"`. GPT-2's pattern and the GPT-4 (`cl100k_base`) pattern differ mainly in how they treat contractions, digits (cl100k groups at most three) and whitespace.
- **The leading space is part of the token.** `"Hello"` and `" Hello"` are different tokens. This is why prompts that end in a trailing space can behave strangely, and why Hugging Face's GPT-2-style tokenizers display a space as `Ġ`.

### 3. Byte-level BPE: no unknown tokens, ever

If the base symbols are *characters*, any character missing from training (an emoji, a Hangul syllable) has no token, and you need an `[UNK]` placeholder. GPT-2 (Radford et al., 2019) fixed this with **byte-level BPE**. Text is first encoded as **UTF-8** (Unicode Transformation Format, 8-bit), which turns every possible string into a sequence of values from 0 to 255. With those 256 byte values as the base vocabulary, every string is representable. Worst case, a rare character costs one token per byte: `"👋"` is four UTF-8 bytes and, in a small vocabulary, four tokens.

GPT-2's vocabulary is 50,257 tokens: 256 bytes, 50,000 merges and one special `<|endoftext|>` token. Two consequences of byte-level BPE:

- A single token can be *part* of a character. Decoding an arbitrary slice of tokens can produce invalid UTF-8, which is why streaming APIs buffer bytes until a character is complete, and why our decoder uses `errors="replace"`.
- Tokenizers trained mostly on English spend most merges on English. Other scripts get fewer merges, so the same sentence costs more tokens. You'll measure this in the lab.

### 4. WordPiece

**WordPiece** (Schuster and Nakajima, 2012) is the algorithm behind BERT (Bidirectional Encoder Representations from Transformers) and its descendants. It differs from BPE in two ways:

- **Training criterion.** Instead of merging the most *frequent* pair, it merges the pair that most increases the likelihood of the training data. Hugging Face's description of this is a score of `count(ab) / (count(a) × count(b))`: a pair is preferred when its parts appear together much more often than their individual frequencies would predict. Pairs of very common parts are merged later than in BPE; rare but cohesive pairs earlier.
- **Encoding.** WordPiece does not replay merges. It splits each word greedily, **longest match first**, from the left: find the longest vocabulary entry that prefixes the word, emit it, and continue on the remainder. Pieces that continue a word carry a `##` prefix. If some remainder can't be matched at all, the *whole word* becomes `[UNK]`.

BERT's uncased vocabulary has 30,522 entries and runs on lowercased, accent-stripped text, so `"Unbelievably"` becomes `un ##bel ##ie ##va ##bly`. WordPiece is character-based, not byte-based, so unknown tokens are possible. That matters less for encoder models used for classification and embeddings (Day 72 and Day 76), which is where WordPiece mostly lives today.

### 5. SentencePiece and the Unigram language model

**SentencePiece** (Kudo and Richardson, 2018) is a *library*, not an algorithm. Its key ideas:

- It treats the input as a raw stream of Unicode characters, **including spaces**, which it replaces with the visible symbol `▁` (U+2581). So it needs no language-specific pre-tokenizer, which matters for languages like Japanese and Chinese that don't put spaces between words. Decoding is exact: replace `▁` with a space.
- It can train either BPE or the Unigram algorithm.
- It offers **byte fallback**: characters not in the vocabulary are encoded as raw UTF-8 byte tokens instead of `<unk>`. Llama 1 and Llama 2 used SentencePiece BPE with byte fallback and a 32,000-token vocabulary. (Llama 3 switched to a tiktoken-style byte-level BPE with 128,256 tokens.)

The **Unigram language model** tokenizer (Kudo, 2018) works in the *opposite* direction from BPE:

1. Start with a large candidate vocabulary (for example, all frequent substrings).
2. Fit a unigram language model: each token has a probability, and a segmentation's probability is the product of its tokens' probabilities.
3. For each token, estimate how much the corpus likelihood would drop if it were removed. Remove the 10–20% that matter least (single characters are always kept, so everything stays encodable).
4. Repeat until the vocabulary reaches the target size.

To encode, Unigram picks the *most probable segmentation* using the Viterbi algorithm (dynamic programming over all possible splits), not a fixed merge order. Because it's a probability model, it can also *sample* alternative segmentations during training (**subword regularization**), which makes models more robust to segmentation noise. T5 uses a SentencePiece Unigram vocabulary of 32,000 pieces (32,100 including T5's 100 extra sentinel tokens).

| | BPE | WordPiece | Unigram |
| --- | --- | --- | --- |
| Training direction | Bottom-up: merge pairs | Bottom-up: merge pairs | Top-down: prune a big vocabulary |
| Merge/prune criterion | Pair frequency | Likelihood gain (≈ normalised pair frequency) | Likelihood loss from removing a token |
| Encoding | Replay merges by rank | Greedy longest match, `##` continuations | Most probable segmentation (Viterbi) |
| Unknowns | None if byte-level | `[UNK]` for the whole word | `<unk>` unless byte fallback |
| Typical users | GPT-2/3/4/4o, Llama 3, Qwen, Mistral, SmolLM2 | BERT, DistilBERT, MiniLM | T5, ALBERT, XLNet, mT5 |

### 6. Special tokens and the tokenizer as an interface

Real tokenizers also reserve **special tokens**: strings that are never split and never produced by ordinary text, such as `<|endoftext|>` (GPT), `[CLS]`/`[SEP]`/`[PAD]` (BERT), or `<|im_start|>`/`<|im_end|>` (the chat markers used by SmolLM2 and Qwen). They mark document boundaries, padding and the roles in a conversation. On Day 71 you'll see how chat templates are built from them.

Hugging Face's `tokenizers` library structures a tokenizer as a pipeline: **normalizer** (Unicode normalisation such as NFKC, lowercasing) → **pre-tokenizer** (the regex split) → **model** (BPE, WordPiece or Unigram) → **post-processor** (adds special tokens such as `[CLS] … [SEP]`) → **decoder**. When two tokenizers disagree, one of those stages is the reason.

> **Security note.** Because special tokens control structure, letting user text be encoded *as* special tokens is an injection vector: a user who types `<|im_start|>system` could forge a system message. tiktoken refuses to encode special-token strings found in ordinary text unless you explicitly allow them. Your BPE implementation provides `encode_ordinary()` for exactly this case.

### 7. Why tokenization matters in production

- **Cost and latency are per token.** Hosted APIs bill per input and output token. Self-hosted generation time is roughly proportional to output tokens (Day 73). A tokenizer that needs 30% more tokens for your language or domain costs 30% more and is 30% slower.
- **Context windows are in tokens.** "128k context" means 128k tokens: roughly 500 KB of English, much less Japanese or minified JSON.
- **Tokenizer and model are inseparable.** A model's embedding table has exactly one row per token ID. Use the wrong tokenizer, even a different *version* of the right one, and every ID points to the wrong row. There's no error, just garbage. Version and ship the tokenizer files (`tokenizer.json`, `tokenizer_config.json`) with the weights; Hugging Face repositories do exactly that.
- **Quirks leak into behaviour.** Models are bad at counting letters partly because they never see letters, just tokens like `"straw" + "berry"`. Arithmetic depends on how digits are chunked. Some tokens that were frequent when the tokenizer was trained but rare in the model's training data were barely learned: the `" SolidGoldMagikarp"` token in the GPT-2/GPT-3 vocabulary famously made models behave erratically.
- **Vocabulary size is a real trade-off.** A bigger vocabulary means shorter sequences (cheaper attention, more text per context window) but a larger embedding table and output layer, and rarer tokens with fewer training examples each. The trend is upwards: GPT-2 had 50k, `cl100k_base` 100k, Llama 3 128k and `o200k_base` 200k, mostly to serve more languages and code efficiently.

> **In production.** When you evaluate a model for a new market or domain (say, Japanese support tickets or Terraform), measure *tokens per document* with that model's tokenizer before anything else. It directly scales your serving cost and effective context length, and it's a five-minute measurement.

## Build (55 min)

You'll write a byte-level BPE tokenizer from scratch, train it on the tiny Shakespeare corpus, test it, and compare it with production tokenizers. The reference solution is [`labs/week_13/bpe.py`](../../../labs/week_13/bpe.py), the lab script is [`labs/week_13/day_061_tokenization.py`](../../../labs/week_13/day_061_tokenization.py) and the tests are [`labs/week_13/test_bpe.py`](../../../labs/week_13/test_bpe.py). The corpus loader is [`labs/week_13/corpus.py`](../../../labs/week_13/corpus.py). To see the end state:

```bash
uv run python labs/week_13/day_061_tokenization.py
```

It takes about 30–40 seconds. The first run downloads the 1.1 MB corpus (cached under `~/.cache/ml-engineering-workshop/` and checked against a SHA-256 hash), three tiktoken vocabularies and three small tokenizer files from Hugging Face Hub.

### Step 1 — Look at the bytes (5 min)

In a notebook cell, encode a few strings as UTF-8:

```python
for s in ["hello", "héllo", "👋", "東京"]:
    b = s.encode("utf-8")
    print(f"{s!r:10} {len(s)} chars -> {len(b)} bytes: {list(b)}")
```

```text
'hello'    5 chars -> 5 bytes: [104, 101, 108, 108, 111]
'héllo'    5 chars -> 6 bytes: [104, 195, 169, 108, 108, 111]
'👋'        1 chars -> 4 bytes: [240, 159, 145, 139]
'東京'       2 chars -> 6 bytes: [230, 157, 177, 228, 186, 172]
```

**What just happened?** ASCII (American Standard Code for Information Interchange) characters are one byte each; `é` is two, each CJK (Chinese, Japanese, Korean) character three, the emoji four. These 0–255 values are your tokenizer's starting alphabet, so *any* string can be encoded.

### Step 2 — Write the training loop (15 min)

Create `bpe.py` in your `ml-lab` repository. You need three pieces.

**Pre-tokenization.** Use the third-party `regex` module (it supports the `\p{L}` letter and `\p{N}` number classes that Python's `re` lacks; it's already installed as a tiktoken dependency) with a GPT-4-style pattern:

```python
import regex
GPT4_SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*"""
    r"""|\s*[\r\n]|\s+(?!\S)|\s+"""
)
regex.findall(GPT4_SPLIT_PATTERN, "Hello world's 12345 pods!!")
# ['Hello', ' world', "'s", ' ', '123', '45', ' pods', '!!']
```

**Pair counting and merging.** Many chunks repeat (`" the"` appears thousands of times), so count each distinct chunk once and weight it by its frequency:

```python
def get_pair_counts(words: dict[tuple[int, ...], int]) -> Counter:
    counts = Counter()
    for word, freq in words.items():
        for pair in itertools.pairwise(word):
            counts[pair] += freq
    return counts

def merge_pair(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
```

**The training loop.** Starting from `vocab = {i: bytes([i]) for i in range(256)}`, repeatedly pick the most frequent pair, record `merges[pair] = new_id`, set `vocab[new_id] = vocab[a] + vocab[b]`, and apply the merge to every chunk. Break ties deterministically (the reference picks the smaller IDs), so two training runs on the same data always give the same tokenizer. Reproducibility matters here exactly as it did for models in Month 1.

### Step 3 — Encode and decode (10 min)

Encoding applies the *lowest-rank* merge available, repeatedly:

```python
def _encode_chunk(self, chunk: str) -> list[int]:
    ids = list(chunk.encode("utf-8"))
    while len(ids) >= 2:
        pair = min(itertools.pairwise(ids), key=lambda p: self.merges.get(p, float("inf")))
        if pair not in self.merges:
            break
        ids = merge_pair(ids, pair, self.merges[pair])
    return ids
```

Decoding concatenates bytes and decodes once at the end, never token by token (a token can be half a character):

```python
def decode(self, ids):
    return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
```

The reference adds a per-chunk cache (encoding all of Shakespeare takes under a second instead of minutes), special-token support, and `save`/`load` to JSON.

### Step 4 — Train on tiny Shakespeare (5 min)

Run the lab script, or train in a cell with `tok.train(text, vocab_size=512)`. You should see approximately:

```text
corpus: 1,115,394 characters, 1,115,394 bytes
trained 256 merges in 16.1s
first 10 merges: [' t', 'he', ' a', 'ou', ' s', ' m', 'in', ' w', 're', 'ha']
last 5 merges:  [' hat', ' if', 'ost', 'LO', 'ind']
longest tokens: [' shall', ' that', ' with', ' your', ' thou', ' have', ' this', ' will']
```

**What just happened?** The first merges are the most common English letter pairs, with the leading space attached (`" t"`, then `"he"`, later `" the"`). By merge 256 the tokenizer has whole common words such as `" shall"` and `" thou"`, and even `"LO"` (from all-caps speaker names like `GLOUCESTER` and `LORD`). Training is pure Python and slow (about 15 seconds for 256 merges; your timing will differ). Hugging Face's Rust implementation does the same job in well under a second, which is why you'd never train a real tokenizer this way.

### Step 5 — Prove the round trip and measure compression (5 min)

```text
shakespeare   2000 bytes -> 1000 tokens  (2.00 bytes/token)
english         77 bytes ->   41 tokens  (1.88 bytes/token)
python          65 bytes ->   47 tokens  (1.38 bytes/token)
japanese        33 bytes ->   33 tokens  (1.00 bytes/token)
pieces: ['To', ' be', ',', ' ', 'or', ' not', ' to', ' be']
whole corpus: 547,276 tokens, 2.04 bytes/token, round trip OK
```

**What just happened?** Every sample, including the emoji in the Python snippet and the Japanese sentence the tokenizer never saw, round-trips exactly. That's the byte-level guarantee. But efficiency depends on training data: Shakespeare compresses 2:1, modern English and code less, and Japanese not at all (one token per byte, because no merges involve those bytes). Note `' '` and `'or'` as separate tokens: with only 256 merges, `" or"` hasn't been learned yet.

Now run the tests:

```bash
uv run pytest labs/week_13/test_bpe.py -q
```

```text
............                                                             [100%]
12 passed
```

They check the `aaabdaaabac` example (the first merge is `aa`), round trips on unseen text, emoji and control bytes, that a learned token encodes to a single ID, that special tokens are never split, and that `save`/`load` reproduces the encoder exactly.

### Step 6 — Compare with tiktoken (8 min)

`tiktoken` is OpenAI's fast BPE encoder (encode/decode only; it doesn't ship a production trainer). It provides `gpt2` (50,257 tokens), `cl100k_base` (100,277; the GPT-3.5/GPT-4 generation) and `o200k_base` (200,019; GPT-4o and later):

```text
sample        ours(512)         gpt2  cl100k_base   o200k_base
shakespeare        1000          559          497          493
english              41           14           14           14
python               47           30           26           25
japanese             33           16           12            9
gpt2         vocab= 50,257  ' Kubernetes kubectl' -> [' Ku', 'ber', 'net', 'es', ' k', 'ub', 'ect', 'l']
cl100k_base  vocab=100,277  ' Kubernetes kubectl' -> [' Kubernetes', ' k', 'ubectl']
o200k_base   vocab=200,019  ' Kubernetes kubectl' -> [' Kubernetes', ' kub', 'ectl']
```

**What just happened?** Bigger vocabularies trained on broader data are far more efficient: Shakespeare goes from 1,000 tokens (ours) to about 500, roughly 4 characters per token, the usual rule of thumb for English. Code improves from GPT-2 to cl100k, partly because cl100k learned tokens for runs of spaces (indentation). Japanese costs 16 tokens in GPT-2 but 9 in o200k: a 44% saving for Japanese users. And `Kubernetes` became a single token once the training data contained enough of it.

### Step 7 — BPE vs WordPiece vs Unigram in Hugging Face (7 min)

The script loads three pretrained tokenizers with `AutoTokenizer` and inspects which algorithm each uses (`hf.backend_tokenizer.model`):

```text
HuggingFaceTB/SmolLM2-135M-Instruct    BPE       vocab=49,152 ['Un', 'belie', 'v', 'ably', ',', 'Ġk', 'ub', 'ect', 'l', 'Ġroll', 'out', 'Ġundo', 'Ġfixed', 'Ġit', '.']
google-bert/bert-base-uncased          WordPiece vocab=30,522 ['un', '##bel', '##ie', '##va', '##bly', ',', 'ku', '##be', '##ct', '##l', 'roll', '##out', 'undo', 'fixed', 'it', '.']
google-t5/t5-small                     Unigram   vocab=32,100 ['▁Un', 'be', 'lie', 'v', 'ably', ',', '▁', 'ku', 'be', 'c', 't', 'l', '▁roll', 'out', '▁und', 'o', '▁fixed', '▁it', '.']
```

Read the three conventions: GPT-2-style byte-level BPE marks a *leading space* with `Ġ`; WordPiece marks a *continuation* with `##` (and lowercases); SentencePiece marks a *word start* with `▁`. Then the script trains all three algorithms on Shakespeare with a 1,000-token vocabulary using the Rust `tokenizers` library:

```text
BPE       trained in 0.64s  corpus tokens=462,759  ['Where', 'fore', 'Ġart', 'Ġthou', 'ĠRome', 'o', '?', 'ĠD', 'ep', 'l', 'oy', 'Ġthe', 'Ġcan', 'ar', 'y', '.']
WordPiece trained in 0.30s  corpus tokens=401,308  ['Where', '##fore', 'art', 'thou', 'Romeo', '?', 'D', '##ep', '##l', '##oy', 'the', 'can', '##ar', '##y', '.']
Unigram   trained in 3.76s  corpus tokens=385,594  ['▁', 'Where', 'fore', '▁art', '▁thou', '▁Rome', 'o', '?', '▁', 'D', 'e', 'p', 'l', 'o', 'y', '▁the', '▁can', 'ar', 'y', '.']
```

**What just happened?** Same data, same vocabulary size, three different segmentations. Don't compare the token counts naively: the WordPiece setup uses a whitespace pre-tokenizer that *drops* spaces (they're implied between words), so it emits fewer tokens but can't reproduce the exact original spacing. The BPE and Unigram counts include whitespace. The Rust trainers are roughly 4–50× faster than our Python one.

## Reflect (15 min)

### Check your understanding

1. Why does byte-level BPE never need an unknown token, while a character-level WordPiece vocabulary can?
2. Your BPE has learned, in order, the merges `(t, h)`, `(h, e)`, `(th, e)`. How does it encode `"the"`? Would the result change if `(h, e)` had been learned first?
3. A tokenizer splits `"東京の天気"` into 15 tokens for one model and 6 for another. Give two operational consequences for a Japanese customer-support deployment.
4. What does `##` mean in BERT's output, and what does `▁` mean in T5's?
5. A teammate retrains the tokenizer on new data "to support more languages" but keeps the existing model weights. What happens, and why?
6. Unigram encodes by choosing the most probable segmentation. Why is that more flexible than replaying BPE merges?

<details>
<summary>Answers</summary>

1. Its base vocabulary is all 256 byte values, and every string is a sequence of bytes, so the worst case is one token per byte. A character-level vocabulary only contains characters seen in training; a word containing anything else can't be matched and becomes `[UNK]`.
2. Bytes `t h e`. The lowest-rank available merge is `(t, h)` → `th e`, then `(th, e)` → `the`: one token. If `(h, e)` had rank 0 instead, it would apply first: `t he`, and since there's no `(t, he)` merge, the result is two tokens. Merge *order* matters, not just the set of merges.
3. Any two of: 2.5× the per-token API cost; 2.5× the generation time for the same answer length; 2.5× less text fits in the context window (fewer retrieved documents in RAG); a shorter effective maximum answer length.
4. `##` marks a WordPiece token that continues the previous token inside the same word. `▁` marks a SentencePiece token that starts a new word (it stands for the space before it).
5. Token IDs now mean different strings, so every ID indexes the wrong embedding row. The model silently produces nonsense. A tokenizer change means retraining (or at least extending and fine-tuning) the embedding and output layers.
6. BPE's segmentation is fixed by the merge order, even when a different split would be more meaningful. Unigram scores *every* possible segmentation and picks the best, and it can sample alternatives (subword regularization) to make the model robust to segmentation variation.

</details>

### Journal prompt

Pick a text format from your day job (Terraform, Kubernetes YAML, PowerShell, Azure Resource Manager templates, log lines). Tokenize a realistic 2 KB sample with `cl100k_base` and `o200k_base`. Which tokens surprised you? If you were serving a model to read these files all day, what would the token count mean for your cost model?

### Study with NotebookLM

Create a **Week 13** notebook. Add: this session file; Sennrich et al., [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909); Kudo and Richardson, [SentencePiece](https://arxiv.org/abs/1808.06226); the Hugging Face LLM Course [tokenizers chapter](https://huggingface.co/learn/llm-course/chapter6/1).

Prompts:

- "Walk me through BPE training and encoding on the string 'low lower lowest newest widest', then quiz me on what changes if the merge order changes."
- "Compare BPE, WordPiece and Unigram in a table: training direction, criterion, encoding, unknown handling, and models that use each. Then ask me three questions about it."
- "Explain byte fallback in SentencePiece, and why GPT-2's byte-level BPE doesn't need it."

## Stretch goals (optional)

1. **Speed it up.** Profile `train()`. Implement incremental pair-count updates (only chunks containing the merged pair change) and measure the speedup for 1,000 merges.
2. **Reproduce GPT-2's encoder.** tiktoken's `gpt2` encoding exposes its token ranks and split pattern through private attributes (`enc._mergeable_ranks`, `enc._pat_str`; fine for learning, never for production). Recover the merges from the ranks (Karpathy's minbpe shows how) and check that your encoder produces the same IDs as tiktoken on a paragraph of English.
3. **Digits.** Modify the pre-tokenization pattern to split numbers into single digits (as Llama 1 did) and compare tokens per document on a CSV (comma-separated values) file of numbers.

## Further reading

- Sennrich, Haddow and Birch, [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) (2016): BPE for language.
- Kudo, [Subword Regularization](https://arxiv.org/abs/1804.10959) (2018): the Unigram language model tokenizer.
- Kudo and Richardson, [SentencePiece: A simple and language independent subword tokenizer](https://arxiv.org/abs/1808.06226) (2018).
- Hugging Face LLM Course, [Chapter 6: The Tokenizers library](https://huggingface.co/learn/llm-course/chapter6/1), with step-by-step BPE, WordPiece and Unigram walkthroughs.
- Andrej Karpathy, [minbpe](https://github.com/karpathy/minbpe): a minimal, readable BPE implementation and exercise.
- OpenAI, [tiktoken](https://github.com/openai/tiktoken).

## New terms

tokenizer, token ID, vocabulary, out-of-vocabulary (OOV), subword, byte-pair encoding (BPE), merge (BPE), merge rank, pre-tokenization, byte-level BPE, UTF-8, WordPiece, SentencePiece, Unigram language model (tokenizer), byte fallback, subword regularization, special tokens, normalizer, bytes per token
