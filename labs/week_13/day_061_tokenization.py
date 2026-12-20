# %% [markdown]
# # Day 61 — Tokenization: build a byte-level BPE tokenizer
#
# Reference solution for the Day 61 lab:
#
#     uv run python labs/week_13/day_061_tokenization.py
#
# 1. Look at text as UTF-8 bytes.
# 2. Train our own byte-level BPE tokenizer (``bpe.py``) on tiny Shakespeare.
# 3. Round-trip and compression checks.
# 4. Compare with tiktoken (gpt2, cl100k_base, o200k_base) and Hugging Face tokenizers.
# 5. Train BPE, WordPiece and Unigram with Hugging Face ``tokenizers`` on the same text.
#
# Takes about 40 seconds (most of it is our pure-Python BPE training). The first run downloads
# the corpus (~1 MB), three tiktoken vocabularies and three small tokenizer files.

# %%
import time
from pathlib import Path

import tiktoken
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import AutoTokenizer

from labs.week_13.bpe import ByteBPETokenizer, bytes_per_token
from labs.week_13.corpus import load_tiny_shakespeare

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# %% [markdown]
# ## Step 1 — Text is bytes

# %%
for s in ["hello", "héllo", "👋", "東京"]:
    b = s.encode("utf-8")
    print(f"{s!r:10} {len(s)} chars -> {len(b)} bytes: {list(b)}")

# %% [markdown]
# ## Step 2 — Train our BPE tokenizer (vocabulary 512 = 256 bytes + 256 merges)

# %%
text = load_tiny_shakespeare()
print(f"corpus: {len(text):,} characters, {len(text.encode('utf-8')):,} bytes")
tok = ByteBPETokenizer()
start = time.perf_counter()
history = tok.train(text, vocab_size=512)
print(f"trained {len(tok.merges)} merges in {time.perf_counter() - start:.1f}s")
print("first 10 merges:", [b.decode() for b, _ in history[:10]])
print("last 5 merges: ", [b.decode() for b, _ in history[-5:]])
longest = sorted(tok.vocab.values(), key=len, reverse=True)[:8]
print("longest tokens:", [t.decode("utf-8", "replace") for t in longest])
tok.save(OUT / "bpe_shakespeare_512.json")

# %% [markdown]
# ## Step 3 — Round trip and compression

# %%
samples = {
    "shakespeare": text[:2000],
    "english": "The deployment rolled back because the readiness probe failed twice in a row.",
    "python": "def add(a: int, b: int) -> int:\n    return a + b  # 🚀 ship it\n",
    "japanese": "東京の天気は晴れです。",
}
for name, s in samples.items():
    ids = tok.encode(s)
    assert tok.decode(ids) == s, name
    print(f"{name:12} {len(s.encode()):5d} bytes -> {len(ids):4d} tokens  "
          f"({bytes_per_token(s, ids):.2f} bytes/token)")
print("pieces:", tok.token_strings(tok.encode("To be, or not to be")))

ids = tok.encode(text)
assert tok.decode(ids) == text
print(f"whole corpus: {len(ids):,} tokens, {bytes_per_token(text, ids):.2f} bytes/token, "
      "round trip OK")

# %% [markdown]
# ## Step 4 — Production tokenizers: tiktoken

# %%
encodings = {name: tiktoken.get_encoding(name) for name in ["gpt2", "cl100k_base", "o200k_base"]}
print(f"{'sample':12} {'ours(512)':>10}" + "".join(f"{n:>13}" for n in encodings))
for name, s in samples.items():
    row = f"{name:12} {len(tok.encode(s)):10d}"
    row += "".join(f"{len(e.encode(s)):13d}" for e in encodings.values())
    print(row)
for n, e in encodings.items():
    pieces = [e.decode([i]) for i in e.encode(" Kubernetes kubectl")]
    print(f"{n:12} vocab={e.n_vocab:7,}  ' Kubernetes kubectl' -> {pieces}")

# %% [markdown]
# ## Step 5 — Hugging Face tokenizers: BPE vs WordPiece vs SentencePiece Unigram

# %%
sentence = "Unbelievably, kubectl rollout undo fixed it."
for repo in ["HuggingFaceTB/SmolLM2-135M-Instruct", "google-bert/bert-base-uncased",
             "google-t5/t5-small"]:
    hf = AutoTokenizer.from_pretrained(repo)
    algo = type(hf.backend_tokenizer.model).__name__
    print(f"{repo:38} {algo:9} vocab={len(hf):6,} {hf.tokenize(sentence)}")

# %% [markdown]
# Train all three algorithms on the same corpus with the Rust ``tokenizers`` library.

# %%
def train_hf(kind: str, vocab_size: int = 1000) -> Tokenizer:
    if kind == "BPE":
        t = Tokenizer(models.BPE())
        t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        trainer = trainers.BpeTrainer(vocab_size=vocab_size,
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    elif kind == "WordPiece":
        t = Tokenizer(models.WordPiece(unk_token="[UNK]"))
        t.pre_tokenizer = pre_tokenizers.Whitespace()
        trainer = trainers.WordPieceTrainer(vocab_size=vocab_size, special_tokens=["[UNK]"])
    else:
        t = Tokenizer(models.Unigram())
        t.pre_tokenizer = pre_tokenizers.Metaspace()
        trainer = trainers.UnigramTrainer(vocab_size=vocab_size, unk_token="<unk>",
                                          special_tokens=["<unk>"])
    t.train_from_iterator([text], trainer=trainer)
    return t


line = "Wherefore art thou Romeo? Deploy the canary."
for kind in ["BPE", "WordPiece", "Unigram"]:
    start = time.perf_counter()
    t = train_hf(kind)
    elapsed = time.perf_counter() - start
    n = len(t.encode(text).ids)
    print(f"{kind:9} trained in {elapsed:.2f}s  corpus tokens={n:,}  {t.encode(line).tokens}")
