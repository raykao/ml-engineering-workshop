import pytest

from labs.week_13.bpe import ByteBPETokenizer, bytes_per_token, get_pair_counts, merge_pair


def test_merge_pair_replaces_non_overlapping_occurrences():
    assert merge_pair([1, 2, 2, 2, 3, 1, 2], (1, 2), 99) == [99, 2, 2, 3, 99]
    assert merge_pair([2, 2, 2], (2, 2), 7) == [7, 2]


def test_pair_counts_are_weighted_by_chunk_frequency():
    counts = get_pair_counts({(1, 2, 3): 5, (1, 2): 2})
    assert counts[(1, 2)] == 7 and counts[(2, 3)] == 5


def test_training_learns_most_frequent_pair_first():
    tok = ByteBPETokenizer()
    history = tok.train("aaabdaaabac", vocab_size=259)
    # The classic example: "aa" occurs 4 times, more than any other pair.
    assert history[0][0] == b"aa"
    assert tok.vocab_size == 259
    assert len(tok.encode("aaabdaaabac")) < len("aaabdaaabac")


@pytest.fixture(scope="module")
def trained() -> ByteBPETokenizer:
    tok = ByteBPETokenizer()
    tok.train("the cat sat on the mat. the cat ate the rat. " * 20, vocab_size=300)
    return tok


@pytest.mark.parametrize(
    "text",
    ["the cat", "", "héllo wörld 👋 東京", "def f(x):\n\treturn x**2  # ok\n", "\x00\xff weird"],
)
def test_round_trip_on_seen_and_unseen_text(trained, text):
    assert trained.decode(trained.encode(text)) == text


def test_learned_token_encodes_to_single_id(trained):
    token_id = max(trained.vocab, key=lambda i: len(trained.vocab[i]))
    piece = trained.vocab[token_id].decode("utf-8")
    assert trained.encode(piece) == [token_id]


def test_compression_on_training_text(trained):
    text = "the cat sat on the mat."
    assert bytes_per_token(text, trained.encode(text)) > 2.0


def test_special_tokens_are_never_split(trained):
    trained.add_special_tokens(["<|endoftext|>"])
    ids = trained.encode("the cat<|endoftext|>the mat")
    eot = trained.special_tokens["<|endoftext|>"]
    assert ids.count(eot) == 1
    assert trained.decode(ids) == "the cat<|endoftext|>the mat"
    assert eot not in trained.encode_ordinary("<|endoftext|>")


def test_save_load_round_trip(trained, out_dir):
    path = out_dir / "tok.json"
    trained.save(path)
    loaded = ByteBPETokenizer.load(path)
    text = "the rat sat on the cat 🐈"
    assert loaded.encode(text) == trained.encode(text)
    assert loaded.merges == trained.merges
