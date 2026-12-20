import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from labs.week_24 import triage

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.mark.parametrize(
    ("text", "label"),
    [("bug", "bug"), (" Docs.\n", "docs"), ("FEATURE", "feature"), ("question", "question"),
     ("bug fix", None), ("The issue is a bug", None), ("", None)],
)  # fmt: skip
def test_parse_label_is_exact(text, label):
    assert triage.parse_label(text) == label


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(MODEL_ID)


def test_encode_example_scores_only_the_answer(tok):
    row = {"title": "App crashes", "body": "It crashes on start.", "label": "bug"}
    ids, labels = triage.encode_example(tok, row)
    assert len(ids) == len(labels)
    scored = [t for t in labels if t != -100]
    assert tok.decode(scored) == "bug<|im_end|>"
    assert labels[: -len(scored)] == [-100] * (len(ids) - len(scored))
    assert tok.decode(ids[: -len(scored)]).endswith("<|im_start|>assistant\n")


def test_labels_are_single_tokens(tok):
    assert len(set(triage.label_token_ids(tok))) == 4


def test_collate_pads_right_and_masks():
    ids, mask, labels = triage.collate([([1, 2, 3], [-100, 2, 3]), ([4], [4])], pad_id=0)
    assert ids.tolist() == [[1, 2, 3], [4, 0, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 0, 0]]
    assert labels.tolist() == [[-100, 2, 3], [4, -100, -100]]


def test_answer_only_loss_matches_hf_loss():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2)  # fmt: skip
    model = LlamaForCausalLM(cfg).eval()
    batch = [
        (list(range(5, 15)), [-100] * 8 + [13, 14]),
        (list(range(20, 26)), [-100] * 4 + [24, 25]),
    ]
    ids, mask, labels = triage.collate(batch, pad_id=0)
    with torch.no_grad():
        ours = triage.answer_only_loss(model, ids, mask, labels)
        ref = model(input_ids=ids, attention_mask=mask, labels=labels).loss
    assert ours.item() == pytest.approx(ref.item(), rel=1e-5)
