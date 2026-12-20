import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from labs.week_13.attention import causal_mask, scaled_dot_product_attention
from labs.week_13.transformer import (
    Block,
    MultiHeadAttention,
    SwiGLU,
    apply_rope,
    rope_cos_sin,
    sinusoidal_positions,
)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def test_causal_mask_is_lower_triangular_and_shifts_for_cached_queries():
    assert torch.equal(causal_mask(3).int(), torch.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1]]))
    # Two new queries at positions 3 and 4 of a 5-token sequence see keys 0..3 and 0..4.
    assert causal_mask(2, 5).int().tolist() == [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]


@pytest.mark.parametrize("causal", [True, False])
def test_matches_torch_sdpa(causal):
    q, k, v = (torch.randn(2, 3, 7, 16) for _ in range(3))
    ours, weights = scaled_dot_product_attention(q, k, v, causal=causal)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    assert torch.allclose(ours, ref, atol=1e-5)
    assert torch.allclose(weights.sum(-1), torch.ones(2, 3, 7))


def test_explicit_mask_with_more_keys_than_queries_matches_torch():
    q, k, v = torch.randn(1, 2, 3, 8), torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8)
    mask = causal_mask(3, 5)
    ours, _ = scaled_dot_product_attention(q, k, v, mask=mask)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.allclose(ours, ref, atol=1e-5)


def test_future_tokens_do_not_affect_past_outputs():
    x = torch.randn(1, 8, 32)
    mha = MultiHeadAttention(32, 4)
    x2 = x.clone()
    x2[:, 5] += 10
    y1, y2 = mha(x), mha(x2)
    assert torch.allclose(y1[:, :5], y2[:, :5], atol=1e-6)
    assert not torch.allclose(y1[:, 5:], y2[:, 5:])


def test_multi_head_attention_matches_pytorch_module():
    ours, ref = MultiHeadAttention(32, 4), nn.MultiheadAttention(32, 4, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(ours.qkv.weight)
        ref.in_proj_bias.copy_(ours.qkv.bias)
        ref.out_proj.weight.copy_(ours.proj.weight)
        ref.out_proj.bias.copy_(ours.proj.bias)
    x = torch.randn(2, 9, 32)
    blocked = torch.triu(torch.ones(9, 9, dtype=torch.bool), 1)
    expected, _ = ref(x, x, x, attn_mask=blocked, need_weights=False)
    assert torch.allclose(ours(x), expected, atol=1e-5)


@pytest.mark.parametrize("pre_norm", [True, False])
@pytest.mark.parametrize("rope,swiglu", [(False, False), (True, True)])
def test_block_preserves_shape_and_backpropagates(pre_norm, rope, swiglu):
    block = Block(48, 6, pre_norm=pre_norm, rope=rope, swiglu=swiglu)
    x = torch.randn(2, 5, 48, requires_grad=True)
    y = block(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_swiglu_hidden_size_keeps_parameter_count_close_to_gelu_mlp():
    d = 96
    swiglu = sum(p.numel() for p in SwiGLU(d).parameters())
    assert abs(swiglu - 8 * d * d) / (8 * d * d) < 0.01


def test_sinusoidal_positions_shape_range_and_relative_shift():
    pe = sinusoidal_positions(50, 16)
    assert pe.shape == (50, 16) and pe.abs().max() <= 1
    assert torch.allclose(pe[0, 1::2], torch.ones(8))  # cos(0) = 1
    # The dot product between positions depends only on their distance.
    assert math.isclose(float(pe[10] @ pe[13]), float(pe[30] @ pe[33]), rel_tol=1e-4)


def test_rope_scores_depend_only_on_relative_position():
    head_dim = 32
    cos, sin = rope_cos_sin(256, head_dim)
    q, k = torch.randn(head_dim), torch.randn(head_dim)

    def score(m, n):
        return float(apply_rope(q, cos[m], sin[m]) @ apply_rope(k, cos[n], sin[n]))

    assert math.isclose(score(7, 3), score(200, 196), rel_tol=1e-4, abs_tol=1e-5)
    assert not math.isclose(score(7, 3), score(7, 5), rel_tol=1e-3)


def test_rope_preserves_norm_and_is_identity_at_position_zero():
    cos, sin = rope_cos_sin(10, 16)
    x = torch.randn(10, 16)
    rotated = apply_rope(x, cos, sin)
    assert torch.allclose(rotated.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    assert torch.allclose(rotated[0], x[0])


def test_rope_offset_matches_slice_of_longer_table():
    cos_full, sin_full = rope_cos_sin(20, 8)
    cos_off, sin_off = rope_cos_sin(5, 8, offset=15)
    assert torch.allclose(cos_full[15:], cos_off) and torch.allclose(sin_full[15:], sin_off)
