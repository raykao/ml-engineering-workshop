import math

import numpy as np
import pytest
import torch

from labs.week_18.merging import dare, distillation_loss, linear_merge, slerp, ties_merge, trim
from labs.week_18.preference import bradley_terry_loss, dpo_loss, mine_pairs


def test_dpo_loss_is_log2_at_start_and_falls_as_margin_grows():
    lp = torch.tensor([-2.0, -5.0])
    loss0, rc, rr = dpo_loss(lp[:1], lp[1:], lp[:1], lp[1:], beta=0.1)
    assert loss0.item() == pytest.approx(math.log(2))
    assert rc.item() == rr.item() == 0.0
    loss1, rc, rr = dpo_loss(lp[:1] + 3, lp[1:] - 3, lp[:1], lp[1:], beta=0.1)
    assert loss1 < loss0
    assert (rc - rr).item() == pytest.approx(0.6)
    # Same formula as a Bradley-Terry loss on the implicit rewards.
    assert loss1.item() == pytest.approx(bradley_terry_loss(rc, rr).item())


def test_dpo_gradient_raises_chosen_and_lowers_rejected():
    chosen = torch.tensor([-2.0], requires_grad=True)
    rejected = torch.tensor([-2.0], requires_grad=True)
    loss, _, _ = dpo_loss(chosen, rejected, torch.tensor([-2.0]), torch.tensor([-2.0]))
    loss.backward()
    assert chosen.grad.item() < 0 < rejected.grad.item()


def test_mine_pairs_rejects_the_best_wrong_label():
    rows = [{"title": "t", "body": "b", "label": "bug", "issue_id": i} for i in range(2)]
    probs = np.array([[0.1, 0.6, 0.2, 0.1],    # wrong: predicted feature
                      [0.5, 0.1, 0.1, 0.3]])   # right: runner-up is question
    pairs = mine_pairs(rows, probs, labels=["bug", "feature", "docs", "question"])
    assert [c[0]["content"] for c in pairs.chosen] == ["bug", "bug"]
    assert [r[0]["content"] for r in pairs.rejected] == ["feature", "question"]
    assert pairs.model_was_wrong.tolist() == [True, False]
    assert pairs.margin.tolist() == pytest.approx([-0.5, 0.2])
    assert pairs.prompt[0][-1]["role"] == "user"


def test_slerp_endpoints_and_norm():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(8, 4, generator=g), torch.randn(8, 4, generator=g)
    b = b / b.norm() * a.norm()
    assert torch.allclose(slerp(a, b, 0.0), a, atol=1e-6)
    assert torch.allclose(slerp(a, b, 1.0), b, atol=1e-6)
    mid = slerp(a, b, 0.5)
    assert mid.norm().item() == pytest.approx(a.norm().item(), rel=1e-5)   # arc, not chord
    assert (0.5 * (a + b)).norm() < mid.norm()


def test_trim_keeps_top_fraction():
    tv = torch.tensor([0.1, -5.0, 0.3, 2.0, -0.2])
    assert trim(tv, 0.4).tolist() == [0.0, -5.0, 0.0, 2.0, 0.0]


def test_ties_resolves_sign_conflicts():
    t1 = torch.tensor([1.0, 3.0, -1.0])
    t2 = torch.tensor([1.0, -1.0, -3.0])
    t3 = torch.tensor([1.0, 2.0, 0.0])
    merged = ties_merge([t1, t2, t3], density=1.0)
    # Position 1: signs +,-,+ with total mass +4 -> keep +3 and +2 only, average = 2.5.
    assert merged.tolist() == [1.0, 2.5, -2.0]
    assert torch.equal(ties_merge([t1], density=1.0), t1)
    assert torch.equal(linear_merge([t1, t2], [0.5, 0.5]), (t1 + t2) / 2)


def test_dare_is_unbiased_and_sparse():
    tv = torch.linspace(-1, 1, 1000)
    g = torch.Generator().manual_seed(0)
    dropped = dare(tv, 0.9, g)
    assert (dropped == 0).float().mean().item() == pytest.approx(0.9, abs=0.03)
    mean = torch.stack([dare(tv, 0.9, g) for _ in range(2000)]).mean(0)
    assert torch.allclose(mean, tv, atol=0.25)
    assert mean.sum().item() == pytest.approx(tv.sum().item(), abs=1.0)


def test_distillation_loss_zero_when_student_matches_teacher():
    logits = torch.tensor([[2.0, 0.5, -1.0, 0.0]])
    assert distillation_loss(logits, logits, alpha=1.0).item() == pytest.approx(0.0, abs=1e-7)
    worse = torch.tensor([[0.0, 2.0, 0.0, 0.0]])
    assert distillation_loss(worse, logits, alpha=1.0) > 0
    hard = distillation_loss(worse, logits, labels=torch.tensor([0]), alpha=0.0)
    assert hard.item() == pytest.approx(torch.nn.functional.cross_entropy(worse, torch.tensor([0])).item())
