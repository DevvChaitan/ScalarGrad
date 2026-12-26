"""Unit tests for ScalarGrad loss functions verified against PyTorch and gradcheck."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from scalargrad import Scalar, bce_loss, bce_with_logits, gradcheck, hinge_loss, mse_loss


def test_mse_loss_matches_pytorch() -> None:
    pred_vals = [0.4, -1.2, 2.3, 0.9]
    target_vals = [1.0, -0.5, 2.0, 0.0]

    sg_preds = [Scalar(v) for v in pred_vals]
    sg_loss = mse_loss(sg_preds, target_vals)
    sg_loss.backward()

    pt_preds = torch.tensor(pred_vals, dtype=torch.float64, requires_grad=True)
    pt_targets = torch.tensor(target_vals, dtype=torch.float64)
    pt_loss = F.mse_loss(pt_preds, pt_targets)
    pt_loss.backward()

    assert sg_loss.data == pytest.approx(pt_loss.item(), rel=1e-12, abs=1e-12)
    for s, g in zip(sg_preds, pt_preds.grad.tolist()):
        assert s.grad == pytest.approx(g, rel=1e-10, abs=1e-10)


def test_hinge_loss_matches_pytorch_and_zero_grad_outside_margin() -> None:
    # Score 5.0 with y=+1 is strictly beyond margin -> exact 0.0 gradient
    score_vals = [5.0, 0.4, -0.6, -2.5]
    target_vals = [1, 1, -1, -1]

    sg_scores = [Scalar(v) for v in score_vals]
    sg_loss = hinge_loss(sg_scores, target_vals)
    sg_loss.backward()

    pt_scores = torch.tensor(score_vals, dtype=torch.float64, requires_grad=True)
    pt_targets = torch.tensor(target_vals, dtype=torch.float64)
    pt_loss = torch.relu(1.0 - pt_targets * pt_scores).mean()
    pt_loss.backward()

    assert sg_loss.data == pytest.approx(pt_loss.item(), rel=1e-12, abs=1e-12)
    assert sg_scores[0].grad == 0.0  # confident correct prediction
    assert sg_scores[3].grad == 0.0  # confident correct prediction (-1 * -2.5 = 2.5 > 1)
    for s, g in zip(sg_scores, pt_scores.grad.tolist()):
        assert s.grad == pytest.approx(g, rel=1e-10, abs=1e-10)


def test_bce_loss_matches_pytorch_and_gradcheck() -> None:
    prob_vals = [0.85, 0.12, 0.63, 0.27]
    target_vals = [1, 0, 1, 0]

    sg_probs = [Scalar(v) for v in prob_vals]
    sg_loss = bce_loss(sg_probs, target_vals)
    sg_loss.backward()

    pt_probs = torch.tensor(prob_vals, dtype=torch.float64, requires_grad=True)
    pt_targets = torch.tensor(target_vals, dtype=torch.float64)
    pt_loss = F.binary_cross_entropy(pt_probs, pt_targets)
    pt_loss.backward()

    assert sg_loss.data == pytest.approx(pt_loss.item(), rel=1e-12, abs=1e-12)
    for s, g in zip(sg_probs, pt_probs.grad.tolist()):
        assert s.grad == pytest.approx(g, rel=1e-10, abs=1e-10)

    # Also verify with our own centered finite-difference gradcheck
    passed, max_err = gradcheck(lambda *ps: bce_loss(list(ps), target_vals), prob_vals)
    assert passed and max_err < 1e-6


def test_bce_with_logits_matches_pytorch() -> None:
    logit_vals = [1.8, -2.1, 0.35, -0.9]
    target_vals = [1, 0, 1, 0]

    sg_logits = [Scalar(v) for v in logit_vals]
    sg_loss = bce_with_logits(sg_logits, target_vals)
    sg_loss.backward()

    pt_logits = torch.tensor(logit_vals, dtype=torch.float64, requires_grad=True)
    pt_targets = torch.tensor(target_vals, dtype=torch.float64)
    pt_loss = F.binary_cross_entropy_with_logits(pt_logits, pt_targets)
    pt_loss.backward()

    assert sg_loss.data == pytest.approx(pt_loss.item(), rel=1e-10, abs=1e-10)
    for s, g in zip(sg_logits, pt_logits.grad.tolist()):
        assert s.grad == pytest.approx(g, rel=1e-9, abs=1e-9)


def test_bce_stability_at_saturated_probabilities_and_validation() -> None:
    # Saturated probabilities 0.0 and 1.0 must NOT crash with log(0) ValueError
    p_one = Scalar(1.0)
    p_zero = Scalar(0.0)
    loss = bce_loss([p_one, p_zero], [0, 1], eps=1e-7)
    loss.backward()
    assert math.isfinite(loss.data)
    assert loss.data == pytest.approx(-math.log(1e-7), rel=1e-6)

    # Validation guards
    with pytest.raises(ValueError):
        mse_loss([], [])
    with pytest.raises(ValueError):
        mse_loss([Scalar(1.0)], [1.0, 2.0])
    with pytest.raises(ValueError):
        hinge_loss([Scalar(0.5)], [0])  # hinge expects {-1, +1}
    with pytest.raises(ValueError):
        bce_loss([Scalar(0.5)], [-1])  # bce expects [0, 1]
