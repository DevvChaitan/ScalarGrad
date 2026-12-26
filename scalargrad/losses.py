"""Loss functions built on top of ScalarGrad."""

from __future__ import annotations

from typing import Sequence

from scalargrad.engine import Scalar


def _validate_pair(preds: Sequence[Scalar], targets: Sequence[float | int]) -> int:
    if len(preds) == 0:
        raise ValueError("preds and targets must be non-empty.")
    if len(preds) != len(targets):
        raise ValueError(
            f"Length mismatch: got {len(preds)} predictions and {len(targets)} targets."
        )
    return len(preds)


def _clamp_prob(p: Scalar, eps: float) -> Scalar:
    """Clamp probability Scalar to [eps, 1 - eps] while preserving the autograd graph inside bounds."""
    if p.data < eps:
        return Scalar(eps)
    if p.data > 1.0 - eps:
        return Scalar(1.0 - eps)
    return p


def mse_loss(preds: Sequence[Scalar], targets: Sequence[float | int]) -> Scalar:
    """Mean Squared Error loss: (1/N) * sum((y_hat - y)^2)."""
    n = _validate_pair(preds, targets)
    total = Scalar(0.0)
    for y_hat, y in zip(preds, targets):
        diff = y_hat - float(y)
        total = total + diff * diff
    return total / n


def hinge_loss(preds: Sequence[Scalar], targets: Sequence[float | int]) -> Scalar:
    """SVM Max-Margin (hinge) loss for targets in {-1, +1}: (1/N) * sum(max(0, 1 - y * s))."""
    n = _validate_pair(preds, targets)
    total = Scalar(0.0)
    for score, y in zip(preds, targets):
        if y not in (-1, 1, -1.0, 1.0):
            raise ValueError(f"hinge_loss expects targets in {{-1, +1}}, got {y!r}.")
        margin = 1.0 - float(y) * score
        total = total + margin.relu()
    return total / n


def bce_loss(
    probs: Sequence[Scalar],
    targets: Sequence[float | int],
    eps: float = 1e-7,
) -> Scalar:
    """Binary Cross-Entropy (Log-Loss) on probabilities p in [0, 1] and targets y in {0, 1}.
    """
    if not (0.0 < eps < 0.5):
        raise ValueError(f"eps must be in (0, 0.5), got {eps}.")
    n = _validate_pair(probs, targets)

    total = Scalar(0.0)
    for p, y in zip(probs, targets):
        yf = float(y)
        if not (0.0 <= yf <= 1.0):
            raise ValueError(f"bce_loss expects targets in [0, 1], got {y!r}.")
        pc = _clamp_prob(p, eps)
        # Only evaluate the active log branch when y is exact 0 or 1 to avoid unnecessary ops,
        # while still handling soft targets in (0, 1) cleanly.
        term = -(yf * pc.log() + (1.0 - yf) * (1.0 - pc).log())
        total = total + term
    return total / n


def bce_with_logits(
    logits: Sequence[Scalar],
    targets: Sequence[float | int],
    eps: float = 1e-7,
) -> Scalar:
    """Binary Cross-Entropy from raw linear logits (applies sigmoid once internally).
    """
    probs = [z.sigmoid() for z in logits]
    return bce_loss(probs, targets, eps=eps)
