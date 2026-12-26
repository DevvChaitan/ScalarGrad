"""Optimizers for updating ScalarGrad model parameters."""

from __future__ import annotations

from typing import Iterable

from scalargrad.engine import Scalar


class SGD:
    """Stochastic Gradient Descent with optional Momentum and L2 weight decay."""

    def __init__(
        self,
        params: Iterable[Scalar],
        lr: float = 0.05,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"Learning rate lr must be > 0, got {lr}.")
        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"momentum must be in [0.0, 1.0), got {momentum}.")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0.0, got {weight_decay}.")

        self.params: list[Scalar] = list(params)
        self.lr: float = float(lr)
        self.momentum: float = float(momentum)
        self.weight_decay: float = float(weight_decay)
        self._velocities: list[float] = [0.0] * len(self.params)

    def step(self) -> None:
        """Apply one in-place parameter update without adding nodes to the autograd DAG."""
        for idx, p in enumerate(self.params):
            grad = p.grad
            if self.weight_decay != 0.0:
                grad += self.weight_decay * p.data

            if self.momentum != 0.0:
                v = self.momentum * self._velocities[idx] + grad
                self._velocities[idx] = v
                p.data -= self.lr * v
            else:
                p.data -= self.lr * grad

    def zero_grad(self) -> None:
        """Reset all tracked parameter gradients to 0.0."""
        for p in self.params:
            p.grad = 0.0

    def __repr__(self) -> str:
        return (
            f"SGD(num_params={len(self.params)}, lr={self.lr}, "
            f"momentum={self.momentum}, weight_decay={self.weight_decay})"
        )
