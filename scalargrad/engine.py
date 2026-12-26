"""Core scalar autograd engine with reverse-mode automatic differentiation."""

from __future__ import annotations

import math
from typing import Callable


class Scalar:
    """A scalar floating-point value that tracks its computation history as a DAG node."""

    def __init__(
        self,
        data: float | int,
        _children: tuple[Scalar, ...] = (),
        _op: str = "",
        label: str = "",
    ) -> None:
        if isinstance(data, bool) or not isinstance(data, (int, float)):
            raise TypeError(f"Scalar data must be an int or float, got {type(data).__name__}.")
        self.data: float = float(data)
        self.grad: float = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev: set[Scalar] = set(_children)
        self._op: str = _op
        self.label: str = label

    def __repr__(self) -> str:
        prefix = f"{self.label}=" if self.label else ""
        return f"Scalar({prefix}data={self.data:.6g}, grad={self.grad:.6g})"

    @staticmethod
    def _wrap(other: Scalar | float | int) -> Scalar:
        if isinstance(other, Scalar):
            return other
        if isinstance(other, bool) or not isinstance(other, (int, float)):
            raise TypeError(f"Unsupported operand type for Scalar: {type(other).__name__}.")
        return Scalar(other)

    def __add__(self, other: Scalar | float | int) -> Scalar:
        other_scalar = self._wrap(other)
        out = Scalar(self.data + other_scalar.data, (self, other_scalar), "+")

        def _backward() -> None:
            self.grad += out.grad
            other_scalar.grad += out.grad

        out._backward = _backward
        return out

    def __radd__(self, other: float | int) -> Scalar:
        return self + other

    def __mul__(self, other: Scalar | float | int) -> Scalar:
        other_scalar = self._wrap(other)
        out = Scalar(self.data * other_scalar.data, (self, other_scalar), "*")

        def _backward() -> None:
            self.grad += other_scalar.data * out.grad
            other_scalar.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other: float | int) -> Scalar:
        return self * other

    def __neg__(self) -> Scalar:
        return self * -1.0

    def __sub__(self, other: Scalar | float | int) -> Scalar:
        return self + (-self._wrap(other))

    def __rsub__(self, other: float | int) -> Scalar:
        return other + (-self)

    def __pow__(self, other: int | float) -> Scalar:
        if not isinstance(other, (int, float)) or isinstance(other, bool):
            raise TypeError(
                f"Exponent must be an int or float, got {type(other).__name__}."
            )
        if self.data == 0.0 and other < 0:
            raise ZeroDivisionError(
                f"Cannot raise 0.0 to a negative power ({other}): division by zero."
            )
        if self.data < 0.0 and not float(other).is_integer():
            raise ValueError(
                f"Cannot raise negative base ({self.data}) to a non-integer power ({other}): "
                "result would be complex."
            )
        out = Scalar(self.data**other, _children=(self,), _op=f"**{other}")

        def _backward() -> None:
            if other == 0:
                return
            self.grad += (other * (self.data ** (other - 1))) * out.grad

        out._backward = _backward
        return out

    def __truediv__(self, other: Scalar | float | int) -> Scalar:
        other_scalar = self._wrap(other)
        if other_scalar.data == 0.0:
            raise ZeroDivisionError("Division by zero in Scalar.")
        return self * (other_scalar**-1)

    def __rtruediv__(self, other: float | int) -> Scalar:
        return other * (self**-1)

    def tanh(self) -> Scalar:
        t = math.tanh(self.data)
        out = Scalar(t, (self,), "tanh")

        def _backward() -> None:
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> Scalar:
        out = Scalar(self.data if self.data > 0.0 else 0.0, (self,), "relu")

        def _backward() -> None:
            self.grad += (1.0 if self.data > 0.0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self) -> Scalar:
        if self.data >= 0.0:
            s = 1.0 / (1.0 + math.exp(-self.data))
        else:
            e = math.exp(self.data)
            s = e / (1.0 + e)
        out = Scalar(s, (self,), "sigmoid")

        def _backward() -> None:
            self.grad += (s * (1.0 - s)) * out.grad

        out._backward = _backward
        return out

    def exp(self) -> Scalar:
        e = math.exp(self.data)
        out = Scalar(e, (self,), "exp")

        def _backward() -> None:
            self.grad += e * out.grad

        out._backward = _backward
        return out

    def log(self) -> Scalar:
        if self.data <= 0.0:
            raise ValueError(f"log domain error: input must be > 0, got {self.data}.")
        out = Scalar(math.log(self.data), (self,), "log")

        def _backward() -> None:
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def backward(self) -> None:
        topo: list[Scalar] = []
        visited: set[Scalar] = set()

        def build_topo(v: Scalar) -> None:
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
