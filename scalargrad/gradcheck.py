"""Centered finite-difference numerical gradient checker for ScalarGrad."""

from __future__ import annotations

from typing import Callable, Sequence

from scalargrad.engine import Scalar


def numerical_gradient(
    fn: Callable[..., Scalar],
    inputs: Sequence[float | int],
    eps: float = 1e-6,
) -> list[float]:
    """Estimate partial derivatives of `fn(*scalars)` using centered finite differences."""
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}.")

    base = [float(x) for x in inputs]
    grads: list[float] = []

    for i in range(len(base)):
        plus = list(base)
        minus = list(base)
        plus[i] += eps
        minus[i] -= eps

        f_plus = fn(*(Scalar(v) for v in plus))
        f_minus = fn(*(Scalar(v) for v in minus))
        if not isinstance(f_plus, Scalar) or not isinstance(f_minus, Scalar):
            raise TypeError("gradcheck target function must return a Scalar.")

        grads.append((f_plus.data - f_minus.data) / (2.0 * eps))

    return grads


def gradcheck(
    fn: Callable[..., Scalar],
    inputs: Sequence[float | int],
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    raise_on_fail: bool = True,
) -> tuple[bool, float]:
    """Compare ScalarGrad analytical gradients against centered finite differences.

    Args:
        fn: Callable taking N `Scalar` arguments and returning a single `Scalar`.
        inputs: Sequence of N numeric input values where gradients are evaluated.
        eps: Perturbation size for centered finite differences.
        atol: Absolute error tolerance (guards near-zero gradients).
        rtol: Relative error tolerance (scales with large gradients).
        raise_on_fail: If True, raise AssertionError with a per-input diff on failure.

    Returns:
        (passed, max_abs_error)
    """
    scalars = [Scalar(float(x)) for x in inputs]
    out = fn(*scalars)
    if not isinstance(out, Scalar):
        raise TypeError("gradcheck target function must return a Scalar.")
    out.backward()

    analytic = [s.grad for s in scalars]
    numeric = numerical_gradient(fn, inputs, eps=eps)

    mismatches: list[str] = []
    max_abs_err = 0.0

    for idx, (a, n) in enumerate(zip(analytic, numeric)):
        abs_err = abs(a - n)
        max_abs_err = max(max_abs_err, abs_err)
        limit = atol + rtol * max(abs(a), abs(n))
        if abs_err > limit:
            mismatches.append(
                f"  input[{idx}]={inputs[idx]}: analytic={a:.10g}, "
                f"numeric={n:.10g}, abs_err={abs_err:.3e} > limit={limit:.3e}"
            )

    passed = len(mismatches) == 0
    if not passed and raise_on_fail:
        details = "\n".join(mismatches)
        raise AssertionError(f"gradcheck failed:\n{details}")

    return passed, max_abs_err
