"""ScalarGrad: A lightweight, pure-Python scalar automatic differentiation engine."""

from scalargrad.engine import Scalar
from scalargrad.gradcheck import gradcheck, numerical_gradient

__all__ = ["Scalar", "gradcheck", "numerical_gradient"]
