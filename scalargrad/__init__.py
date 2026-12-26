"""ScalarGrad: A lightweight, pure-Python scalar automatic differentiation engine."""

from scalargrad.engine import Scalar
from scalargrad.gradcheck import gradcheck, numerical_gradient
from scalargrad.nn import Layer, MLP, Module, Neuron
from scalargrad.optimizer import SGD

__all__ = [
    "Scalar",
    "gradcheck",
    "numerical_gradient",
    "Module",
    "Neuron",
    "Layer",
    "MLP",
    "SGD",
]
