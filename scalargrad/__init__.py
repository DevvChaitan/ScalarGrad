"""ScalarGrad: A lightweight, pure-Python scalar automatic differentiation engine."""

from scalargrad.engine import Scalar
from scalargrad.gradcheck import gradcheck, numerical_gradient
from scalargrad.losses import bce_loss, bce_with_logits, hinge_loss, mse_loss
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
    "mse_loss",
    "hinge_loss",
    "bce_loss",
    "bce_with_logits",
]
