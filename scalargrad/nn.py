"""Neural network building blocks built on top of ScalarGrad."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Sequence

from scalargrad.engine import Scalar

VALID_ACTIVATIONS = ("tanh", "relu", "sigmoid", "linear")


class Module:
    """Base class for all neural network components."""

    def parameters(self) -> list[Scalar]:
        return []

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = 0.0


class Neuron(Module):
    """A single artificial neuron with activation-aware weight initialization."""

    def __init__(
        self,
        n_in: int,
        activation: str = "tanh",
        rng: random.Random | None = None,
    ) -> None:
        if isinstance(n_in, bool) or not isinstance(n_in, int) or n_in < 1:
            raise ValueError(f"n_in must be an int >= 1, got {n_in!r}.")
        if activation not in VALID_ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation {activation!r}. Choose from {VALID_ACTIVATIONS}."
            )

        gen = rng if rng is not None else random.Random()
        # He init for ReLU (compensates for zeroed negatives); Xavier init otherwise
        std = math.sqrt(2.0 / n_in) if activation == "relu" else math.sqrt(1.0 / n_in)

        self.n_in: int = n_in
        self.activation: str = activation
        self.w: list[Scalar] = [Scalar(gen.gauss(0.0, std)) for _ in range(n_in)]
        self.b: Scalar = Scalar(0.0)

    def __call__(self, x: Sequence[Scalar | float | int]) -> Scalar:
        if len(x) != self.n_in:
            raise ValueError(f"Expected {self.n_in} inputs, got {len(x)}.")

        act = self.b
        for wi, xi in zip(self.w, x):
            act = act + wi * xi

        if self.activation == "tanh":
            return act.tanh()
        if self.activation == "relu":
            return act.relu()
        if self.activation == "sigmoid":
            return act.sigmoid()
        return act  # linear

    def parameters(self) -> list[Scalar]:
        return self.w + [self.b]

    def __repr__(self) -> str:
        return f"Neuron(n_in={self.n_in}, activation={self.activation!r})"


class Layer(Module):
    """A dense layer of independent neurons operating in parallel on the same input."""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        activation: str = "tanh",
        rng: random.Random | None = None,
    ) -> None:
        if isinstance(n_out, bool) or not isinstance(n_out, int) or n_out < 1:
            raise ValueError(f"n_out must be an int >= 1, got {n_out!r}.")
        gen = rng if rng is not None else random.Random()
        self.n_in: int = n_in
        self.n_out: int = n_out
        self.activation: str = activation
        self.neurons: list[Neuron] = [
            Neuron(n_in, activation=activation, rng=gen) for _ in range(n_out)
        ]

    def __call__(self, x: Sequence[Scalar | float | int]) -> list[Scalar]:
        return [neuron(x) for neuron in self.neurons]

    def parameters(self) -> list[Scalar]:
        return [p for neuron in self.neurons for p in neuron.parameters()]

    def __repr__(self) -> str:
        return f"Layer(n_in={self.n_in}, n_out={self.n_out}, activation={self.activation!r})"


class MLP(Module):
    """Multi-Layer Perceptron stacking dense layers with selectable activations."""

    def __init__(
        self,
        n_in: int,
        layer_sizes: Sequence[int],
        activation: str = "tanh",
        out_activation: str = "linear",
        seed: int | None = None,
    ) -> None:
        if not layer_sizes:
            raise ValueError("layer_sizes must contain at least one layer size.")

        rng = random.Random(seed)
        dims = [n_in, *layer_sizes]
        self.layers: list[Layer] = []
        for idx in range(len(layer_sizes)):
            is_last = idx == len(layer_sizes) - 1
            layer_act = out_activation if is_last else activation
            self.layers.append(
                Layer(dims[idx], dims[idx + 1], activation=layer_act, rng=rng)
            )

    def __call__(self, x: Sequence[Scalar | float | int]) -> Scalar | list[Scalar]:
        out: Sequence[Scalar | float | int] = x
        for layer in self.layers:
            out = layer(out)
        assert isinstance(out, list)
        return out[0] if len(out) == 1 else out

    def parameters(self) -> list[Scalar]:
        return [p for layer in self.layers for p in layer.parameters()]

    def state_dict(self) -> dict[str, Any]:
        """Serialize model architecture metadata and all learned weights/biases."""
        return {
            "n_in": self.layers[0].n_in,
            "layer_sizes": [layer.n_out for layer in self.layers],
            "activation": self.layers[0].activation if len(self.layers) > 1 else self.layers[0].activation,
            "out_activation": self.layers[-1].activation,
            "layers": [
                {
                    "n_in": layer.n_in,
                    "n_out": layer.n_out,
                    "activation": layer.activation,
                    "weights": [[w.data for w in neuron.w] for neuron in layer.neurons],
                    "biases": [neuron.b.data for neuron in layer.neurons],
                }
                for layer in self.layers
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Load weights and biases in-place from a state dictionary."""
        layer_states = state.get("layers", [])
        if len(layer_states) != len(self.layers):
            raise ValueError(
                f"Expected {len(self.layers)} layers in state_dict, got {len(layer_states)}."
            )
        for layer, lstate in zip(self.layers, layer_states):
            weights = lstate["weights"]
            biases = lstate["biases"]
            if len(weights) != layer.n_out or len(biases) != layer.n_out:
                raise ValueError(
                    f"Layer shape mismatch: expected n_out={layer.n_out}, "
                    f"got weights={len(weights)}, biases={len(biases)}."
                )
            for neuron, w_row, b_val in zip(layer.neurons, weights, biases):
                if len(w_row) != neuron.n_in:
                    raise ValueError(
                        f"Neuron input mismatch: expected n_in={neuron.n_in}, got {len(w_row)}."
                    )
                for w_scalar, val in zip(neuron.w, w_row):
                    w_scalar.data = float(val)
                neuron.b.data = float(b_val)

    def save_weights(self, path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        """Save model state (and optional dataset/scaling metadata) to a JSON file."""
        payload = self.state_dict()
        if metadata is not None:
            payload["metadata"] = metadata
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_weights(self, path: str | Path) -> dict[str, Any]:
        """Load model weights from a JSON file and return the full loaded payload."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.load_state_dict(payload)
        return payload

    def __repr__(self) -> str:
        inner = ", ".join(repr(layer) for layer in self.layers)
        return f"MLP([{inner}])"
