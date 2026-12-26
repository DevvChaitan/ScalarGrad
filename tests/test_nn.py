"""Unit tests for ScalarGrad neural network modules and SGD optimizer against PyTorch."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scalargrad import Layer, MLP, Neuron, SGD, Scalar


def test_mlp_parameter_count_and_bottleneck_layer() -> None:
    model = MLP(4, [8, 4, 1], activation="tanh", out_activation="linear", seed=42)
    assert len(model.parameters()) == 81  # 40 + 36 + 5

    # Width-1 hidden bottleneck must NOT crash because Layer always returns list[Scalar]
    bottleneck = MLP(4, [8, 1, 4, 1], activation="relu", out_activation="sigmoid", seed=7)
    out = bottleneck([0.2, -0.5, 1.1, 0.3])
    assert isinstance(out, Scalar)
    assert 0.0 < out.data < 1.0
    out.backward()


def test_mlp_seed_reproducibility_and_input_validation() -> None:
    m1 = MLP(3, [5, 1], activation="relu", seed=123)
    m2 = MLP(3, [5, 1], activation="relu", seed=123)
    x = [0.4, -0.7, 1.2]
    assert m1(x).data == pytest.approx(m2(x).data)

    with pytest.raises(ValueError):
        m1([0.4, -0.7])  # wrong input length
    with pytest.raises(ValueError):
        Neuron(3, activation="gelu")
    with pytest.raises(ValueError):
        Layer(3, 0)
    with pytest.raises(ValueError):
        MLP(3, [])


def test_mlp_save_and_load_weights_roundtrip(tmp_path: Path) -> None:
    src = MLP(3, [6, 2], activation="tanh", out_activation="sigmoid", seed=11)
    dst = MLP(3, [6, 2], activation="tanh", out_activation="sigmoid", seed=99)
    x = [0.5, -1.0, 0.25]

    # Different seeds produce different outputs initially
    assert [o.data for o in src(x)] != pytest.approx([o.data for o in dst(x)])

    weights_file = tmp_path / "mlp_weights.json"
    src.save_weights(weights_file, metadata={"dataset": "unit_test"})
    payload = dst.load_weights(weights_file)

    assert payload["metadata"]["dataset"] == "unit_test"
    assert [o.data for o in src(x)] == pytest.approx([o.data for o in dst(x)], rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "hidden_act, out_act",
    [
        ("tanh", "linear"),
        ("relu", "sigmoid"),
        ("sigmoid", "tanh"),
    ],
)
def test_mlp_forward_and_all_gradients_match_pytorch(hidden_act: str, out_act: str) -> None:
    sg_mlp = MLP(3, [5, 3, 1], activation=hidden_act, out_activation=out_act, seed=42)

    # Mirror exact architecture & weights into PyTorch float64 Linear layers
    pt_layers: list[torch.nn.Linear] = []
    for sg_layer in sg_mlp.layers:
        lin = torch.nn.Linear(sg_layer.n_in, sg_layer.n_out, dtype=torch.float64)
        with torch.no_grad():
            lin.weight.copy_(
                torch.tensor([[w.data for w in n.w] for n in sg_layer.neurons], dtype=torch.float64)
            )
            lin.bias.copy_(
                torch.tensor([n.b.data for n in sg_layer.neurons], dtype=torch.float64)
            )
        pt_layers.append(lin)

    def apply_pt_act(t: torch.Tensor, name: str) -> torch.Tensor:
        if name == "tanh":
            return torch.tanh(t)
        if name == "relu":
            return torch.relu(t)
        if name == "sigmoid":
            return torch.sigmoid(t)
        return t

    x_vals = [0.7, -1.3, 0.45]
    target = 0.8

    # ScalarGrad forward + backward
    sg_pred = sg_mlp(x_vals)
    sg_loss = (sg_pred - target) ** 2
    sg_loss.backward()

    # PyTorch forward + backward
    tx = torch.tensor(x_vals, dtype=torch.float64)
    h = tx
    for idx, lin in enumerate(pt_layers):
        act_name = out_act if idx == len(pt_layers) - 1 else hidden_act
        h = apply_pt_act(lin(h), act_name)
    pt_pred = h.squeeze()
    pt_loss = (pt_pred - target) ** 2
    pt_loss.backward()

    assert sg_pred.data == pytest.approx(pt_pred.item(), rel=1e-12, abs=1e-12)
    assert sg_loss.data == pytest.approx(pt_loss.item(), rel=1e-12, abs=1e-12)

    for sg_layer, pt_lin in zip(sg_mlp.layers, pt_layers):
        pt_w_grad = pt_lin.weight.grad.tolist()
        pt_b_grad = pt_lin.bias.grad.tolist()
        for n_idx, neuron in enumerate(sg_layer.neurons):
            assert neuron.b.grad == pytest.approx(pt_b_grad[n_idx], rel=1e-10, abs=1e-10)
            for w_idx, w_scalar in enumerate(neuron.w):
                assert w_scalar.grad == pytest.approx(
                    pt_w_grad[n_idx][w_idx], rel=1e-10, abs=1e-10
                )


def test_sgd_momentum_and_weight_decay_match_pytorch() -> None:
    # Run 5 steps of SGD with momentum & weight decay on a simple quadratic
    sg_w = Scalar(2.5)
    sg_opt = SGD([sg_w], lr=0.1, momentum=0.9, weight_decay=0.01)

    pt_w = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
    pt_opt = torch.optim.SGD([pt_w], lr=0.1, momentum=0.9, weight_decay=0.01)

    for step_idx in range(5):
        target = 0.5 + 0.1 * step_idx

        sg_opt.zero_grad()
        sg_loss = (sg_w - target) ** 2
        sg_loss.backward()
        sg_opt.step()

        pt_opt.zero_grad()
        pt_loss = (pt_w - target) ** 2
        pt_loss.backward()
        pt_opt.step()

        assert sg_w.data == pytest.approx(pt_w.item(), rel=1e-12, abs=1e-12)


def test_sgd_validation_guards() -> None:
    w = Scalar(1.0)
    with pytest.raises(ValueError):
        SGD([w], lr=0.0)
    with pytest.raises(ValueError):
        SGD([w], lr=0.1, momentum=1.0)
    with pytest.raises(ValueError):
        SGD([w], lr=0.1, weight_decay=-0.01)
