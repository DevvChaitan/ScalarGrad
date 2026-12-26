"""Unit tests for ScalarGrad engine and centered finite-difference gradcheck."""

from __future__ import annotations

import math

import pytest
import torch

from scalargrad import Scalar, gradcheck


# ---------------------------------------------------------------------------
# 1. Core arithmetic, reverse dunders & fan-out hand trace
# ---------------------------------------------------------------------------


def test_reverse_dunders_preserve_order_and_graph() -> None:
    x = Scalar(5.0)
    y = 20 - x
    y.backward()
    assert y.data == pytest.approx(15.0)
    assert x.grad == pytest.approx(-1.0)

    z = Scalar(4.0)
    w = 10 / z
    w.backward()
    assert w.data == pytest.approx(2.5)
    assert z.grad == pytest.approx(-10.0 / 16.0)

    u = Scalar(3.0)
    v = 2 + 4 * u
    v.backward()
    assert v.data == pytest.approx(14.0)
    assert u.grad == pytest.approx(4.0)


def test_fan_out_node_reuse_accumulates_gradients() -> None:
    # Our Phase 2 Step 2.1 hand-traced graph: L = (a * b + a)^2
    a = Scalar(2.0, label="a")
    b = Scalar(-3.0, label="b")
    c = a * b
    d = c + a
    loss = d**2
    loss.backward()

    assert c.data == pytest.approx(-6.0)
    assert d.data == pytest.approx(-4.0)
    assert loss.data == pytest.approx(16.0)
    assert d.grad == pytest.approx(-8.0)
    assert c.grad == pytest.approx(-8.0)
    assert b.grad == pytest.approx(-16.0)
    assert a.grad == pytest.approx(16.0)


def test_distinct_scalars_with_equal_data_both_receive_gradients() -> None:
    w1 = Scalar(0.5)
    w2 = Scalar(0.5)
    out = w1 + w2
    out.backward()
    assert w1.grad == pytest.approx(1.0)
    assert w2.grad == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. Edge cases, domain guards & numerical stability
# ---------------------------------------------------------------------------


def test_domain_and_type_guards() -> None:
    with pytest.raises(TypeError):
        Scalar(True)
    with pytest.raises(TypeError):
        _ = Scalar(2.0) ** True
    with pytest.raises(TypeError):
        _ = Scalar(2.0) ** Scalar(3.0)  # type: ignore[operator]
    with pytest.raises(ZeroDivisionError):
        _ = Scalar(0.0) ** -1
    with pytest.raises(ZeroDivisionError):
        _ = Scalar(5.0) / Scalar(0.0)
    with pytest.raises(ZeroDivisionError):
        _ = 5.0 / Scalar(0.0)
    with pytest.raises(ValueError):
        _ = Scalar(-2.0) ** 0.5
    with pytest.raises(ValueError):
        Scalar(0.0).log()
    with pytest.raises(ValueError):
        Scalar(-3.5).log()


def test_numerical_stability_and_zero_power_zero() -> None:
    s_neg = Scalar(-1000.0).sigmoid()
    s_pos = Scalar(1000.0).sigmoid()
    assert s_neg.data == 0.0
    assert s_pos.data == 1.0
    s_neg.backward()
    s_pos.backward()
    assert math.isfinite(s_neg.grad)
    assert math.isfinite(s_pos.grad)

    z = Scalar(0.0)
    out = z**0
    out.backward()
    assert out.data == 1.0
    assert z.grad == 0.0


# ---------------------------------------------------------------------------
# 3. Centered finite-difference gradcheck for every single op
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, fn, inputs",
    [
        ("add", lambda x, y: x + y, (2.5, -1.3)),
        ("radd", lambda x: 3.5 + x, (-0.8,)),
        ("sub", lambda x, y: x - y, (2.5, -1.3)),
        ("rsub", lambda x: 4.0 - x, (1.7,)),
        ("mul", lambda x, y: x * y, (2.5, -1.3)),
        ("rmul", lambda x: -2.2 * x, (1.4,)),
        ("div", lambda x, y: x / y, (2.5, -1.3)),
        ("rdiv", lambda x: 3.0 / x, (1.6,)),
        ("neg", lambda x: -x, (1.9,)),
        ("pow_int", lambda x: x**3, (-1.5,)),
        ("pow_frac", lambda x: x**2.5, (1.7,)),
        ("pow_neg", lambda x: x**-2, (1.8,)),
        ("relu_pos", lambda x: x.relu(), (1.25,)),
        ("relu_neg", lambda x: x.relu(), (-1.25,)),
        ("tanh", lambda x: x.tanh(), (0.75,)),
        ("sigmoid_pos", lambda x: x.sigmoid(), (1.4,)),
        ("sigmoid_neg", lambda x: x.sigmoid(), (-1.4,)),
        ("exp", lambda x: x.exp(), (0.85,)),
        ("log", lambda x: x.log(), (2.3,)),
        (
            "composed_fanout",
            lambda a, b, c: ((a * b + c).tanh() * (a - b / c).sigmoid() + (a * a + 1.0).log()),
            (1.2, -0.7, 2.4),
        ),
    ],
)
def test_gradcheck_all_ops(name: str, fn, inputs: tuple[float, ...]) -> None:
    passed, max_err = gradcheck(fn, inputs)
    assert passed, f"{name} failed gradcheck with max_err={max_err}"
    assert max_err < 1e-6


def test_gradcheck_detects_relu_kink_mismatch() -> None:
    # At x=0.0, ReLU has a kink: analytical grad is 0.0, centered diff is 0.5
    passed, max_err = gradcheck(lambda x: x.relu(), (0.0,), raise_on_fail=False)
    assert not passed
    assert max_err == pytest.approx(0.5, abs=1e-5)
    with pytest.raises(AssertionError):
        gradcheck(lambda x: x.relu(), (0.0,), raise_on_fail=True)


# ---------------------------------------------------------------------------
# 4. Reference verification against PyTorch (float64)
# ---------------------------------------------------------------------------


def test_composed_expression_matches_pytorch() -> None:
    # Custom multi-op expression exercising every op + fan-out reuse
    a_val, b_val, c_val = 1.3, -0.8, 2.2

    # ScalarGrad
    a = Scalar(a_val)
    b = Scalar(b_val)
    c = Scalar(c_val)
    h1 = (2.0 * a - b / c).tanh()
    h2 = (a * b + 1.5).relu() + (b - 0.5 * a).sigmoid()
    h3 = (h1 * h2 + 3.0).log() + (0.25 * c).exp()
    out_sg = (h3**2) / (1.0 + a * a) - (4.0 - b)
    out_sg.backward()

    # PyTorch float64 reference
    ta = torch.tensor(a_val, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(b_val, dtype=torch.float64, requires_grad=True)
    tc = torch.tensor(c_val, dtype=torch.float64, requires_grad=True)
    th1 = torch.tanh(2.0 * ta - tb / tc)
    th2 = torch.relu(ta * tb + 1.5) + torch.sigmoid(tb - 0.5 * ta)
    th3 = torch.log(th1 * th2 + 3.0) + torch.exp(0.25 * tc)
    out_pt = (th3**2) / (1.0 + ta * ta) - (4.0 - tb)
    out_pt.backward()

    assert out_sg.data == pytest.approx(out_pt.item(), rel=1e-12, abs=1e-12)
    assert a.grad == pytest.approx(ta.grad.item(), rel=1e-10, abs=1e-10)
    assert b.grad == pytest.approx(tb.grad.item(), rel=1e-10, abs=1e-10)
    assert c.grad == pytest.approx(tc.grad.item(), rel=1e-10, abs=1e-10)


def test_single_neuron_forward_and_backward_matches_pytorch() -> None:
    x_vals = [0.6, -1.1, 0.4]
    w_vals = [-0.5, 0.8, 1.2]
    b_val = 0.25
    target = 0.9

    # ScalarGrad
    xs = [Scalar(v) for v in x_vals]
    ws = [Scalar(v) for v in w_vals]
    bias = Scalar(b_val)
    pre_act = sum((w * x for w, x in zip(ws, xs)), bias)
    pred = pre_act.sigmoid()
    loss_sg = (pred - target) ** 2
    loss_sg.backward()

    # PyTorch float64
    tx = torch.tensor(x_vals, dtype=torch.float64, requires_grad=True)
    tw = torch.tensor(w_vals, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(b_val, dtype=torch.float64, requires_grad=True)
    tpred = torch.sigmoid(torch.dot(tw, tx) + tb)
    loss_pt = (tpred - target) ** 2
    loss_pt.backward()

    assert pred.data == pytest.approx(tpred.item(), rel=1e-12, abs=1e-12)
    assert loss_sg.data == pytest.approx(loss_pt.item(), rel=1e-12, abs=1e-12)
    assert bias.grad == pytest.approx(tb.grad.item(), rel=1e-10, abs=1e-10)
    for s_w, pt_g in zip(ws, tw.grad.tolist()):
        assert s_w.grad == pytest.approx(pt_g, rel=1e-10, abs=1e-10)
    for s_x, pt_g in zip(xs, tx.grad.tolist()):
        assert s_x.grad == pytest.approx(pt_g, rel=1e-10, abs=1e-10)
