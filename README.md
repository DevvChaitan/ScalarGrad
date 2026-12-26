# ScalarGrad

A lightweight, **pure-Python** scalar automatic differentiation (autograd) engine and small neural network library built from scratch with **zero runtime dependencies**.

ScalarGrad tracks scalar math in a computation graph (DAG), computes exact gradients in a single backward pass using the chain rule, verifies every operation against **PyTorch (`float64`)**, and trains a real 81-parameter MLP on the **UCI Banknote Authentication** dataset.

---

## Key Features & Architecture

- **Autograd Engine (`scalargrad/engine.py`):** Wraps plain numbers in a `Scalar` object that remembers how it was created. Supports `+`, `-`, `*`, `/`, `**` (including reverse ops like `20 - x`), plus `tanh`, `relu`, numerically stable `sigmoid`, `exp`, and `log` with domain/zero-division guards. Calling `.backward()` runs a topological sort and accumulates gradients with `+=`.
- **Neural Networks (`scalargrad/nn.py`):** PyTorch-style `Module` → `Neuron` → `Layer` → `MLP` stack with activation-aware weight initialization (**He** for ReLU, **Xavier** for tanh/sigmoid), bottleneck-safe layers, and pure-Python JSON `save_weights()` / `load_weights()`.
- **Optimizer (`scalargrad/optimizer.py`):** `SGD` with learning rate, **Momentum**, optional **L2 weight decay**, and `zero_grad()`.
- **Loss Functions (`scalargrad/losses.py`):** `mse_loss`, `hinge_loss` (max-margin), `bce_loss` (with safe clamping so `log(0)` never crashes), and `bce_with_logits`.
- **Gradient Checker (`scalargrad/gradcheck.py`):** Built-in centered finite-difference verifier $\frac{f(x+\epsilon)-f(x-\epsilon)}{2\epsilon}$ to check analytical gradients independently of PyTorch.

---

## Repository Structure

```text
ScalarGrad/
├── scalargrad/
│   ├── __init__.py          # Public package exports
│   ├── engine.py            # Scalar DAG node, ops, activations & backward()
│   ├── nn.py                # Module, Neuron, Layer, MLP & JSON weight save/load
│   ├── optimizer.py         # SGD optimizer (momentum + weight decay)
│   ├── losses.py            # MSE, Hinge, BCE & BCE-with-logits
│   └── gradcheck.py         # Centered finite-difference gradient checker
├── tests/
│   ├── test_engine.py       # 28 tests: ops, fan-out, edge guards, gradcheck & PyTorch
│   ├── test_losses.py       # 5 tests: all 4 losses vs. PyTorch + log(0) stability
│   └── test_nn.py           # 8 tests: MLP grads vs. torch.nn & SGD vs. torch.optim
├── examples/
│   ├── train_banknote.py    # UCI Banknote cleaning, training, eval & plotting script
│   ├── data/banknote_authentication.csv
│   ├── weights/banknote_mlp_weights.json
│   └── activation_comparison.png
├── requirements-dev.txt     # Dev/test/viz deps only (core library needs zero deps)
└── README.md
```

---

## Setup & Verification (`pytest`)

The core `scalargrad` library needs only **Python 3.10+**. Dev/test tools (`pytest`, `numpy`, `matplotlib`, and CPU `torch` strictly for reference tests) are optional:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pytest numpy matplotlib
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pytest -v
```

**Test Results — 41 / 41 Passing:**
- Every arithmetic op, reverse op, activation, and fan-out graph passes centered finite-difference `gradcheck` ($\text{max error} < 10^{-6}$).
- Composed expressions, 3-layer MLPs (`tanh`, `relu`, `sigmoid`), all 4 loss functions, and multi-step Momentum `SGD` match **PyTorch `torch.float64`** (`rel=1e-9` to `1e-12`).
- Guards verified for division by zero, `log(x <= 0)`, fractional powers of negative numbers, saturated `sigmoid(±1000)`, `bce_loss` at `0.0`/`1.0`, and JSON weight reload exactness.

---

## Quickstart

```python
from scalargrad import MLP, SGD, Scalar, bce_loss, gradcheck

# 1. Scalar autograd with fan-out reuse
a, b = Scalar(2.0), Scalar(-3.0)
loss = (a * b + a) ** 2
loss.backward()
print(f"loss={loss.data}, da={a.grad}, db={b.grad}")  # 16.0, 16.0, -16.0

# 2. Verify gradients numerically
passed, max_err = gradcheck(lambda x, y: (x * y).tanh() + x.sigmoid().log(), (1.2, -0.7))

# 3. Build an MLP & take one training step
model = MLP(4, [8, 4, 1], activation="relu", out_activation="sigmoid", seed=42)
opt = SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4)

opt.zero_grad()
step_loss = bce_loss([model([0.5, -1.2, 0.3, 0.8]), model([-0.9, 0.4, -0.2, 1.1])], [1, 0])
step_loss.backward()
opt.step()
```

---

## Real-World Benchmark: UCI Banknote Authentication

[examples/train_banknote.py](examples/train_banknote.py) evaluates two 81-parameter MLPs (`MLP(4, [8, 4, 1], out_activation="sigmoid")`, comparing `tanh` vs. `relu` hidden layers) on counterfeit vs. genuine banknote detection from 4 wavelet image features.

- **Clean Pipeline:** `1,372` raw rows → `24` exact duplicates removed → `1,348` unique rows (`738` genuine / `610` forged), split **80/20 stratified** (`1,078` train / `270` validation, `seed=42`). Z-score scaling $(\mu, \sigma)$ is fitted strictly on train to prevent leakage.
- **Training:** `bce_loss`, mini-batch `SGD(lr=0.05, momentum=0.9, weight_decay=1e-4)`, `batch_size=32`, `25` epochs.

### Validation Results (`N = 270` Unseen Banknotes)

| Hidden Activation | Val Accuracy | Precision | Recall | F1-Score | Val BCE Loss | Confusion Matrix (`TN / FP / FN / TP`) | Train Time |
|---|---:|---:|---:|---:|---:|---|---:|
| `tanh` | 100.00% | 100.00% | 100.00% | 100.00% | `0.00185` | `148 / 0 / 0 / 122` | 26.22s |
| **`relu` (Saved)** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **`0.00054`** | **`148 / 0 / 0 / 122`** | 26.69s |

![Activation Comparison on UCI Banknote Authentication](examples/activation_comparison.png)

- `relu` hits 100% accuracy earlier (Epoch 8 vs. Epoch 15) and reaches **3.4× lower validation BCE loss** (`0.00054` vs. `0.00185`) because it avoids `tanh` saturation and pushes confident logits higher.
- Saved winning weights + scaler stats in [examples/weights/banknote_mlp_weights.json](examples/weights/banknote_mlp_weights.json) verified to reload identically (`max_val_pred_diff = 0.00e+00`).

```powershell
# Reproduce full pipeline (download, clean, train, evaluate, plot)
python examples/train_banknote.py
```

```python
from scalargrad import MLP

model = MLP(4, [8, 4, 1], activation="relu", out_activation="sigmoid")
payload = model.load_weights("examples/weights/banknote_mlp_weights.json")
means, stds = payload["metadata"]["scaler"]["mean"], payload["metadata"]["scaler"]["std"]

sample = [3.6216, 8.6661, -2.8073, -0.44699]  # [variance, skewness, curtosis, entropy]
scaled = [(x - m) / s for x, m, s in zip(sample, means, stds)]
print(f"P(forged) = {model(scaled).data:.6f}")
```

---

## Scope & Limitations
- **Educational Scalar Engine:** Operations run on individual Python `Scalar` objects (not vectorized GPU/C tensors), making it ideal for learning and small tabular MLPs rather than large-scale deep learning.
- **Recursion Depth:** `backward()` uses recursive DFS, which works cleanly with mini-batches; very deep unbatched chains (>1,000 sequential ops) would need an iterative stack.
- **Dataset Difficulty:** UCI Banknote Authentication is a clean, well-separated dataset — 100% accuracy validates end-to-end training correctness rather than claiming SOTA on noisy benchmarks.

---

## References & Attribution
- **Conceptual Reference:** Inspired by Andrej Karpathy's [`micrograd`](https://github.com/karpathy/micrograd) and his lecture [*The spelled-out intro to neural networks and backpropagation: building micrograd*](https://www.youtube.com/watch?v=VMj-3S1tku0). ScalarGrad was independently designed and written from scratch with expanded ops (`sigmoid`, `exp`, `log`), He/Xavier init, Momentum `SGD`, MSE/Hinge/BCE losses, centered `gradcheck`, JSON weight persistence, and the UCI Banknote benchmark.
- **Dataset:** Lohweg, V. (2012). *Banknote Authentication* [Dataset]. UCI Machine Learning Repository (ID 267), CC BY 4.0. https://archive.ics.uci.edu/dataset/267/banknote+authentication
