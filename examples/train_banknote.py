"""Train and evaluate ScalarGrad MLPs (tanh vs. relu) on the UCI Banknote Authentication dataset.

Dataset source:
    UCI Machine Learning Repository (ID 267) — Banknote Authentication
    https://archive.ics.uci.edu/dataset/267/banknote+authentication
"""

from __future__ import annotations

import csv
import math
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure repo root is importable when running `python examples/train_banknote.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scalargrad import MLP, SGD, bce_loss

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00267/"
    "data_banknote_authentication.txt"
)
FEATURE_NAMES = ["variance", "skewness", "curtosis", "entropy"]
DATA_PATH = ROOT_DIR / "examples" / "data" / "banknote_authentication.csv"
WEIGHTS_PATH = ROOT_DIR / "examples" / "weights" / "banknote_mlp_weights.json"
PLOT_PATH = ROOT_DIR / "examples" / "activation_comparison.png"


def download_and_prepare_csv(csv_path: Path = DATA_PATH) -> Path:
    """Download the official UCI Banknote file once and save as a clean headered CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return csv_path

    print(f"Downloading UCI Banknote Authentication dataset from {UCI_URL} ...")
    with urllib.request.urlopen(UCI_URL, timeout=30) as resp:
        raw_text = resp.read().decode("utf-8")

    rows: list[list[str]] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) != 5:
            continue
        rows.append(parts)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([*FEATURE_NAMES, "class"])
        writer.writerows(rows)

    print(f"Saved {len(rows)} raw rows to {csv_path.relative_to(ROOT_DIR)}")
    return csv_path


def load_and_clean_dataset(
    csv_path: Path,
) -> tuple[list[list[float]], list[int], dict[str, int]]:
    """Load CSV, drop invalid/missing rows, and remove exact duplicate rows."""
    raw_count = 0
    invalid_count = 0
    seen: set[tuple[float, float, float, float, int]] = set()
    features: list[list[float]] = []
    labels: list[int] = []

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_count += 1
            try:
                vals = [float(row[col]) for col in FEATURE_NAMES]
                label = int(row["class"])
                if any(not math.isfinite(v) for v in vals) or label not in (0, 1):
                    invalid_count += 1
                    continue
            except (ValueError, KeyError, TypeError):
                invalid_count += 1
                continue

            key = (vals[0], vals[1], vals[2], vals[3], label)
            if key in seen:
                continue
            seen.add(key)
            features.append(vals)
            labels.append(label)

    stats = {
        "raw_rows": raw_count,
        "invalid_rows_dropped": invalid_count,
        "duplicate_rows_dropped": raw_count - invalid_count - len(features),
        "cleaned_rows": len(features),
        "class_0_genuine": sum(1 for y in labels if y == 0),
        "class_1_forged": sum(1 for y in labels if y == 1),
    }
    return features, labels, stats


def stratified_split(
    X: list[list[float]],
    y: list[int],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[list[float]], list[int], list[list[float]], list[int]]:
    """Deterministic stratified train/validation split."""
    rng = random.Random(seed)
    idx_by_class: dict[int, list[int]] = {0: [], 1: []}
    for i, label in enumerate(y):
        idx_by_class[label].append(i)

    train_idx: list[int] = []
    val_idx: list[int] = []
    for indices in idx_by_class.values():
        rng.shuffle(indices)
        n_val = int(round(len(indices) * val_ratio))
        val_idx.extend(indices[:n_val])
        train_idx.extend(indices[n_val:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    X_train = [X[i] for i in train_idx]
    y_train = [y[i] for i in train_idx]
    X_val = [X[i] for i in val_idx]
    y_val = [y[i] for i in val_idx]
    return X_train, y_train, X_val, y_val


def fit_standard_scaler(X_train: list[list[float]]) -> tuple[list[float], list[float]]:
    """Compute per-feature mean and std strictly on the training split."""
    n = len(X_train)
    n_features = len(X_train[0])
    means = [sum(row[j] for row in X_train) / n for j in range(n_features)]
    stds = []
    for j in range(n_features):
        var = sum((row[j] - means[j]) ** 2 for row in X_train) / n
        stds.append(math.sqrt(var) if var > 0.0 else 1.0)
    return means, stds


def apply_standard_scaler(
    X: list[list[float]], means: list[float], stds: list[float]
) -> list[list[float]]:
    """Apply previously fitted Z-score parameters to a feature matrix."""
    return [[(row[j] - means[j]) / stds[j] for j in range(len(means))] for row in X]


def evaluate_model(
    model: MLP,
    X: list[list[float]],
    y: list[int],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute BCE loss, accuracy, precision, recall, F1, and 2x2 confusion matrix."""
    probs = [model(row) for row in X]
    loss_val = bce_loss(probs, y).data

    tp = fp = tn = fn = 0
    for p, target in zip(probs, y):
        pred = 1 if p.data >= threshold else 0
        if pred == 1 and target == 1:
            tp += 1
        elif pred == 1 and target == 0:
            fp += 1
        elif pred == 0 and target == 0:
            tn += 1
        else:
            fn += 1

    total = len(y)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "bce_loss": loss_val,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def train_model(
    activation: str,
    X_train: list[list[float]],
    y_train: list[int],
    X_val: list[list[float]],
    y_val: list[int],
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 0.05,
    momentum: float = 0.9,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> tuple[MLP, dict[str, list[float]], dict[str, Any], float]:
    """Train a 4->8->4->1 ScalarGrad MLP with mini-batch Momentum SGD."""
    model = MLP(4, [8, 4, 1], activation=activation, out_activation="sigmoid", seed=seed)
    optimizer = SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    rng = random.Random(seed)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
    }

    t0 = time.perf_counter()
    indices = list(range(len(X_train)))
    for epoch in range(1, epochs + 1):
        rng.shuffle(indices)
        epoch_loss_sum = 0.0
        n_batches = 0

        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            optimizer.zero_grad()
            preds = [model(X_train[i]) for i in batch_idx]
            targets = [y_train[i] for i in batch_idx]
            loss = bce_loss(preds, targets)
            loss.backward()
            optimizer.step()

            epoch_loss_sum += loss.data
            n_batches += 1

        train_loss = epoch_loss_sum / n_batches
        val_metrics = evaluate_model(model, X_val, y_val)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["bce_loss"])
        history["val_acc"].append(val_metrics["accuracy"])

        if epoch in (1, 5, 10, 15, 20, epochs):
            print(
                f"[{activation:4s}] Epoch {epoch:02d}/{epochs} | "
                f"train_bce={train_loss:.4f} | val_bce={val_metrics['bce_loss']:.4f} | "
                f"val_acc={val_metrics['accuracy'] * 100:.2f}%"
            )

    elapsed = time.perf_counter() - t0
    final_metrics = evaluate_model(model, X_val, y_val)
    return model, history, final_metrics, elapsed


def save_comparison_plot(
    histories: dict[str, dict[str, list[float]]],
    plot_path: Path = PLOT_PATH,
) -> None:
    """Save side-by-side Validation BCE Loss and Validation Accuracy curves."""
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    styles = {
        "tanh": {"color": "#2563EB", "marker": "o"},
        "relu": {"color": "#EA580C", "marker": "s"},
    }

    # Left: Train & Val BCE Loss
    ax_loss = axes[0]
    for act, hist in histories.items():
        epochs = list(range(1, len(hist["val_loss"]) + 1))
        st = styles[act]
        ax_loss.plot(
            epochs,
            hist["val_loss"],
            label=f"{act} (val BCE)",
            color=st["color"],
            linewidth=2.2,
            marker=st["marker"],
            markersize=4,
            markevery=3,
        )
        ax_loss.plot(
            epochs,
            hist["train_loss"],
            label=f"{act} (train BCE)",
            color=st["color"],
            linewidth=1.3,
            linestyle="--",
            alpha=0.65,
        )
    ax_loss.set_title("Binary Cross-Entropy Loss (UCI Banknote)", fontsize=11, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("BCE Loss")
    ax_loss.grid(True, linestyle=":", alpha=0.5)
    ax_loss.legend(frameon=True, fontsize=8.5)

    # Right: Validation Accuracy
    ax_acc = axes[1]
    for act, hist in histories.items():
        epochs = list(range(1, len(hist["val_acc"]) + 1))
        st = styles[act]
        acc_pct = [a * 100.0 for a in hist["val_acc"]]
        ax_acc.plot(
            epochs,
            acc_pct,
            label=f"{act} (final: {acc_pct[-1]:.2f}%)",
            color=st["color"],
            linewidth=2.2,
            marker=st["marker"],
            markersize=4,
            markevery=3,
        )
    ax_acc.set_title("Validation Accuracy (tanh vs. relu)", fontsize=11, fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_ylim(75, 101.5)
    ax_acc.grid(True, linestyle=":", alpha=0.5)
    ax_acc.legend(loc="lower right", frameon=True, fontsize=9)

    fig.suptitle(
        "ScalarGrad MLP (4 -> 8 -> 4 -> 1, 81 params) — Momentum SGD on UCI Banknote Authentication",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved activation comparison chart to {plot_path.relative_to(ROOT_DIR)}")


def main() -> None:
    csv_path = download_and_prepare_csv(DATA_PATH)
    X_raw, y_raw, clean_stats = load_and_clean_dataset(csv_path)
    print("Dataset cleaning summary:", clean_stats)

    X_train_raw, y_train, X_val_raw, y_val = stratified_split(
        X_raw, y_raw, val_ratio=0.2, seed=42
    )
    means, stds = fit_standard_scaler(X_train_raw)
    X_train = apply_standard_scaler(X_train_raw, means, stds)
    X_val = apply_standard_scaler(X_val_raw, means, stds)
    print(f"Split sizes: train={len(X_train)}, val={len(X_val)}")

    models: dict[str, MLP] = {}
    histories: dict[str, dict[str, list[float]]] = {}
    results: dict[str, dict[str, Any]] = {}
    timings: dict[str, float] = {}

    for act in ("tanh", "relu"):
        print(f"\n--- Training MLP(4, [8, 4, 1], activation={act!r}, out_activation='sigmoid') ---")
        model, hist, metrics, elapsed = train_model(
            activation=act,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
        )
        models[act] = model
        histories[act] = hist
        results[act] = metrics
        timings[act] = elapsed

    print("\n================ VALIDATION SUMMARY ================")
    for act in ("tanh", "relu"):
        m = results[act]
        cm = m["confusion_matrix"]
        print(
            f"{act:4s} | acc={m['accuracy']*100:.2f}% | prec={m['precision']*100:.2f}% | "
            f"rec={m['recall']*100:.2f}% | f1={m['f1']*100:.2f}% | "
            f"val_bce={m['bce_loss']:.5f} | time={timings[act]:.2f}s | "
            f"CM(TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']})"
        )

    # Pick winner by highest F1, breaking ties by lowest validation BCE loss
    best_act = max(
        ("tanh", "relu"),
        key=lambda a: (results[a]["f1"], -results[a]["bce_loss"]),
    )
    best_model = models[best_act]

    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset": "UCI Banknote Authentication (ID 267)",
        "source_url": "https://archive.ics.uci.edu/dataset/267/banknote+authentication",
        "cleaning_stats": clean_stats,
        "split": {"train_size": len(X_train), "val_size": len(X_val), "seed": 42},
        "feature_names": FEATURE_NAMES,
        "scaler": {"mean": means, "std": stds},
        "training_config": {
            "architecture": "MLP(4, [8, 4, 1], out_activation='sigmoid')",
            "num_parameters": len(best_model.parameters()),
            "winner_activation": best_act,
            "epochs": 25,
            "batch_size": 32,
            "optimizer": "SGD(lr=0.05, momentum=0.9, weight_decay=1e-4)",
            "loss": "bce_loss",
        },
        "validation_results": {
            act: {**results[act], "train_seconds": round(timings[act], 3)}
            for act in ("tanh", "relu")
        },
    }
    best_model.save_weights(WEIGHTS_PATH, metadata=metadata)
    print(f"\nSaved winning ({best_act}) model weights to {WEIGHTS_PATH.relative_to(ROOT_DIR)}")

    # Verify reload exactness on validation set
    reloaded = MLP(4, [8, 4, 1], activation=best_act, out_activation="sigmoid", seed=999)
    reloaded.load_weights(WEIGHTS_PATH)
    max_diff = max(
        abs(best_model(row).data - reloaded(row).data) for row in X_val
    )
    assert max_diff < 1e-12, f"Weight reload mismatch: {max_diff}"
    print(f"Verified JSON weight reload exactness: max_val_pred_diff={max_diff:.2e}")

    save_comparison_plot(histories, PLOT_PATH)


if __name__ == "__main__":
    main()
