# ============================================================
# utils/visualizer.py — Plots, Confusion Matrix, Results
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report,
                             ConfusionMatrixDisplay)
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config

PALETTE = {"cnn": "#2196F3", "mobilenet": "#FF5722"}


# ─── Dataset Exploration ────────────────────────────────────

def plot_class_distribution(y: np.ndarray, title: str = "Class Distribution",
                            save_path: str = None):
    n_cls  = int(y.max()) + 1          # use actual range, not config
    counts = np.bincount(y, minlength=n_cls)
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.bar(range(n_cls), counts, color="#2196F3", edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Class ID", fontsize=12)
    ax.set_ylabel("Sample Count", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(range(0, n_cls, max(1, n_cls // 20)))
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


def plot_sample_images(X: np.ndarray, y: np.ndarray,
                       n_classes: int = 10, n_per_class: int = 5,
                       save_path: str = None):
    """Plot n_per_class sample images for n_classes random classes."""
    actual_classes  = np.unique(y)
    n_classes       = min(n_classes, len(actual_classes))
    chosen_classes  = np.random.choice(actual_classes, n_classes, replace=False)
    fig, axes = plt.subplots(n_classes, n_per_class,
                             figsize=(n_per_class * 2, n_classes * 2))
    for row, cls in enumerate(chosen_classes):
        idxs = np.where(y == cls)[0]
        selected = np.random.choice(idxs, n_per_class, replace=len(idxs) < n_per_class)
        for col, idx in enumerate(selected):
            axes[row, col].imshow(X[idx])
            axes[row, col].axis("off")
            if col == 0:
                short = config.CLASS_NAMES[cls][:22]
                axes[row, col].set_ylabel(f"[{cls}]\n{short}", fontsize=7,
                                          rotation=0, labelpad=70, va="center")
    fig.suptitle("Sample Images per Class", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


# ─── Training History ────────────────────────────────────────

def plot_training_history(history, model_name: str = "Model", save_path: str = None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    color = PALETTE.get(model_name.lower().split()[0], "#607D8B")

    epochs = range(1, len(history.history["accuracy"]) + 1)

    # Accuracy
    ax1.plot(epochs, history.history["accuracy"], color=color,
             label="Train Accuracy", linewidth=2)
    ax1.plot(epochs, history.history["val_accuracy"], color=color,
             label="Val Accuracy", linewidth=2, linestyle="--")
    ax1.set_title(f"{model_name} — Accuracy", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
    ax1.legend(); ax1.grid(alpha=0.3)
    ax1.set_ylim(0, 1)

    # Loss
    ax2.plot(epochs, history.history["loss"], color=color,
             label="Train Loss", linewidth=2)
    ax2.plot(epochs, history.history["val_loss"], color=color,
             label="Val Loss", linewidth=2, linestyle="--")
    ax2.set_title(f"{model_name} — Loss", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.suptitle(f"Training History: {model_name}", fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


# ─── Confusion Matrix ────────────────────────────────────────

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          model_name: str = "Model",
                          top_k: int = 20,
                          save_path: str = None):
    """
    Plot a normalized confusion matrix for the top-k most frequent classes.
    A full 43×43 matrix is unreadable; top-k keeps it professional.
    """
    # Select top-k classes by support
    n_cls  = int(y_true.max()) + 1
    counts = np.bincount(y_true, minlength=n_cls)
    top_classes = np.argsort(counts)[::-1][:top_k]
    top_classes_sorted = np.sort(top_classes)

    mask_true = np.isin(y_true, top_classes_sorted)
    y_t = y_true[mask_true]
    y_p = y_pred[mask_true]

    cm = confusion_matrix(y_t, y_p, labels=top_classes_sorted, normalize="true")
    labels = [f"[{c}] {config.CLASS_NAMES[c][:18]}" if c < len(config.CLASS_NAMES) else f"[{c}] Class {c}" for c in top_classes_sorted]

    fig, ax = plt.subplots(figsize=(18, 15))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=labels, yticklabels=labels,
                linewidths=0.4, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(f"Normalized Confusion Matrix — {model_name}\n(Top {top_k} classes by support)",
                 fontsize=13, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()
    return cm


def plot_full_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                               model_name: str = "Model", save_path: str = None):
    """High-level pixel view of all 43 classes — no text annotations."""
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Normalized Count")
    ax.set_xlabel("Predicted Class"); ax.set_ylabel("True Class")
    ax.set_title(f"Full Confusion Matrix (43 classes) — {model_name}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


# ─── Misclassification Analysis ──────────────────────────────

def plot_misclassified(X_test: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray,
                       model_name: str = "Model", n: int = 16, save_path: str = None):
    wrong = np.where(y_true != y_pred)[0]
    chosen = wrong[:n]
    ncols = 4; nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3, nrows * 3))

    for ax, idx in zip(axes.flatten(), chosen):
        ax.imshow(X_test[idx])
        true_lbl = config.CLASS_NAMES[y_true[idx]][:20]
        pred_lbl = config.CLASS_NAMES[y_pred[idx]][:20]
        ax.set_title(f"True: {true_lbl}\nPred: {pred_lbl}",
                     fontsize=7, color="red")
        ax.axis("off")

    for ax in axes.flatten()[len(chosen):]:
        ax.axis("off")

    fig.suptitle(f"Misclassified Examples — {model_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


# ─── Model Comparison ────────────────────────────────────────

def plot_model_comparison(results: dict, save_path: str = None):
    """
    results: {
        "Custom CNN":  {"test_accuracy": 0.95, "val_accuracy": 0.96, ...},
        "MobileNetV2": {"test_accuracy": 0.97, "val_accuracy": 0.98, ...},
    }
    """
    models   = list(results.keys())
    metrics  = ["val_accuracy", "test_accuracy"]
    labels   = ["Validation Accuracy", "Test Accuracy"]
    colors   = [PALETTE["cnn"], PALETTE["mobilenet"]]

    x = np.arange(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))

    for i, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
        vals = [results[m].get(metric, 0) * 100 for m in models]
        bars = ax.bar(x + i * width, vals, width, label=label, color=color,
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f"{val:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Model Comparison: Custom CNN vs MobileNetV2",
                 fontsize=14, fontweight="bold")
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(models, fontsize=12)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()