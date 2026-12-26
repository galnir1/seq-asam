"""
plots.py — All figure generation.

Functions:
    plot_curves()       — train/val loss + accuracy per run
    plot_confusion()    — normalised confusion matrix
    plot_comparison()   — overlaid val curves for all methods
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METHOD_COLORS = {
    "sgd":   "#0072B2",
    "adam":  "#E69F00",
    "sam":   "#009E73",
    "asam":  "#CC79A7",
    "gsam":  "#56B4E9",
    "wsam":  "#D55E00",
    "crsam": "#F0E442",
    "at":      "#000000",
    "dualsam": "#8B4513",
    "awp":     "#9467BD",
    "seq":     "#FF1493",
    "safer":   "#17BECF",
}


def plot_curves(history: dict, path: Path):
    eps = range(1, len(history["train_loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(eps, history["train_loss"], label="Train")
    a1.plot(eps, history["val_loss"],   label="Val")
    a1.set(xlabel="Epoch", ylabel="Loss", title="Loss")
    a1.legend()
    a2.plot(eps, history["train_acc"], label="Train")
    a2.plot(eps, history["val_acc"],   label="Val")
    a2.set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy")
    a2.legend()
    fig.suptitle(history["run_name"])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, class_names: list, path: Path, title: str):
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, n), max(5, n - 1)))
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(n), yticks=np.arange(n),
        xticklabels=class_names, yticklabels=class_names,
        xlabel="Predicted", ylabel="True",
        title=f"Confusion — {title}",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    thresh = cm.max() / 2.0
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(all_histories: list, dataset: str, out_root: str):
    """Overlay validation curves for all methods on one figure."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    for h in all_histories:
        name = h["optimizer"].upper()
        col  = METHOD_COLORS.get(h["optimizer"], "gray")
        eps  = range(1, len(h["val_loss"]) + 1)
        a1.plot(eps, h["val_loss"], label=name, color=col)
        a2.plot(eps, h["val_acc"],  label=name, color=col)
    a1.set(xlabel="Epoch", ylabel="Val Loss",     title="Validation Loss")
    a2.set(xlabel="Epoch", ylabel="Val Accuracy", title="Validation Accuracy")
    a1.legend(fontsize=8)
    a2.legend(fontsize=8)
    fig.suptitle(f"{dataset.upper()} — Optimizer Comparison")
    fig.tight_layout()
    path = Path(out_root) / f"{dataset}_comparison_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\n  Comparison plot → {path}")
