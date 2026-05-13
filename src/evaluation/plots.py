"""
All visualisation routines – bar charts, histograms, loss curves,
confusion matrices, and comparison tables.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.config import LABEL_NAMES, PLOTS_DIR, CM_DIR

# Use a clean style
plt.style.use("seaborn-v0_8-whitegrid")
PALETTE = sns.color_palette("tab10", n_colors=len(LABEL_NAMES))


# ── Part 1 – EDA plots ────────────────────────────────────────────────────────

def plot_class_distribution(
    class_counts: Dict[str, int],
    split: str = "train",
) -> Path:
    """Bar chart of class frequencies."""
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = list(class_counts.keys())
    counts = list(class_counts.values())
    bars = ax.bar(labels, counts, color=PALETTE)
    ax.bar_label(bars, padding=3)
    ax.set_title(f"Class Distribution – {split} split")
    ax.set_xlabel("Emotion")
    ax.set_ylabel("Count")
    plt.tight_layout()
    path = PLOTS_DIR / f"class_distribution_{split}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_text_length_histogram(
    texts: List[str],
    split: str = "train",
) -> Path:
    """Histogram of word-count distribution."""
    lengths = [len(t.split()) for t in texts]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(lengths, bins=40, color="steelblue", edgecolor="white")
    ax.axvline(np.mean(lengths), color="crimson", linestyle="--",
               label=f"Mean={np.mean(lengths):.1f}")
    ax.set_title(f"Text Length Distribution – {split} split")
    ax.set_xlabel("Word count")
    ax.set_ylabel("Frequency")
    ax.legend()
    plt.tight_layout()
    path = PLOTS_DIR / f"text_length_{split}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ── Training curves ───────────────────────────────────────────────────────────

def plot_training_curves(
    history: Dict,
    model_tag: str = "model",
) -> Path:
    """Loss and accuracy curves for train/val splits."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"],   label="Val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"],   label="Val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    # Macro F1
    axes[2].plot(epochs, history["train_f1"], label="Train")
    axes[2].plot(epochs, history["val_f1"],   label="Val")
    axes[2].set_title("Macro F1")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()

    fig.suptitle(f"Training curves – {model_tag}", fontsize=13)
    plt.tight_layout()
    path = PLOTS_DIR / f"training_curves_{model_tag}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ── Confusion matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    model_tag: str = "model",
    label_names: List[str] = LABEL_NAMES,
    normalise: bool = True,
) -> Path:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(label_names))))
    if normalise:
        row_sums = cm.sum(axis=1, keepdims=True)
        # Avoid division by zero for empty classes
        cm_plot = np.where(row_sums == 0, 0.0, cm.astype(float) / row_sums)
        fmt  = ".2f"
        vmax = 1.0
    else:
        cm_plot = cm
        fmt  = "d"
        vmax = None

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=fmt,
        xticklabels=label_names,
        yticklabels=label_names,
        cmap="Blues",
        vmin=0,
        vmax=vmax,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix – {model_tag}")
    plt.tight_layout()
    path = CM_DIR / f"cm_{model_tag}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ── Comparative analysis ──────────────────────────────────────────────────────

def plot_comparison_bar(
    results: Dict[str, Dict],
    metric: str = "macro_f1",
    title: str  = "Model Comparison",
    filename: str = "comparison.png",
) -> Path:
    """
    Grouped bar chart comparing multiple models on a single metric.
    `results` maps model_name → metrics_dict.
    """
    models = list(results.keys())
    values = [results[m].get(metric, 0.0) for m in models]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("tab10", len(models))
    bars = ax.bar(models, values, color=colors, edgecolor="white")
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(title)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    path = PLOTS_DIR / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_efficiency_comparison(
    full_results: Dict[str, float],
    subset_results: Dict[str, float],
    filename: str = "data_efficiency.png",
) -> Path:
    """Grouped bars: full data vs 500-example subset per model."""
    models = list(full_results.keys())
    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, [full_results[m] for m in models],
           width, label="Full data", color="steelblue")
    ax.bar(x + width / 2, [subset_results[m] for m in models],
           width, label="500-example subset", color="coral")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylabel("Test Accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Data Efficiency: Test Accuracy — Full Training vs 500-example Subset")
    ax.legend()
    plt.tight_layout()
    path = PLOTS_DIR / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def print_summary_table(all_results: Dict[str, Dict]) -> pd.DataFrame:
    """Print and return a DataFrame summary of all models."""
    rows = []
    for name, m in all_results.items():
        rows.append({
            "Model":          name,
            "Accuracy":       f"{m.get('accuracy', 0):.4f}",
            "Macro F1":       f"{m.get('macro_f1', 0):.4f}",
            "Inference (s)":  f"{m.get('inference_time_s', 0):.2f}",
            "Samples/s":      f"{m.get('samples_per_sec', 0):.1f}",
        })
    df = pd.DataFrame(rows).set_index("Model")
    print("\n" + "=" * 60)
    print("FINAL COMPARATIVE RESULTS")
    print("=" * 60)
    print(df.to_string())
    print("=" * 60 + "\n")
    return df
