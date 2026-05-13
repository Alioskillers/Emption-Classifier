"""
Part 1 – Dataset loading and exploration.

Loads dair-ai/emotion from HuggingFace, prints split statistics,
and returns the raw DatasetDict for downstream processing.
"""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import numpy as np
from datasets import load_dataset, DatasetDict

from src.config import cfg, LABEL_NAMES
from src.utils import get_logger

log = get_logger(__name__)


def load_emotion_dataset() -> DatasetDict:
    """Download (or load from cache) dair-ai/emotion and return the DatasetDict."""
    log.info("Loading dair-ai/emotion dataset …")
    ds = load_dataset(cfg.data.dataset_name)
    log.info("Dataset loaded. Splits: %s", list(ds.keys()))
    return ds


def inspect_dataset(ds: DatasetDict) -> Dict[str, dict]:
    """
    Compute and log:
      - number of examples per split
      - class distribution per split
      - text length statistics per split
    Returns a nested dict of statistics.
    """
    stats: Dict[str, dict] = {}

    for split_name, split_data in ds.items():
        texts  = split_data["text"]
        labels = split_data["label"]

        lengths = [len(t.split()) for t in texts]
        label_counts = np.bincount(labels, minlength=len(LABEL_NAMES))

        stats[split_name] = {
            "n_examples": len(texts),
            "class_distribution": {
                LABEL_NAMES[i]: int(label_counts[i])
                for i in range(len(LABEL_NAMES))
            },
            "text_length": {
                "min":    int(np.min(lengths)),
                "max":    int(np.max(lengths)),
                "mean":   float(np.mean(lengths)),
                "median": float(np.median(lengths)),
            },
        }

        log.info("=== Split: %s ===", split_name)
        log.info("  Examples : %d", stats[split_name]["n_examples"])
        log.info("  Class distribution:")
        for lbl, cnt in stats[split_name]["class_distribution"].items():
            pct = cnt / stats[split_name]["n_examples"] * 100
            log.info("    %-10s : %5d  (%.1f%%)", lbl, cnt, pct)
        tl = stats[split_name]["text_length"]
        log.info(
            "  Text length (words) — min=%d  max=%d  mean=%.1f  median=%.1f",
            tl["min"], tl["max"], tl["mean"], tl["median"],
        )

    return stats


def get_balanced_subset(ds: DatasetDict, total_size: int = 500) -> DatasetDict:
    """
    Create a balanced training subset of `total_size` examples
    (equal samples per class) from the training split.
    """
    per_class = total_size // len(LABEL_NAMES)
    train = ds["train"]
    selected_indices: list[int] = []

    for label_id in range(len(LABEL_NAMES)):
        indices = [i for i, lbl in enumerate(train["label"]) if lbl == label_id]
        chosen = indices[:per_class]   # already sorted – take first N
        selected_indices.extend(chosen)

    subset_train = train.select(selected_indices)
    log.info(
        "Balanced subset created: %d examples (%d per class)",
        len(subset_train), per_class,
    )

    # Return a new DatasetDict reusing the original val/test splits
    return DatasetDict(
        {
            "train": subset_train,
            "validation": ds["validation"],
            "test": ds["test"],
        }
    )
