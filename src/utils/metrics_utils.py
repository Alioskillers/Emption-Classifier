"""
Reusable metric computation and JSON persistence helpers.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.config import LABEL_NAMES, METRICS_DIR


def compute_metrics(
    y_true: List[int],
    y_pred: List[int],
    label_names: List[str] = LABEL_NAMES,
) -> Dict[str, Any]:
    """Return accuracy, macro-F1, per-class F1, and a full classification report."""
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    per_class_f1 = f1_score(
        y_true, y_pred, average=None, labels=list(range(len(label_names))),
        zero_division=0
    )
    report = classification_report(
        y_true, y_pred, target_names=label_names, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(label_names))))

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "per_class_f1": {
            label_names[i]: float(per_class_f1[i])
            for i in range(len(label_names))
        },
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


def save_metrics(metrics: Dict[str, Any], filename: str) -> Path:
    """Persist metrics dict as JSON, excluding non-serialisable keys."""
    serialisable = {
        k: v for k, v in metrics.items() if k != "classification_report"
    }
    path = METRICS_DIR / filename
    with open(path, "w") as f:
        json.dump(serialisable, f, indent=2)
    return path


class Timer:
    """Context manager for wall-clock timing."""

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._start

    def __str__(self) -> str:
        return f"{self.elapsed:.2f}s"
