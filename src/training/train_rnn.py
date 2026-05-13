"""
Part 2 – Training and evaluation loop for the from-scratch RNN.

Features:
  - mini-batch gradient descent with gradient clipping
  - validation after every epoch
  - early stopping with best-model checkpointing
  - loss / accuracy curves saved to disk
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import cfg, DEVICE, MODELS_DIR, LABEL_NAMES
from src.models import RNNClassifier
from src.utils import get_logger, compute_metrics, save_metrics, Timer

log = get_logger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _run_epoch(
    model: RNNClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    grad_clip: float,
    training: bool,
    desc: str = "",
) -> Tuple[float, List[int], List[int]]:
    """Single train or eval epoch. Returns (avg_loss, all_preds, all_labels)."""
    model.train(training)
    total_loss = 0.0
    all_preds:  List[int] = []
    all_labels: List[int] = []

    pbar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    for batch in pbar:
        input_ids = batch["input_ids"].to(DEVICE)
        labels    = batch["label"].to(DEVICE)

        logits = model(input_ids)
        loss   = criterion(logits, labels)

        if training and optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item() * len(labels)
        preds = logits.argmax(dim=-1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().tolist())
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, all_preds, all_labels


# ── Main training function ────────────────────────────────────────────────────

def train_rnn(
    model: RNNClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cell_type: str = cfg.rnn.cell_type,
    num_epochs: int = cfg.rnn.num_epochs,
    lr: float = cfg.rnn.learning_rate,
    weight_decay: float = cfg.rnn.weight_decay,
    patience: int = cfg.rnn.patience,
    grad_clip: float = cfg.rnn.grad_clip,
    tag: str = "",
) -> Dict:
    """
    Full training loop with early stopping.

    Returns a history dict with loss / accuracy curves and final metrics.
    """
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_f1   = -1.0
    patience_ctr  = 0
    best_ckpt     = MODELS_DIR / f"rnn_{cell_type.lower()}{tag}_best.pt"

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc":  [], "val_acc":  [],
        "train_f1":   [], "val_f1":   [],
    }

    log.info(
        "Training %s (params=%d) for up to %d epochs on %s …",
        cell_type, model.count_parameters(), num_epochs, DEVICE,
    )
    training_start = time.perf_counter()

    epoch_bar = tqdm(range(1, num_epochs + 1), desc=f"{cell_type} epochs", unit="ep", dynamic_ncols=True)
    for epoch in epoch_bar:
        t_loss, t_preds, t_labels = _run_epoch(
            model, train_loader, criterion, optimizer, grad_clip, training=True,
            desc=f"Ep{epoch} train",
        )
        v_loss, v_preds, v_labels = _run_epoch(
            model, val_loader, criterion, None, grad_clip, training=False,
            desc=f"Ep{epoch} val  ",
        )

        t_m = compute_metrics(t_labels, t_preds)
        v_m = compute_metrics(v_labels, v_preds)

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["train_acc"].append(t_m["accuracy"])
        history["val_acc"].append(v_m["accuracy"])
        history["train_f1"].append(t_m["macro_f1"])
        history["val_f1"].append(v_m["macro_f1"])

        epoch_bar.set_postfix(
            val_loss=f"{v_loss:.4f}",
            val_f1=f"{v_m['macro_f1']:.4f}",
            val_acc=f"{v_m['accuracy']:.4f}",
        )
        log.info(
            "Epoch %2d/%d  train_loss=%.4f  val_loss=%.4f  "
            "val_acc=%.4f  val_f1=%.4f",
            epoch, num_epochs,
            t_loss, v_loss,
            v_m["accuracy"], v_m["macro_f1"],
        )

        # Early stopping / checkpointing
        if v_m["macro_f1"] > best_val_f1:
            best_val_f1 = v_m["macro_f1"]
            patience_ctr = 0
            torch.save(model.state_dict(), best_ckpt)
            log.info("  ✓ New best val F1=%.4f — checkpoint saved.", best_val_f1)
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                log.info("  Early stopping triggered after %d epochs.", epoch)
                epoch_bar.close()
                break

    training_time = time.perf_counter() - training_start
    log.info("Training finished in %.1f s. Best val F1=%.4f", training_time, best_val_f1)

    # Load best weights for final eval
    model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE, weights_only=True))

    history["training_time_s"] = training_time
    history["best_val_f1"]     = best_val_f1
    return history


# ── Test-set evaluation ───────────────────────────────────────────────────────

def evaluate_rnn(
    model: RNNClassifier,
    test_loader: DataLoader,
    tag: str = "rnn",
) -> Dict:
    """Run inference on the test set and return full metrics + timing."""
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    with Timer() as t:
        loss, preds, labels = _run_epoch(
            model, test_loader, criterion, None, 1.0, training=False
        )

    metrics = compute_metrics(labels, preds)
    metrics["test_loss"]        = loss
    metrics["inference_time_s"] = t.elapsed
    metrics["samples_per_sec"]  = len(labels) / t.elapsed

    log.info(
        "Test results — acc=%.4f  macro_f1=%.4f  (%.1f samples/s)",
        metrics["accuracy"], metrics["macro_f1"], metrics["samples_per_sec"],
    )
    log.info("\n%s", metrics["classification_report"])

    save_metrics(metrics, f"{tag}_test_metrics.json")
    return metrics
