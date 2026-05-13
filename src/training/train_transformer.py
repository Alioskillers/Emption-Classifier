"""
Part 3 – Fine-tuning a pre-trained Transformer (DistilBERT / BERT).

Uses a custom training loop (no HF Trainer) so we have full control
over logging, early stopping, and timing.
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.config import cfg, DEVICE, MODELS_DIR, NUM_LABELS
from src.utils import get_logger, compute_metrics, save_metrics, Timer

log = get_logger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler=None,
    training: bool = True,
    desc: str = "",
) -> Tuple[float, List[int], List[int]]:
    model.train(training)
    total_loss = 0.0
    all_preds:  List[int] = []
    all_labels: List[int] = []

    pbar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    for batch in pbar:
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["label"].to(DEVICE)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits  = outputs.logits
        loss    = criterion(logits, labels)

        if training and optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        total_loss += loss.item() * len(labels)
        all_preds.extend(logits.argmax(dim=-1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader.dataset), all_preds, all_labels


# ── Main training function ────────────────────────────────────────────────────

def train_transformer(
    train_loader: DataLoader,
    val_loader: DataLoader,
    model_name: str        = cfg.transformer.model_name,
    num_epochs: int        = cfg.transformer.num_epochs,
    lr: float              = cfg.transformer.learning_rate,
    weight_decay: float    = cfg.transformer.weight_decay,
    warmup_ratio: float    = cfg.transformer.warmup_ratio,
    patience: int          = cfg.transformer.patience,
    tag: str               = "",
) -> Tuple[nn.Module, AutoTokenizer, Dict]:
    """
    Fine-tune a sequence-classification Transformer.

    Returns (model, tokenizer, history_dict).
    """
    log.info("Loading %s …", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        ignore_mismatched_sizes=True,
    ).to(DEVICE)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(
        "Model loaded. Total params: %d  Trainable: %d",
        total_params, trainable_params,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_steps   = len(train_loader) * num_epochs
    warmup_steps  = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, warmup_steps, total_steps
    )

    best_val_f1  = -1.0
    patience_ctr = 0
    best_ckpt    = MODELS_DIR / f"transformer{tag}_best.pt"

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc":  [], "val_acc":  [],
        "train_f1":   [], "val_f1":   [],
        "total_params":     total_params,
        "trainable_params": trainable_params,
    }

    train_start = time.perf_counter()

    epoch_bar = tqdm(range(1, num_epochs + 1), desc="Transformer epochs", unit="ep", dynamic_ncols=True)
    for epoch in epoch_bar:
        t_loss, t_preds, t_labels = _run_epoch(
            model, train_loader, criterion, optimizer, scheduler, training=True,
            desc=f"Ep{epoch} train",
        )
        v_loss, v_preds, v_labels = _run_epoch(
            model, val_loader, criterion, None, None, training=False,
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
            epoch, num_epochs, t_loss, v_loss,
            v_m["accuracy"], v_m["macro_f1"],
        )

        if v_m["macro_f1"] > best_val_f1:
            best_val_f1  = v_m["macro_f1"]
            patience_ctr = 0
            torch.save(model.state_dict(), best_ckpt)
            log.info("  ✓ New best val F1=%.4f — checkpoint saved.", best_val_f1)
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                log.info("  Early stopping after %d epochs.", epoch)
                epoch_bar.close()
                break

    history["training_time_s"] = time.perf_counter() - train_start
    history["best_val_f1"]     = best_val_f1

    model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE, weights_only=True))
    log.info(
        "Transformer training done in %.1f s.", history["training_time_s"]
    )
    return model, tokenizer, history


# ── Test-set evaluation ───────────────────────────────────────────────────────

def evaluate_transformer(
    model: nn.Module,
    test_loader: DataLoader,
    tag: str = "transformer",
) -> Dict:
    criterion = nn.CrossEntropyLoss()
    model = model.to(DEVICE)

    with Timer() as t:
        loss, preds, labels = _run_epoch(
            model, test_loader, criterion, None, None, training=False
        )

    metrics = compute_metrics(labels, preds)
    metrics["test_loss"]        = loss
    metrics["inference_time_s"] = t.elapsed
    metrics["samples_per_sec"]  = len(labels) / t.elapsed

    log.info(
        "Transformer test — acc=%.4f  macro_f1=%.4f",
        metrics["accuracy"], metrics["macro_f1"],
    )
    log.info("\n%s", metrics["classification_report"])

    save_metrics(metrics, f"{tag}_test_metrics.json")
    return metrics
