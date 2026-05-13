"""
main.py – Full pipeline orchestration with checkpoint resume.

On each run the pipeline checks for existing metric files and model
checkpoints.  Completed parts are skipped; partially-completed parts
resume from the last saved checkpoint.

Resume logic per part:
  • metrics JSON exists  → skip entirely (load metrics from JSON)
  • checkpoint .pt exists but no metrics → load weights, run eval only
  • nothing exists       → full train + eval
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import cfg, DEVICE, PIN_MEMORY, SEED, NUM_LABELS, METRICS_DIR, MODELS_DIR
from src.utils  import get_logger, set_seed

from src.data import (
    load_emotion_dataset,
    inspect_dataset,
    get_balanced_subset,
    build_rnn_tokenizer,
    EmotionRNNDataset,
    EmotionTransformerDataset,
)
from src.models   import RNNClassifier
from src.training import train_rnn, evaluate_rnn, train_transformer, evaluate_transformer
from src.training.train_rnn         import _run_epoch as rnn_run_epoch
from src.training.train_transformer import _run_epoch as tr_run_epoch

from src.evaluation import (
    plot_class_distribution,
    plot_text_length_histogram,
    plot_training_curves,
    plot_confusion_matrix,
    plot_comparison_bar,
    plot_efficiency_comparison,
    print_summary_table,
    print_preprocessing_justification,
    print_transformer_explanation,
    print_llm_explanation,
    print_llm_examples,
    print_efficiency_discussion,
    print_failure_modes,
    print_paradigm_recommendations,
)
from src.prompting import load_llm, evaluate_llm_prompting

log = get_logger(__name__)


# ── Resume helpers ────────────────────────────────────────────────────────────

def _load_metrics(tag: str) -> Optional[dict]:
    """Return saved metrics dict if the JSON file exists, else None."""
    path = METRICS_DIR / f"{tag}_test_metrics.json"
    if path.exists():
        with open(path) as f:
            metrics = json.load(f)
        log.info("  ✔ Loaded cached metrics from %s", path.name)
        return metrics
    return None


def _ckpt_exists(name: str) -> bool:
    return (MODELS_DIR / name).exists()


# ── DataLoader factories ──────────────────────────────────────────────────────

def _make_rnn_loaders(split_ds, tokenizer, batch_size: int, shuffle: bool = False):
    ds = EmotionRNNDataset(split_ds, tokenizer)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=2, pin_memory=PIN_MEMORY)


def _make_tr_loaders(split_ds, tokenizer, batch_size: int, max_len: int, shuffle: bool = False):
    ds = EmotionTransformerDataset(split_ds, tokenizer, max_len)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=2, pin_memory=PIN_MEMORY)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    set_seed(SEED)
    log.info("Device: %s", DEVICE)

    # ══════════════════════════════════════════════════════════════════════════
    # PART 1 — DATA EXPLORATION
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "="*60)
    log.info("PART 1 – Data Exploration")
    log.info("="*60)

    ds    = load_emotion_dataset()
    stats = inspect_dataset(ds)

    plot_class_distribution(stats["train"]["class_distribution"], split="train")
    plot_text_length_histogram(ds["train"]["text"], split="train")
    log.info("EDA plots saved.")

    print_preprocessing_justification()

    rnn_tok = build_rnn_tokenizer(ds)
    hf_tok  = AutoTokenizer.from_pretrained(cfg.transformer.model_name)
    log.info("HuggingFace tokeniser loaded: %s", cfg.transformer.model_name)

    # ══════════════════════════════════════════════════════════════════════════
    # PART 2 — FROM-SCRATCH RNN (LSTM)
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "="*60)
    log.info("PART 2 – From-scratch RNN (LSTM)")
    log.info("="*60)

    rnn_model = RNNClassifier(
        vocab_size=rnn_tok.vocab_size,
        pad_idx=rnn_tok.pad_idx,
        cell_type="LSTM",
    )
    test_loader = _make_rnn_loaders(ds["test"], rnn_tok, cfg.rnn.batch_size)

    rnn_test_metrics = _load_metrics("rnn_lstm")

    if rnn_test_metrics is not None:
        # Fully cached — just load checkpoint to have the model ready for CM plot
        log.info("PART 2 – Skipping (metrics already saved).")
        rnn_model.load_state_dict(torch.load(
            MODELS_DIR / "rnn_lstm_lstm_best.pt", map_location=DEVICE, weights_only=True
        ))
    else:
        set_seed(SEED)
        cfg.rnn.cell_type = "LSTM"
        train_loader = _make_rnn_loaders(ds["train"],      rnn_tok, cfg.rnn.batch_size, shuffle=True)
        val_loader   = _make_rnn_loaders(ds["validation"], rnn_tok, cfg.rnn.batch_size)

        if _ckpt_exists("rnn_lstm_lstm_best.pt"):
            log.info("PART 2 – Checkpoint found; skipping training, running eval only.")
            rnn_model.load_state_dict(torch.load(
                MODELS_DIR / "rnn_lstm_lstm_best.pt", map_location=DEVICE, weights_only=True
            ))
        else:
            rnn_history = train_rnn(rnn_model, train_loader, val_loader,
                                    cell_type="LSTM", tag="_lstm")
            plot_training_curves(rnn_history, model_tag="rnn_lstm")

        rnn_test_metrics = evaluate_rnn(rnn_model, test_loader, tag="rnn_lstm")

    rnn_results = {"RNN-LSTM": rnn_test_metrics}

    _, rnn_preds, rnn_labels = rnn_run_epoch(
        rnn_model.to(DEVICE), test_loader, nn.CrossEntropyLoss(),
        None, 1.0, training=False, desc="RNN test eval",
    )
    plot_confusion_matrix(rnn_labels, rnn_preds, model_tag="rnn_lstm")

    # ══════════════════════════════════════════════════════════════════════════
    # PART 3 — TRANSFER LEARNING
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "="*60)
    log.info("PART 3 – Transfer Learning (%s)", cfg.transformer.model_name)
    log.info("="*60)

    tr_test_loader = _make_tr_loaders(
        ds["test"], hf_tok, cfg.transformer.batch_size, cfg.data.max_seq_len_transformer
    )
    tr_test_metrics = _load_metrics("transformer_full")

    if tr_test_metrics is not None:
        log.info("PART 3 – Skipping (metrics already saved).")
        transformer_model = AutoModelForSequenceClassification.from_pretrained(
            cfg.transformer.model_name, num_labels=NUM_LABELS,
            ignore_mismatched_sizes=True,
        ).to(DEVICE)
        transformer_model.load_state_dict(
            torch.load(MODELS_DIR / "transformer_full_best.pt", map_location=DEVICE, weights_only=True),
            strict=False,
        )
        total_params     = sum(p.numel() for p in transformer_model.parameters())
        trainable_params = total_params
    else:
        tr_train_loader = _make_tr_loaders(ds["train"],      hf_tok, cfg.transformer.batch_size, cfg.data.max_seq_len_transformer, shuffle=True)
        tr_val_loader   = _make_tr_loaders(ds["validation"], hf_tok, cfg.transformer.batch_size, cfg.data.max_seq_len_transformer)

        if _ckpt_exists("transformer_full_best.pt"):
            log.info("PART 3 – Checkpoint found; skipping training, running eval only.")
            transformer_model = AutoModelForSequenceClassification.from_pretrained(
                cfg.transformer.model_name, num_labels=NUM_LABELS,
                ignore_mismatched_sizes=True,
            ).to(DEVICE)
            transformer_model.load_state_dict(
                torch.load(MODELS_DIR / "transformer_full_best.pt", map_location=DEVICE, weights_only=True),
                strict=False,
            )
            total_params     = sum(p.numel() for p in transformer_model.parameters())
            trainable_params = total_params
        else:
            set_seed(SEED)
            transformer_model, _, tr_history = train_transformer(
                tr_train_loader, tr_val_loader, tag="_full"
            )
            plot_training_curves(tr_history, model_tag="transformer_full")
            total_params     = tr_history["total_params"]
            trainable_params = tr_history["trainable_params"]

        tr_test_metrics = evaluate_transformer(
            transformer_model, tr_test_loader, tag="transformer_full"
        )

    _, tr_preds, tr_labels = tr_run_epoch(
        transformer_model, tr_test_loader, nn.CrossEntropyLoss(),
        None, None, training=False, desc="Transformer test eval",
    )
    plot_confusion_matrix(tr_labels, tr_preds, model_tag="transformer_full")
    print_transformer_explanation(total_params, trainable_params)

    transformer_results = {"Transformer": tr_test_metrics}

    # ══════════════════════════════════════════════════════════════════════════
    # PART 4 — LLM PROMPTING
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "="*60)
    log.info("PART 4 – LLM Prompting (%s)", cfg.llm.model_name)
    log.info("="*60)

    n           = cfg.llm.eval_samples
    test_texts  = ds["test"]["text"][:n]
    test_labels = ds["test"]["label"][:n]

    strategies      = ["zero_shot", "few_shot_3", "few_shot_8", "cot"]
    llm_results: dict[str, dict] = {}

    # LLM saves to llm_{strategy}_{n}_metrics.json (no "_test_" infix)
    def _llm_metrics_path(s: str) -> Path:
        return METRICS_DIR / f"llm_{s}_{n}_metrics.json"

    pending = [s for s in strategies if not _llm_metrics_path(s).exists()]

    # Load already-completed strategies from cache
    for s in strategies:
        path = _llm_metrics_path(s)
        if path.exists():
            with open(path) as f:
                llm_results[f"LLM-{s}"] = json.load(f)
            log.info("PART 4 – Strategy '%s' cached; skipping.", s)

    if pending:
        print_llm_explanation(cfg.llm.model_name)
        llm_model, llm_tok = load_llm()

        for strategy in pending:
            m, preds, prompts, raw = evaluate_llm_prompting(
                test_texts, test_labels, llm_model, llm_tok,
                strategy=strategy, tag=f"_{n}",
            )
            llm_results[f"LLM-{strategy}"] = m
            print_llm_examples(strategy, prompts, raw, preds, test_labels, n=5)
            plot_confusion_matrix(test_labels, preds, model_tag=f"llm_{strategy}")

        del llm_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        log.info("PART 4 – All LLM strategies cached; skipping model load.")

    # ══════════════════════════════════════════════════════════════════════════
    # PART 5 — DATA EFFICIENCY
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "="*60)
    log.info("PART 5 – Data Efficiency (500-example subset)")
    log.info("="*60)

    subset_ds = get_balanced_subset(ds, total_size=cfg.efficiency.subset_size)

    # ── Subset RNN ────────────────────────────────────────────────────────────
    sub_rnn_metrics = _load_metrics("rnn_lstm_subset")
    sub_rnn_test_loader = _make_rnn_loaders(subset_ds["test"], rnn_tok, cfg.rnn.batch_size)

    if sub_rnn_metrics is not None:
        log.info("PART 5 – RNN subset already evaluated; skipping.")
    else:
        sub_rnn_model = RNNClassifier(
            vocab_size=rnn_tok.vocab_size, pad_idx=rnn_tok.pad_idx, cell_type="LSTM"
        )
        if _ckpt_exists("rnn_lstm_subset_best.pt"):
            log.info("PART 5 – RNN subset checkpoint found; eval only.")
            sub_rnn_model.load_state_dict(torch.load(
                MODELS_DIR / "rnn_lstm_subset_best.pt", map_location=DEVICE, weights_only=True
            ))
        else:
            set_seed(SEED)
            sub_rnn_hist = train_rnn(
                sub_rnn_model,
                _make_rnn_loaders(subset_ds["train"],      rnn_tok, cfg.rnn.batch_size, shuffle=True),
                _make_rnn_loaders(subset_ds["validation"], rnn_tok, cfg.rnn.batch_size),
                cell_type="LSTM", tag="_subset",
            )
            plot_training_curves(sub_rnn_hist, model_tag="rnn_lstm_subset")

        sub_rnn_metrics = evaluate_rnn(sub_rnn_model, sub_rnn_test_loader, tag="rnn_lstm_subset")

    # ── Subset Transformer ────────────────────────────────────────────────────
    sub_tr_metrics = _load_metrics("transformer_subset")
    sub_tr_test_loader = _make_tr_loaders(
        subset_ds["test"], hf_tok, cfg.transformer.batch_size, cfg.data.max_seq_len_transformer
    )

    if sub_tr_metrics is not None:
        log.info("PART 5 – Transformer subset already evaluated; skipping.")
    else:
        if _ckpt_exists("transformer_subset_best.pt"):
            log.info("PART 5 – Transformer subset checkpoint found; eval only.")
            sub_tr_model = AutoModelForSequenceClassification.from_pretrained(
                cfg.transformer.model_name, num_labels=NUM_LABELS,
                ignore_mismatched_sizes=True,
            ).to(DEVICE)
            sub_tr_model.load_state_dict(
                torch.load(MODELS_DIR / "transformer_subset_best.pt", map_location=DEVICE, weights_only=True),
                strict=False,
            )
        else:
            set_seed(SEED)
            sub_tr_model, _, sub_tr_hist = train_transformer(
                _make_tr_loaders(subset_ds["train"],      hf_tok, cfg.transformer.batch_size, cfg.data.max_seq_len_transformer, shuffle=True),
                _make_tr_loaders(subset_ds["validation"], hf_tok, cfg.transformer.batch_size, cfg.data.max_seq_len_transformer),
                tag="_subset",
            )
            plot_training_curves(sub_tr_hist, model_tag="transformer_subset")

        sub_tr_metrics = evaluate_transformer(sub_tr_model, sub_tr_test_loader, tag="transformer_subset")

    # Efficiency comparison plot — test ACCURACY (assignment requirement)
    full_acc   = {
        "RNN-LSTM":    rnn_results["RNN-LSTM"]["accuracy"],
        "Transformer": tr_test_metrics["accuracy"],
        "LLM-zero":    llm_results["LLM-zero_shot"]["accuracy"],
    }
    subset_acc = {
        "RNN-LSTM":    sub_rnn_metrics["accuracy"],
        "Transformer": sub_tr_metrics["accuracy"],
        "LLM-zero":    llm_results["LLM-zero_shot"]["accuracy"],
    }
    plot_efficiency_comparison(full_acc, subset_acc)
    print_efficiency_discussion(full_acc, subset_acc)

    # ══════════════════════════════════════════════════════════════════════════
    # PART 6 — COMPARATIVE ANALYSIS
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "="*60)
    log.info("PART 6 – Comparative Analysis")
    log.info("="*60)

    all_results = {
        **rnn_results,
        **transformer_results,
        **llm_results,
    }

    print_summary_table(all_results)
    plot_comparison_bar(all_results, metric="accuracy",  title="Model Comparison – Accuracy",  filename="comparison_accuracy.png")
    plot_comparison_bar(all_results, metric="macro_f1",  title="Model Comparison – Macro F1",  filename="comparison_macro_f1.png")
    print_failure_modes(all_results)
    print_paradigm_recommendations()

    log.info("\nAll parts complete. Check outputs/ for plots, metrics, and models.")


if __name__ == "__main__":
    main()
