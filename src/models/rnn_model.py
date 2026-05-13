"""
Part 2 – From-scratch RNN classifier.

Supports both LSTM and GRU with:
  - learned word embeddings
  - 1–2 bidirectional recurrent layers
  - dropout regularisation
  - linear classification head
"""

from __future__ import annotations

import torch
import torch.nn as nn
from src.config import cfg, NUM_LABELS


class RNNClassifier(nn.Module):
    """
    Bidirectional LSTM / GRU text classifier.

    Architecture:
      Embedding → Recurrent layers (dropout between) → Global max-pool → Linear
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int  = cfg.rnn.embedding_dim,
        hidden_dim: int     = cfg.rnn.hidden_dim,
        num_layers: int     = cfg.rnn.num_layers,
        dropout: float      = cfg.rnn.dropout,
        cell_type: str      = cfg.rnn.cell_type,
        bidirectional: bool = cfg.rnn.bidirectional,
        pad_idx: int        = 0,
        num_classes: int    = NUM_LABELS,
    ) -> None:
        super().__init__()

        self.cell_type     = cell_type.upper()
        self.bidirectional = bidirectional
        self.hidden_dim    = hidden_dim
        self.num_layers    = num_layers

        # ── Embedding ────────────────────────────────────────────────────────
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=pad_idx
        )

        # ── Recurrent layers ─────────────────────────────────────────────────
        rnn_cls = nn.LSTM if self.cell_type == "LSTM" else nn.GRU
        self.rnn = rnn_cls(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
            batch_first=True,
        )

        # ── Dropout after recurrent layer ────────────────────────────────────
        self.dropout = nn.Dropout(dropout)

        # ── Classifier head ──────────────────────────────────────────────────
        direction_factor = 2 if bidirectional else 1
        self.classifier = nn.Linear(hidden_dim * direction_factor, num_classes)

    # ── Forward ─────────────────────────────────────────────────────────────

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (batch, seq_len) int tensor

        Returns:
            logits: (batch, num_classes) float tensor
        """
        # (batch, seq_len, embedding_dim)
        embedded = self.dropout(self.embedding(input_ids))

        if self.cell_type == "LSTM":
            output, (hidden, _) = self.rnn(embedded)
        else:
            output, hidden = self.rnn(embedded)

        # Global max-pool over time dimension → (batch, hidden*directions)
        # More robust than just taking the last hidden state
        pooled, _ = output.max(dim=1)
        pooled = self.dropout(pooled)

        return self.classifier(pooled)

    # ── Convenience ─────────────────────────────────────────────────────────

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
