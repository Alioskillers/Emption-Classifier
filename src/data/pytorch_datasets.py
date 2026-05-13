"""
PyTorch Dataset wrappers for both the RNN tokeniser and the HuggingFace tokeniser.
"""

from __future__ import annotations

from typing import Dict, List

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from src.data.tokenizer_rnn import VocabTokenizer


class EmotionRNNDataset(Dataset):
    """
    Wraps a HuggingFace split and the custom VocabTokenizer.
    Returns (token_ids_tensor, label_tensor) pairs.
    """

    def __init__(self, hf_split, tokenizer: VocabTokenizer) -> None:
        self.texts  = hf_split["text"]
        self.labels = hf_split["label"]
        self.tok    = tokenizer

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ids = self.tok.encode(self.texts[idx])
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "label":     torch.tensor(self.labels[idx], dtype=torch.long),
        }


class EmotionTransformerDataset(Dataset):
    """
    Wraps a HuggingFace split and a HuggingFace tokeniser.
    Returns (input_ids, attention_mask, label) tensors.
    """

    def __init__(
        self,
        hf_split,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 128,
    ) -> None:
        self.texts     = hf_split["text"]
        self.labels    = hf_split["label"]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }
