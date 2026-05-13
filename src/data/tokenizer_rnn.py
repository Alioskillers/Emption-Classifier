"""
Part 1 – Custom vocabulary-based tokeniser for the RNN models.

Builds a word-level vocabulary from the training corpus and provides
encode / decode utilities used by the PyTorch Dataset classes.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import List, Dict, Optional

from datasets import DatasetDict

from src.config import cfg
from src.utils import get_logger

log = get_logger(__name__)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


class VocabTokenizer:
    """
    Simple whitespace + punctuation tokeniser with a frequency-filtered vocab.

    Usage:
        tok = VocabTokenizer()
        tok.build_vocab(train_texts)
        ids = tok.encode("I am so happy!")
    """

    def __init__(
        self,
        max_seq_len: int = cfg.data.max_seq_len_rnn,
        min_freq: int = cfg.data.min_freq,
    ) -> None:
        self.max_seq_len = max_seq_len
        self.min_freq    = min_freq

        self.word2idx: Dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self.idx2word: Dict[int, str] = {0: PAD_TOKEN, 1: UNK_TOKEN}
        self._built = False

    # ── Tokenisation ────────────────────────────────────────────────────────

    @staticmethod
    def _tokenise(text: str) -> List[str]:
        """Lowercase + split on whitespace and punctuation."""
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        return text.split()

    # ── Vocabulary construction ──────────────────────────────────────────────

    def build_vocab(self, texts: List[str]) -> None:
        """Build word→index mapping from a list of training texts."""
        counter: Counter = Counter()
        for text in texts:
            counter.update(self._tokenise(text))

        for word, freq in counter.items():
            if freq >= self.min_freq:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx]  = word

        self._built = True
        log.info("Vocabulary built: %d tokens (min_freq=%d)", len(self.word2idx), self.min_freq)

    # ── Encode / decode ──────────────────────────────────────────────────────

    def encode(self, text: str) -> List[int]:
        """Convert text → padded/truncated list of token IDs."""
        if not self._built:
            raise RuntimeError("Call build_vocab() before encode().")
        tokens = self._tokenise(text)[: self.max_seq_len]
        ids    = [self.word2idx.get(t, self.word2idx[UNK_TOKEN]) for t in tokens]
        # Pad to max_seq_len
        ids += [self.word2idx[PAD_TOKEN]] * (self.max_seq_len - len(ids))
        return ids

    def decode(self, ids: List[int]) -> str:
        return " ".join(self.idx2word.get(i, UNK_TOKEN) for i in ids)

    # ── Convenience ─────────────────────────────────────────────────────────

    @property
    def vocab_size(self) -> int:
        return len(self.word2idx)

    @property
    def pad_idx(self) -> int:
        return self.word2idx[PAD_TOKEN]


def build_rnn_tokenizer(ds: DatasetDict) -> VocabTokenizer:
    """Fit a VocabTokenizer on the training split and return it."""
    tok = VocabTokenizer()
    tok.build_vocab(ds["train"]["text"])
    return tok
