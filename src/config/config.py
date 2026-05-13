"""
Central configuration for the Emotion Classification project.
All hyperparameters, paths, and model settings live here so that
every other module imports from a single source of truth.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import torch


# ── Root paths ──────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR        = ROOT_DIR / "data"
OUTPUTS_DIR     = ROOT_DIR / "outputs"
PLOTS_DIR       = OUTPUTS_DIR / "plots"
CM_DIR          = OUTPUTS_DIR / "confusion_matrices"
METRICS_DIR     = OUTPUTS_DIR / "metrics"
MODELS_DIR      = OUTPUTS_DIR / "models"

# Create all output directories at import time
for _d in [DATA_DIR, PLOTS_DIR, CM_DIR, METRICS_DIR, MODELS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ── Device ───────────────────────────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# pin_memory only works on CUDA; MPS and CPU must leave it False
PIN_MEMORY: bool = DEVICE.type == "cuda"

# ── Emotion labels (dair-ai/emotion) ─────────────────────────────────────────
LABEL_NAMES: List[str] = ["sadness", "joy", "love", "anger", "fear", "surprise"]
NUM_LABELS: int = len(LABEL_NAMES)

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED: int = 42


# ── Dataset ──────────────────────────────────────────────────────────────────
@dataclass
class DataConfig:
    dataset_name: str = "dair-ai/emotion"
    max_seq_len_rnn: int = 128          # max tokens for RNN vocab
    max_seq_len_transformer: int = 128  # max tokens for HF tokenizer
    min_freq: int = 2                   # min word frequency for RNN vocab


# ── RNN ───────────────────────────────────────────────────────────────────────
@dataclass
class RNNConfig:
    cell_type: str = "LSTM"        # "LSTM" or "GRU"
    embedding_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = True

    # Training
    batch_size: int = 64
    num_epochs: int = 15
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 4              # early-stopping patience
    grad_clip: float = 1.0


# ── Transformer ───────────────────────────────────────────────────────────────
@dataclass
class TransformerConfig:
    model_name: str = "distilbert-base-uncased"
    batch_size: int = 32
    num_epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    patience: int = 3


# ── LLM Prompting ─────────────────────────────────────────────────────────────
@dataclass
class LLMConfig:
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    use_4bit: bool = False
    max_new_tokens: int = 16
    temperature: float = 0.1
    # How many test samples to run
    eval_samples: int = 200


# ── Data-efficiency experiment ────────────────────────────────────────────────
@dataclass
class EfficiencyConfig:
    subset_size: int = 500   # balanced examples total


# ── Aggregated config object ─────────────────────────────────────────────────
@dataclass
class Config:
    data: DataConfig        = field(default_factory=DataConfig)
    rnn: RNNConfig          = field(default_factory=RNNConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    llm: LLMConfig          = field(default_factory=LLMConfig)
    efficiency: EfficiencyConfig = field(default_factory=EfficiencyConfig)


# Singleton – import this everywhere
cfg = Config()
