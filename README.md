# Emotion Classification: Comparative Analysis of Learning Paradigms

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey)

A production-quality Python project that benchmarks three fundamentally different text-classification paradigms — a from-scratch bidirectional LSTM, fine-tuned DistilBERT, and zero/few-shot/CoT prompting with a small instruction-tuned LLM — on the [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) dataset (6 emotion classes: sadness, joy, love, anger, fear, surprise). The project includes an additional data-efficiency experiment that retrains both neural models on only 500 examples to quantify how much labelled data each paradigm truly needs.

---

## Results

| Model | Accuracy | Macro F1 | Paradigm |
|---|---|---|---|
| RNN – LSTM (full data) | **0.926** | **0.879** | Trained from scratch |
| RNN – GRU (full data) | 0.931 | 0.888 | Trained from scratch |
| DistilBERT fine-tuned | **0.918** | **0.869** | Transfer learning |
| LLM – zero-shot | — | — | Prompting (no training) |
| LLM – few-shot (3) | — | — | Prompting (no training) |
| LLM – few-shot (8) | — | — | Prompting (no training) |
| LLM – Chain-of-Thought | — | — | Prompting (no training) |

> LLM results are written to `outputs/metrics/` after the first run and will appear in the table on re-runs.  
> The LLM model used is `Qwen/Qwen2.5-0.5B-Instruct` (configurable in `src/config/config.py`).

---

## Project Structure

```
Emotion Classifier/
├── main.py                     # Full pipeline orchestration
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── scripts/
│   ├── setup_env.sh            # Linux/macOS bootstrap
│   ├── setup_env.bat           # Windows bootstrap
│   ├── run_all.sh              # One-command Linux/macOS run
│   └── run_all.bat             # One-command Windows run
├── src/
│   ├── config/
│   │   └── config.py           # All hyperparameters and paths
│   ├── data/
│   │   ├── dataset_loader.py   # HuggingFace dataset helpers
│   │   ├── pytorch_datasets.py # RNN and Transformer Dataset classes
│   │   └── tokenizer_rnn.py    # Custom word-level tokenizer
│   ├── models/
│   │   └── rnn_model.py        # Bidirectional LSTM/GRU classifier
│   ├── training/
│   │   ├── train_rnn.py        # RNN training loop + early stopping
│   │   └── train_transformer.py # Transformer fine-tuning loop
│   ├── evaluation/
│   │   ├── analysis.py         # Summary tables and textual analysis
│   │   └── plots.py            # All matplotlib/seaborn visualisations
│   ├── prompting/
│   │   └── llm_prompting.py    # LLM loading and prompt strategies
│   └── utils/
│       ├── checkpoint.py       # save_checkpoint / load_checkpoint
│       ├── logger.py           # Project-wide logger
│       ├── metrics_utils.py    # compute_metrics, save_metrics, Timer
│       └── seed.py             # Reproducibility seed helper
└── outputs/                    # Created automatically on first run
    ├── plots/                  # Training curves, EDA, comparison bars
    ├── confusion_matrices/     # Per-model confusion matrix PNGs
    ├── metrics/                # JSON metric files
    ├── models/                 # Saved .pt checkpoints
    └── run.log                 # Full run log
```

---

## Prerequisites

- **Python 3.11+** (3.12 and 3.14 also tested)
- **pip** 23+
- Internet access on first run (HuggingFace dataset and model downloads)
- *(Recommended)* NVIDIA GPU with CUDA 11.8+, or Apple Silicon with MPS — see [GPU Support](#gpu-support)

---

## Setup

### Linux / macOS

```bash
bash scripts/setup_env.sh
```

### Windows

```cmd
scripts\setup_env.bat
```

Both scripts will:
1. Verify Python 3.11+
2. Create a `.venv` virtual environment
3. Upgrade pip
4. Install all dependencies from `requirements.txt`

### Manual install (any OS)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## How to Run

### Full pipeline (recommended)

```bash
# Activate your virtual environment first
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Linux/macOS convenience script
bash scripts/run_all.sh

# Windows convenience script
scripts\run_all.bat

# Or call Python directly
python main.py
```

The pipeline is **resumable**: each part checks for existing metric JSON files and model checkpoints before running. Re-running after an interruption skips already-completed work automatically.

### Individual parts from Python

```python
# Load and inspect the dataset
from src.data import load_emotion_dataset, inspect_dataset
ds = load_emotion_dataset()
stats = inspect_dataset(ds)

# Train only the RNN
from src.data import build_rnn_tokenizer, EmotionRNNDataset
from src.models import RNNClassifier
from src.training import train_rnn, evaluate_rnn
```

---

## Configuration

All hyperparameters live in `src/config/config.py`. Edit that file to change any setting before running.

| Setting | Default | Description |
|---|---|---|
| `cfg.rnn.cell_type` | `"LSTM"` | RNN cell type: `"LSTM"` or `"GRU"` |
| `cfg.rnn.embedding_dim` | `128` | Word embedding size |
| `cfg.rnn.hidden_dim` | `256` | RNN hidden state size |
| `cfg.rnn.num_layers` | `2` | Number of stacked RNN layers |
| `cfg.rnn.bidirectional` | `True` | Use bidirectional RNN |
| `cfg.rnn.num_epochs` | `15` | Max training epochs (early stopping applies) |
| `cfg.rnn.learning_rate` | `1e-3` | Adam learning rate |
| `cfg.rnn.patience` | `4` | Early-stopping patience (epochs) |
| `cfg.transformer.model_name` | `"distilbert-base-uncased"` | Any HuggingFace sequence-classification model |
| `cfg.transformer.num_epochs` | `3` | Fine-tuning epochs |
| `cfg.transformer.learning_rate` | `2e-5` | AdamW learning rate |
| `cfg.llm.model_name` | `"Qwen/Qwen2.5-0.5B-Instruct"` | HuggingFace model ID for prompting |
| `cfg.llm.eval_samples` | `200` | Number of test samples evaluated with LLM |
| `cfg.llm.use_4bit` | `False` | Enable 4-bit quantisation (requires `bitsandbytes`) |
| `cfg.efficiency.subset_size` | `500` | Balanced examples used in the data-efficiency experiment |
| `cfg.data.max_seq_len_transformer` | `128` | Max token length for the Transformer tokenizer |
| `SEED` | `42` | Global random seed (set in `config.py`) |

---

## Expected Outputs

After a complete run `outputs/` will contain:

```
outputs/
├── plots/
│   ├── class_distribution_train.png
│   ├── text_length_train.png
│   ├── training_curves_rnn_lstm.png
│   ├── training_curves_rnn_gru.png          # if GRU was run
│   ├── training_curves_transformer_full.png
│   ├── training_curves_rnn_lstm_subset.png
│   ├── training_curves_transformer_subset.png
│   ├── comparison_accuracy.png
│   ├── comparison_macro_f1.png
│   └── data_efficiency.png
├── confusion_matrices/
│   ├── cm_rnn_lstm.png
│   ├── cm_rnn_gru.png
│   ├── cm_transformer_full.png
│   ├── cm_llm_zero_shot.png
│   ├── cm_llm_few_shot_3.png
│   ├── cm_llm_few_shot_8.png
│   └── cm_llm_cot.png
├── metrics/
│   ├── rnn_lstm_test_metrics.json
│   ├── rnn_gru_test_metrics.json
│   ├── transformer_full_test_metrics.json
│   ├── llm_zero_shot_200_metrics.json
│   ├── llm_few_shot_3_200_metrics.json
│   ├── llm_few_shot_8_200_metrics.json
│   └── llm_cot_200_metrics.json
└── models/
    ├── rnn_lstm_lstm_best.pt
    ├── rnn_gru_gru_best.pt
    └── transformer_full_best.pt
```

---

## GPU Support

The device is selected automatically in `src/config/config.py` with the following priority:

1. **CUDA** (NVIDIA GPU) — fastest; recommended for Transformer fine-tuning
2. **MPS** (Apple Silicon) — good performance on M-series Macs
3. **CPU** — always available; fine for evaluation, slow for training

```python
import torch
print(torch.cuda.is_available())          # True on CUDA systems
print(torch.backends.mps.is_available())  # True on Apple Silicon
```

**CUDA tips:**
- Use CUDA 11.8+ with the matching PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/).
- For the LLM part, enable 4-bit quantisation (`cfg.llm.use_4bit = True`) to keep VRAM under 6 GB.

**MPS tips:**
- MPS is supported on macOS 12.3+ with an M1/M2/M3/M4 chip.
- `pin_memory` is disabled automatically on MPS (handled in `config.py`).
- If you encounter MPS-related errors, set `PYTORCH_ENABLE_MPS_FALLBACK=1` before running.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: bitsandbytes` | `pip install bitsandbytes` or set `cfg.llm.use_4bit = False` |
| CUDA out-of-memory during LLM | Reduce `cfg.llm.eval_samples`, set `cfg.llm.use_4bit = True`, or use a smaller LLM |
| CUDA out-of-memory during Transformer fine-tuning | Reduce `cfg.transformer.batch_size` (try 16 or 8) |
| Slow training without GPU | Reduce `cfg.rnn.num_epochs` / `cfg.transformer.num_epochs`; use `cfg.llm.eval_samples = 50` |
| HuggingFace model download fails | Check internet connection; set `HF_HUB_OFFLINE=1` if models are already cached |
| `RuntimeError: CUDA error: device-side assert` | Restart Python and re-run; verify `NUM_LABELS = 6` in `config.py` matches your checkpoint |
| MPS kernel errors on Apple Silicon | `export PYTORCH_ENABLE_MPS_FALLBACK=1` before running |
| Metrics JSON exists but model is missing | Delete the stale JSON in `outputs/metrics/` to force a fresh training + eval run |
| `FutureWarning: weights_only` | Already fixed — all `torch.load` calls use `weights_only=True` |

---

## Acknowledgements

- **Dataset**: [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) — Elvis Saravia et al., a Twitter-derived emotion dataset with 6 classes.
- **Transformer backbone**: [`distilbert-base-uncased`](https://huggingface.co/distilbert-base-uncased) — DistilBERT, Sanh et al. (2019), a distilled version of BERT that is 40% smaller and 60% faster while retaining 97% of BERT's language understanding.
- **LLM**: [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) — Alibaba Cloud's compact instruction-tuned model, suitable for prompting experiments without large GPU requirements.
- **Libraries**: [PyTorch](https://pytorch.org/), [HuggingFace Transformers](https://github.com/huggingface/transformers), [HuggingFace Datasets](https://github.com/huggingface/datasets), [scikit-learn](https://scikit-learn.org/), [matplotlib](https://matplotlib.org/), [seaborn](https://seaborn.pydata.org/).
