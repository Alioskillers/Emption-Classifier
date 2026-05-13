#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# run_all.sh  –  Run the full pipeline (Linux / macOS)
# Usage: bash scripts/run_all.sh
# ─────────────────────────────────────────────────────────────
set -e

VENV_DIR=".venv"

if [ ! -d "$VENV_DIR" ]; then
  echo "[INFO] Virtual environment not found – running setup first …"
  bash scripts/setup_env.sh
fi

source "$VENV_DIR/bin/activate"
echo "[INFO] Running full pipeline …"
python main.py
echo "[INFO] Pipeline complete. Check outputs/ for results."
