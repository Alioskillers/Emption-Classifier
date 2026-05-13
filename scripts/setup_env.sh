#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# setup_env.sh  –  Linux / macOS environment bootstrap
# Usage: bash scripts/setup_env.sh
# ─────────────────────────────────────────────────────────────
set -e

VENV_DIR=".venv"
PYTHON=${PYTHON:-python3}

echo "=================================================="
echo " Emotion Classification – Environment Setup"
echo "=================================================="

# 1. Check Python version
PY_VERSION=$($PYTHON -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "[INFO] Python version: $PY_VERSION"

MAJOR=$(echo $PY_VERSION | cut -d. -f1)
MINOR=$(echo $PY_VERSION | cut -d. -f2)
if [ "$MAJOR" -lt 3 ] || { [ "$MAJOR" -eq 3 ] && [ "$MINOR" -lt 11 ]; }; then
  echo "[ERROR] Python 3.11+ required. Found $PY_VERSION"
  exit 1
fi

# 2. Create venv if missing
if [ ! -d "$VENV_DIR" ]; then
  echo "[INFO] Creating virtual environment at $VENV_DIR …"
  $PYTHON -m venv "$VENV_DIR"
  echo "[INFO] Virtual environment created."
else
  echo "[INFO] Virtual environment already exists at $VENV_DIR."
fi

# 3. Activate venv
source "$VENV_DIR/bin/activate"
echo "[INFO] Virtual environment activated."

# 4. Upgrade pip
echo "[INFO] Upgrading pip …"
pip install --upgrade pip --quiet

# 5. Install dependencies
echo "[INFO] Installing requirements.txt …"
pip install -r requirements.txt

echo ""
echo "=================================================="
echo " Setup complete!  To activate manually run:"
echo "   source $VENV_DIR/bin/activate"
echo "=================================================="
