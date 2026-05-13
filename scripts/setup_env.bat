@echo off
REM ─────────────────────────────────────────────────────────────
REM setup_env.bat  –  Windows environment bootstrap
REM Usage: scripts\setup_env.bat
REM ─────────────────────────────────────────────────────────────

SET VENV_DIR=.venv

echo ==================================================
echo  Emotion Classification – Environment Setup
echo ==================================================

REM 1. Check Python
python --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo [ERROR] Python not found on PATH. Install Python 3.11+ first.
    exit /b 1
)

FOR /F "tokens=2" %%V IN ('python --version 2^>^&1') DO SET PY_VERSION=%%V
echo [INFO] Python version: %PY_VERSION%

REM 2. Create venv if missing
IF NOT EXIST "%VENV_DIR%\Scripts\activate.bat" (
    echo [INFO] Creating virtual environment at %VENV_DIR% ...
    python -m venv %VENV_DIR%
    echo [INFO] Virtual environment created.
) ELSE (
    echo [INFO] Virtual environment already exists at %VENV_DIR%.
)

REM 3. Activate venv
call %VENV_DIR%\Scripts\activate.bat
echo [INFO] Virtual environment activated.

REM 4. Upgrade pip
echo [INFO] Upgrading pip ...
python -m pip install --upgrade pip --quiet

REM 5. Install dependencies
echo [INFO] Installing requirements.txt ...
pip install -r requirements.txt

echo.
echo ==================================================
echo  Setup complete!  To activate manually run:
echo    %VENV_DIR%\Scripts\activate
echo ==================================================
