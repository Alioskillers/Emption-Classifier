@echo off
REM ─────────────────────────────────────────────────────────────
REM run_all.bat  –  Run the full pipeline (Windows)
REM Usage: scripts\run_all.bat
REM ─────────────────────────────────────────────────────────────

SET VENV_DIR=.venv

IF NOT EXIST "%VENV_DIR%\Scripts\activate.bat" (
    echo [INFO] Virtual environment not found – running setup first ...
    call scripts\setup_env.bat
)

call %VENV_DIR%\Scripts\activate.bat
echo [INFO] Running full pipeline ...
python main.py
echo [INFO] Pipeline complete. Check outputs\ for results.
