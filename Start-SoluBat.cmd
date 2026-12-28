@echo off
setlocal
cd /d "%~dp0"

if not defined SOLUBAT_PYTHON (
    where conda >nul 2>nul && (
        for /f "delims=" %%p in ('conda run -n SoluBat python -c "import sys; print(sys.executable)" 2^>nul') do set "SOLUBAT_PYTHON=%%p"
    )
)
if not defined SOLUBAT_PYTHON (
    if exist ".venv\Scripts\python.exe" set "SOLUBAT_PYTHON=%~dp0.venv\Scripts\python.exe"
)
if not defined SOLUBAT_PYTHON (
    where python >nul 2>nul && (
        python -c "import torch, numpy, esm" >nul 2>nul && set "SOLUBAT_PYTHON=python"
    )
)
if not defined SOLUBAT_PYTHON (
    where python >nul 2>nul || (
        echo Python 3.10+ is required. Please install Python and re-run Start-SoluBat.cmd.
        pause
        exit /b 1
    )
    echo Creating local virtual environment in .venv ...
    python -m venv .venv || (pause & exit /b 1)
    set "SOLUBAT_PYTHON=%~dp0.venv\Scripts\python.exe"
)

"%SOLUBAT_PYTHON%" -c "import torch, numpy, esm" >nul 2>nul
if errorlevel 1 (
    echo Installing dependencies from requirements.txt ...
    "%SOLUBAT_PYTHON%" -m pip install -r requirements.txt || (pause & exit /b 1)
)

"%SOLUBAT_PYTHON%" -B scripts\studio.py --open
if errorlevel 1 pause
