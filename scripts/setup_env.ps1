<#
.SYNOPSIS
    Windows PowerShell environment setup script for Multi-Model GPU Inference with Fair Scheduling.
.DESCRIPTION
    Creates a Python virtual environment (.venv), activates it, installs dependencies,
    verifies OpenVINO and detects available execution devices.
#>

$ErrorActionPreference = "Stop"

Write-Host "=== Multi-Model GPU Inference with Fair Scheduling: Setup ===" -ForegroundColor Cyan

if (-Not (Test-Path ".venv")) {
    Write-Host "[1/5] Creating virtual environment (.venv)..." -ForegroundColor Yellow
    python -m venv .venv
} else {
    Write-Host "[1/5] Virtual environment (.venv) already exists." -ForegroundColor Green
}

Write-Host "[2/5] Activating virtual environment..." -ForegroundColor Yellow
. .\.venv\Scripts\Activate.ps1

Write-Host "[3/5] Upgrading pip and installing requirements..." -ForegroundColor Yellow
python -m pip install --upgrade pip
pip install -r requirements.txt

Write-Host "[4/5] Verifying OpenVINO installation and detecting devices..." -ForegroundColor Yellow
python -c "import openvino as ov; core = ov.Core(); print('OpenVINO Version:', ov.__version__); print('Available Devices:', core.available_devices)"

Write-Host "[5/5] Setup complete. Next commands:" -ForegroundColor Green
Write-Host "  Run tests:       pytest"
Write-Host "  Run experiments: python experiments/run_all_experiments.py"
Write-Host "  Run dashboard:   python -m streamlit run dashboard/app.py"
