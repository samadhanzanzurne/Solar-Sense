# PowerShell helper — creates venv and installs all dependencies
# Usage: .\setup_venv.ps1
# Requires Python 3.10+

$ErrorActionPreference = "Stop"

Write-Host "==> Creating virtual environment..." -ForegroundColor Cyan
python -m venv .venv

Write-Host "==> Activating venv..." -ForegroundColor Cyan
& .\.venv\Scripts\Activate.ps1

Write-Host "==> Upgrading pip..." -ForegroundColor Cyan
python -m pip install --upgrade pip

Write-Host "==> Installing requirements (CPU packages + PyTorch CUDA 12.1)..." -ForegroundColor Cyan
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121

Write-Host "==> Done! Activate with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
