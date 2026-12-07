# SolarSense PowerShell Launcher
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "          SolarSense - Launching Application            " -ForegroundColor Yellow
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Activate venv if present
$venvPath = Join-Path $PSScriptRoot ".venv\Scripts\Activate.ps1"
if (Test-Path $venvPath) {
    Write-Host "[1/3] Activating Python virtual environment..." -ForegroundColor Green
    & $venvPath
} else {
    Write-Host "[1/3] Using current Python environment..." -ForegroundColor DarkGray
}

# 2. Start FastAPI Backend in a new window
Write-Host "[2/3] Starting FastAPI Backend on http://localhost:8000 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PSScriptRoot'; python -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000 --reload"

# 3. Start React Frontend in a new window
Write-Host "[3/3] Starting React Frontend on http://localhost:5173 ..." -ForegroundColor Green
$frontendDir = Join-Path $PSScriptRoot "solarsense"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$frontendDir'; npm run dev -- --host 127.0.0.1 --port 5173"

Write-Host ""
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host " SolarSense is running!" -ForegroundColor Green
Write-Host " - Frontend: http://localhost:5173" -ForegroundColor Yellow
Write-Host " - Backend API: http://localhost:8000" -ForegroundColor Yellow
Write-Host " - API Docs: http://localhost:8000/docs" -ForegroundColor Yellow
Write-Host "========================================================" -ForegroundColor Cyan
