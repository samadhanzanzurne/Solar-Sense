@echo off
title SolarSense Launcher
echo ========================================================
echo           SolarSense - Launching Application
echo ========================================================
echo.

REM 1. Activate Python virtual environment if it exists
if exist ".venv\Scripts\activate.bat" (
    echo [1/3] Activating Python virtual environment...
    call .venv\Scripts\activate.bat
) else (
    echo [1/3] Using global Python environment...
)

REM 2. Start FastAPI Backend in a background window
echo [2/3] Starting FastAPI Backend on http://localhost:8000 ...
start "SolarSense Backend (Port 8000)" cmd /k "python -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000 --reload"

REM 3. Start React Frontend
echo [3/3] Starting React Frontend on http://localhost:5173 ...
cd solarsense
start "SolarSense Frontend (Port 5173)" cmd /k "npm run dev -- --host 127.0.0.1 --port 5173"
cd ..

echo.
echo ========================================================
echo  SolarSense is running!
echo  - Frontend: http://localhost:5173
echo  - Backend API: http://localhost:8000
echo  - API Docs: http://localhost:8000/docs
echo ========================================================
echo.
pause
