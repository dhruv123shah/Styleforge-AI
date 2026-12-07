@echo off
setlocal EnableExtensions
title StyleForge AI - Launcher
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
set "PORT=5000"

if not exist "%PY%" (
    echo The app isn't installed yet. Double-click install.bat first.
    pause
    exit /b 1
)

echo Stopping any copy of the app that is already running...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }" >nul 2>&1

echo Starting StyleForge AI (loading the AI models)...
start "StyleForge AI - close this window to stop" cmd /k "cd /d "%~dp0NST_Code" && "%PY%" app.py"

set /a TRIES=0
:wait_app
set /a TRIES+=1
powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:%PORT%/ | Out-Null; exit 0 } catch { exit 1 }" >nul 2>&1
if not errorlevel 1 goto app_up
if %TRIES% GEQ 60 goto app_up
timeout /t 2 /nobreak >nul
goto wait_app

:app_up
start "" http://localhost:%PORT%
echo.
echo The app is open at http://localhost:%PORT%
echo To stop it, close the "StyleForge AI" window.
timeout /t 10 >nul
