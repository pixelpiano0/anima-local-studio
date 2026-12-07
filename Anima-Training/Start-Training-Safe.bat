@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set ANIMA_SKIP_BLOCKS=0
cd /d "%~dp0"
if not exist "%~dp0python\python.exe" (
    echo [Error] Missing Anima-Training\python\python.exe. Please run the root deployment wizard first.
    pause
    exit /b 1
)
"%~dp0python\python.exe" -u "%~dp0training_runner.py"
pause
