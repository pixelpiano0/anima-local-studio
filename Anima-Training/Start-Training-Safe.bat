@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set ANIMA_SKIP_BLOCKS=0
cd /d "%~dp0"
"%~dp0python\python.exe" -u "%~dp0training_runner.py"
pause
