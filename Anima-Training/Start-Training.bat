@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
"%~dp0python\python.exe" -u "%~dp0training_runner.py"
pause
