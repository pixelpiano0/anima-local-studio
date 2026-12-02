@echo off
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%~dp0Anima-Console\launch.ps1"
exit /b %ERRORLEVEL%
