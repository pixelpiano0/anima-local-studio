@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0training-ui\launch.ps1"
if errorlevel 1 pause
