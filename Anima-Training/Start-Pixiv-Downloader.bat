@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0pixiv-downloader\launch.ps1" %*
if errorlevel 1 pause
