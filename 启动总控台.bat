@echo off
setlocal
chcp 65001 >nul
set "ROOT=%~dp0"
cd /d "%ROOT%"

if not exist "%ROOT%Anima-Training\python\python.exe" (
    if not exist "%ROOT%ComfyUI-Local\ComfyUI_windows_portable\python_embeded\python.exe" (
        if exist "%ROOT%scripts\setup_studio.ps1" (
            powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\setup_studio.ps1"
            pause
            exit /b %ERRORLEVEL%
        )
    )
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%ROOT%Anima-Console\launch.ps1"
if errorlevel 1 (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%Anima-Console\launch.ps1"
    pause
    exit /b 1
)
exit /b 0
