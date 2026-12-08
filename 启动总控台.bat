@echo off
setlocal
chcp 65001 >nul
set "ROOT=%~dp0"
cd /d "%ROOT%"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "foreach($rel in @('scripts\setup_studio.ps1','Anima-Console\launch.ps1')){$p=Join-Path $env:ROOT $rel; if(Test-Path -LiteralPath $p){$b=[System.IO.File]::ReadAllBytes($p); if($b.Length -lt 3 -or $b[0] -ne 0xEF -or $b[1] -ne 0xBB -or $b[2] -ne 0xBF){[System.IO.File]::WriteAllBytes($p,[byte[]]@(0xEF,0xBB,0xBF)+$b)}}}"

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
