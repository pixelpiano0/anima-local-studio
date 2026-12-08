@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "ANIMA_SETUP_PS1=%~dp0scripts\setup_studio.ps1"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$p=$env:ANIMA_SETUP_PS1; if($p -and (Test-Path -LiteralPath $p)){$b=[System.IO.File]::ReadAllBytes($p); if($b.Length -lt 3 -or $b[0] -ne 0xEF -or $b[1] -ne 0xBB -or $b[2] -ne 0xBF){[System.IO.File]::WriteAllBytes($p,[byte[]]@(0xEF,0xBB,0xBF)+$b)}}"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_studio.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"
echo.
pause
exit /b %EXIT_CODE%
