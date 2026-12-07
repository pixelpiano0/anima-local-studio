param([switch]$NoBrowser)

$ErrorActionPreference = 'Stop'

$consoleDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectDir = Split-Path -Parent $consoleDir
$serverPy = Join-Path $consoleDir 'server.py'
$pythonCandidates = @(
    (Join-Path $projectDir 'Anima-Training\python\python.exe'),
    (Join-Path $projectDir 'ComfyUI-Local\ComfyUI_windows_portable\python_embeded\python.exe')
)
$pythonExe = $pythonCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
$logsDir = Join-Path $consoleDir 'logs'
$port = 8180
$address = "http://127.0.0.1:$port"
$healthUrl = "$address/api/health"

function Show-StartupError([string]$msg) {
    Write-Host $msg -ForegroundColor Red
    if (-not $NoBrowser) {
        try {
            Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
            [void][System.Windows.Forms.MessageBox]::Show($msg, 'Anima Local Studio 启动失败', 'OK', 'Error')
        } catch {}
    }
}

if (-not $pythonExe) {
    $errMsg = "找不到可用的本地 Python 运行时。`n请先双击项目根目录的「一键部署环境.bat」完成环境初始化。"
    Show-StartupError $errMsg
    throw $errMsg
}
if (-not (Test-Path -LiteralPath $serverPy)) {
    $errMsg = "找不到总控台后端脚本: $serverPy"
    Show-StartupError $errMsg
    throw $errMsg
}

New-Item -ItemType Directory -Force -Path $logsDir | Out-Null

function Test-ConsoleReady {
    try {
        $resp = Invoke-RestMethod -Uri $healthUrl -Method Get -TimeoutSec 2 -ErrorAction Stop
        return ($null -ne $resp -and $resp.product -eq 'anima-console')
    } catch {
        return $false
    }
}

$createdNew = $false
$acquired = $false
$mutex = New-Object System.Threading.Mutex($true, 'Local\AnimaConsoleStartup8180', [ref]$createdNew)
try {
    if ($createdNew) {
        $acquired = $true
    } else {
        $acquired = $mutex.WaitOne(15000)
    }

    if (-not (Test-ConsoleReady)) {
        $stdoutLog = Join-Path $logsDir 'console.stdout.log'
        $stderrLog = Join-Path $logsDir 'console.stderr.log'
        $psi = @{
            FilePath = $pythonExe
            ArgumentList = @('-u', $serverPy, '--port', "$port")
            WorkingDirectory = $consoleDir
            WindowStyle = 'Hidden'
            RedirectStandardOutput = $stdoutLog
            RedirectStandardError = $stderrLog
            PassThru = $true
        }
        Start-Process @psi | Out-Null

        $deadline = (Get-Date).AddSeconds(20)
        while ((Get-Date) -lt $deadline) {
            if (Test-ConsoleReady) { break }
            Start-Sleep -Milliseconds 250
        }
        if (-not (Test-ConsoleReady)) {
            $errMsg = "Anima 总控台未能在 20 秒内就绪，请检查日志: $stderrLog"
            Show-StartupError $errMsg
            throw $errMsg
        }
    }
} finally {
    if ($acquired) {
        try { $mutex.ReleaseMutex() } catch {}
    }
    $mutex.Dispose()
}

if (-not $NoBrowser) {
    $browserCandidates = @(
        "$env:ProgramFiles(x86)\Microsoft\Edge\Application\msedge.exe",
        "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe",
        "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
        "$env:ProgramFiles(x86)\Google\Chrome\Application\chrome.exe"
    )
    $appBrowser = $browserCandidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
    if ($appBrowser) {
        Start-Process -FilePath $appBrowser -ArgumentList @("--app=$address") | Out-Null
    } else {
        Start-Process -FilePath $address | Out-Null
    }
}
