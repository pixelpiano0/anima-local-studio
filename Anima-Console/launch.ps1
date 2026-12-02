param([switch]$NoBrowser)

$ErrorActionPreference = 'Stop'

$consoleDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectDir = Split-Path -Parent $consoleDir
$serverPy = Join-Path $consoleDir 'server.py'
$pythonExe = Join-Path $projectDir 'Anima-Training\python\python.exe'
$logsDir = Join-Path $consoleDir 'logs'
$port = 8180
$address = "http://127.0.0.1:$port"
$healthUrl = "$address/api/health"

if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw "找不到 Python 运行时: $pythonExe"
}
if (-not (Test-Path -LiteralPath $serverPy)) {
    throw "找不到总控台后端脚本: $serverPy"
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
            throw "Anima 总控台未能在 20 秒内就绪，请检查日志: $stderrLog"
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
