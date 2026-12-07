param([switch]$NoBrowser)

$ErrorActionPreference = 'Stop'
$appDirectory = $PSScriptRoot
$pythonPath = Join-Path (Split-Path -Parent $appDirectory) 'python\python.exe'
$address = 'http://127.0.0.1:8191'
$product = 'anima-prompt-library'
$runtimeDirectory = Join-Path $appDirectory 'runtime'
$launchMutex = $null
$mutexHeld = $false

function Get-PromptLibraryHealth {
    try { return Invoke-RestMethod -Uri "$address/api/health" -TimeoutSec 1 }
    catch { return $null }
}

try {
    New-Item -ItemType Directory -Path $runtimeDirectory -Force | Out-Null
    $launchMutex = New-Object System.Threading.Mutex($false, 'Local\AnimaPromptLibraryLauncher8191')
    try { $mutexHeld = $launchMutex.WaitOne(15000) }
    catch [System.Threading.AbandonedMutexException] { $mutexHeld = $true }
    if (-not $mutexHeld) { throw 'Another prompt-library launcher is busy. Please try again shortly.' }

    $health = Get-PromptLibraryHealth
    if ($health -and $health.product -ne $product) {
        throw 'Port 8191 is being used by another application.'
    }
    if (-not $health) {
        if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) { throw "Python was not found: $pythonPath" }
        $serverPath = Join-Path $appDirectory 'server.py'
        if (-not (Test-Path -LiteralPath $serverPath -PathType Leaf)) { throw "Server was not found: $serverPath" }
        $env:PYTHONUTF8 = '1'
        $serverProcess = Start-Process -FilePath $pythonPath -ArgumentList @('-u', ('"' + $serverPath + '"')) -WorkingDirectory $appDirectory -WindowStyle Hidden -RedirectStandardOutput (Join-Path $runtimeDirectory 'server.stdout.log') -RedirectStandardError (Join-Path $runtimeDirectory 'server.stderr.log') -PassThru
        for ($attempt = 0; $attempt -lt 30; $attempt++) {
            Start-Sleep -Milliseconds 500
            $health = Get-PromptLibraryHealth
            if ($health -and $health.product -eq $product) { break }
            $serverProcess.Refresh()
            if ($serverProcess.HasExited) { throw 'The prompt library could not start. Check prompt-library/runtime/server.stderr.log.' }
        }
    }
    if (-not $health -or $health.product -ne $product) {
        throw 'The prompt library did not become ready. Check prompt-library/runtime/server.stderr.log.'
    }
    if (-not $NoBrowser) { Start-Process -FilePath $address }
}
catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
finally {
    if ($mutexHeld -and $launchMutex) { $launchMutex.ReleaseMutex() }
    if ($launchMutex) { $launchMutex.Dispose() }
}
