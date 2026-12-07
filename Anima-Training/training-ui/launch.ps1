param([switch]$NoBrowser)

$ErrorActionPreference = 'Stop'
$appDirectory = $PSScriptRoot
$trainingRoot = Split-Path -Parent $appDirectory
$pythonPath = Join-Path $trainingRoot 'python\python.exe'
$scratchDir = Join-Path $trainingRoot 'scratch'
$address = 'http://127.0.0.1:8189'

function Get-TrainingHealth {
    try { return Invoke-RestMethod -Uri "$address/api/health" -TimeoutSec 2 }
    catch { return $null }
}

try {
    $health = Get-TrainingHealth
    if ($health -and $health.product -ne 'anima-training-ui') {
        throw 'Port 8189 is being used by another application.'
    }
    if (-not $health) {
        if (-not (Test-Path -LiteralPath $pythonPath)) { throw "Python was not found: $pythonPath" }
        $env:PYTHONUTF8 = '1'
        $env:TEMP = $scratchDir
        $env:TMP = $scratchDir
        $serverProcess = Start-Process -FilePath $pythonPath -ArgumentList @('-u', ('"' + (Join-Path $appDirectory 'server.py') + '"'), '--port', '8189') -WorkingDirectory $appDirectory -WindowStyle Hidden -RedirectStandardOutput (Join-Path $appDirectory 'server.stdout.log') -RedirectStandardError (Join-Path $appDirectory 'server.stderr.log') -PassThru
        for ($attempt = 0; $attempt -lt 60; $attempt++) {
            Start-Sleep -Milliseconds 500
            $health = Get-TrainingHealth
            if ($health -and $health.product -eq 'anima-training-ui') { break }
            if ($serverProcess.HasExited) { throw 'The training UI could not start. Check training-ui/server.stderr.log.' }
        }
    }
    if (-not $health -or $health.product -ne 'anima-training-ui') { throw 'The training UI did not become ready. Check training-ui/server.stderr.log.' }
    # Start the independent prompt index alongside future workbench launches.
    # This only launches prompt-library; no existing training process is restarted.
    $promptLibraryLauncher = Join-Path (Split-Path -Parent $appDirectory) 'prompt-library\launch.ps1'
    if (Test-Path -LiteralPath $promptLibraryLauncher -PathType Leaf) {
        try {
            $promptPowerShell = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
            Start-Process -FilePath $promptPowerShell -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', ('"' + $promptLibraryLauncher + '"'), '-NoBrowser') -WindowStyle Hidden
        }
        catch { Write-Warning ('Prompt library could not start: ' + $_.Exception.Message) }
    }
    if (-not $NoBrowser) {
        Start-Process -FilePath $address
    }
}
catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
