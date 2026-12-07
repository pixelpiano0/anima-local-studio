param([switch]$NoBrowser)

$ErrorActionPreference = 'Stop'
$address = 'http://127.0.0.1:8188'
$portableDirectory = Join-Path $PSScriptRoot 'ComfyUI_windows_portable'
$pythonPath = Join-Path $portableDirectory 'python_embeded\python.exe'
$mutex = $null
$ownsMutex = $false

function Get-ComfyHealth {
    try {
        $result = Invoke-RestMethod -Uri "$address/system_stats" -TimeoutSec 2
        if ($result.system.comfyui_version -and $result.system.argv) { return $result }
    }
    catch { }
    return $null
}

function Test-ComfyPort {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $connection = $client.ConnectAsync('127.0.0.1', 8188)
        return ($connection.Wait(700) -and $client.Connected)
    }
    catch { return $false }
    finally { $client.Dispose() }
}

function Get-ExistingComfyProcesses {
    try {
        # Querying failure is an error, not evidence that the database is unused.
        $candidates = @(Get-CimInstance -ClassName Win32_Process -Filter "Name = 'python.exe'" -ErrorAction Stop)
        return @($candidates | Where-Object {
            $_.ExecutablePath -and
            [string]::Equals($_.ExecutablePath, $pythonPath, [System.StringComparison]::OrdinalIgnoreCase) -and
            $_.CommandLine -match '(?i)(?:^|\s|"|[\\/])main\.py(?:"|\s|$)'
        })
    }
    catch { throw 'Unable to inspect existing ComfyUI processes. No additional instance was started.' }
}

function Open-ComfyPage {
    Write-Output "ComfyUI is ready: $address"
    if (-not $NoBrowser) { Start-Process -FilePath $address }
}

function Wait-ComfyReady($startedProcess, $stderrPath) {
    $watch = [System.Diagnostics.Stopwatch]::StartNew()
    while ($watch.Elapsed.TotalSeconds -lt 180) {
        $health = Get-ComfyHealth
        if ($health) { return $health }
        if ($startedProcess) {
            $startedProcess.Refresh()
            if ($startedProcess.HasExited) {
                # Another legitimate instance might have completed startup first.
                $health = Get-ComfyHealth
                if ($health) { return $health }
                if ($stderrPath -and (Test-Path -LiteralPath $stderrPath)) {
                    Get-Content -LiteralPath $stderrPath -Tail 15 | Write-Host
                }
                throw "ComfyUI could not start. Startup log: $stderrPath"
            }
        }
        Start-Sleep -Milliseconds 700
    }
    throw "ComfyUI has not become ready. An existing instance may still be starting. No second instance will be started. Open $address again later."
}

try {
    if (-not (Test-Path -LiteralPath $pythonPath)) { throw "ComfyUI Python was not found: $pythonPath" }
    $mutex = New-Object System.Threading.Mutex($false, 'Local\AnimaComfyUI_Local_8188')
    $lockWatch = [System.Diagnostics.Stopwatch]::StartNew()
    while (-not $ownsMutex) {
        try { $ownsMutex = $mutex.WaitOne(0) }
        catch [System.Threading.AbandonedMutexException] { $ownsMutex = $true }
        if ($ownsMutex) { break }
        if (Get-ComfyHealth) { Open-ComfyPage; exit 0 }
        if ($lockWatch.Elapsed.TotalSeconds -ge 180) { throw 'Another launcher is starting ComfyUI. Please wait for that instance.' }
        Start-Sleep -Milliseconds 500
    }

    if (Get-ComfyHealth) { Open-ComfyPage; exit 0 }

    $existing = @(Get-ExistingComfyProcesses)
    if ($existing.Count -gt 0) {
        Write-Output 'An existing ComfyUI process is starting or busy. Waiting for it...'
        $null = Wait-ComfyReady $null $null
        Open-ComfyPage
        exit 0
    }
    if (Test-ComfyPort) { throw "Port 8188 is occupied but is not responding as ComfyUI. No additional instance was started. Check $address or close the application using this port." }

    # Auto-seed bundled starter workflows into ComfyUI sidebar if not already present
    $userDefaultDir = Join-Path $portableDirectory 'ComfyUI\user\default'
    $userWorkflowsDir = Join-Path $userDefaultDir 'workflows'
    if (Test-Path -LiteralPath (Join-Path $portableDirectory 'ComfyUI')) {
        New-Item -ItemType Directory -Path $userWorkflowsDir -Force | Out-Null
        Get-ChildItem -Path $PSScriptRoot -Filter 'Anima-*.json' -File | ForEach-Object {
            $destWf = Join-Path $userWorkflowsDir $_.Name
            if (-not (Test-Path -LiteralPath $destWf)) {
                Copy-Item -LiteralPath $_.FullName -Destination $destWf
            }
        }
        $indexFile = Join-Path $userWorkflowsDir '.index.json'
        if (-not (Test-Path -LiteralPath $indexFile)) {
            [System.IO.File]::WriteAllText($indexFile, '{"favorites":["workflows/Anima-Turbo-v1.2-Studio.json"]}', (New-Object System.Text.UTF8Encoding($false)))
        }
        $settingsFile = Join-Path $userDefaultDir 'comfy.settings.json'
        if (-not (Test-Path -LiteralPath $settingsFile)) {
            [System.IO.File]::WriteAllText($settingsFile, '{"Comfy.Locale":"zh","Comfy.TutorialCompleted":true}', (New-Object System.Text.UTF8Encoding($false)))
        }
    }

    $logDirectory = Join-Path $PSScriptRoot 'logs'
    New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
    $runName = 'startup-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0, 8)
    $stdoutPath = Join-Path $logDirectory ($runName + '.stdout.log')
    $stderrPath = Join-Path $logDirectory ($runName + '.stderr.log')
    $arguments = @('-s', 'ComfyUI\main.py', '--windows-standalone-build', '--listen', '127.0.0.1', '--port', '8188', '--disable-auto-launch')
    $env:PYTHONUTF8 = '1'
    $process = Start-Process -FilePath $pythonPath -ArgumentList $arguments -WorkingDirectory $portableDirectory -WindowStyle Hidden -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru
    @{ pid = $process.Id; stdout = $stdoutPath; stderr = $stderrPath } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $logDirectory 'last-startup.json') -Encoding utf8
    Write-Output 'Starting ComfyUI. The browser will open when the service is ready...'
    $null = Wait-ComfyReady $process $stderrPath
    Open-ComfyPage
    exit 0
}
catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
finally {
    if ($ownsMutex -and $mutex) { $mutex.ReleaseMutex() }
    if ($mutex) { $mutex.Dispose() }
}
