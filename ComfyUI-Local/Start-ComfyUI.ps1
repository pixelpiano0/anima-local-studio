param([switch]$NoBrowser, [switch]$EcoMode, [switch]$NormalMode)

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

function Get-EconomyVramArgs {
    $totalMib = 0
    $prevEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'SilentlyContinue'
        $smiCmd = Get-Command 'nvidia-smi' -ErrorAction SilentlyContinue
        if ($smiCmd) {
            $smiOut = & $smiCmd.Source --id=0 --query-gpu=memory.total --format=csv,noheader,nounits 2>$null
            if ($LASTEXITCODE -eq 0 -and $smiOut) {
                $firstLine = ($smiOut | Select-Object -First 1).ToString().Trim()
                $parsed = 0.0
                if ([double]::TryParse($firstLine, [System.Globalization.NumberStyles]::Float, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$parsed)) {
                    $totalMib = [int][math]::Round($parsed)
                }
            }
        }
    }
    catch {
        $totalMib = 0
    }
    finally {
        $ErrorActionPreference = $prevEap
    }

    $savedMode = ''
    try {
        $configPath = Join-Path (Split-Path $PSScriptRoot -Parent) 'Anima-Training\training-ui\config.json'
        if (Test-Path -LiteralPath $configPath) {
            $cfg = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($null -ne $cfg -and $null -ne $cfg.PSObject.Properties['settings'] -and $null -ne $cfg.settings) {
                $savedMode = ([string]$cfg.settings.memory_mode).Trim().ToLowerInvariant()
            }
        }
    }
    catch {
        $savedMode = ''
    }

    $envMode = if ($env:ANIMA_MEMORY_MODE) { ([string]$env:ANIMA_MEMORY_MODE).Trim().ToLowerInvariant() } else { '' }
    $resolvedMode = ''
    if ($script:NormalMode.IsPresent) {
        $resolvedMode = 'fast'
    }
    elseif ($script:EcoMode.IsPresent) {
        $resolvedMode = 'eco'
    }
    elseif ($envMode -in @('fast', 'safe', 'eco')) {
        $resolvedMode = $envMode
    }
    elseif ($savedMode -in @('fast', 'safe', 'eco')) {
        $resolvedMode = $savedMode
    }
    else {
        $resolvedMode = if ($totalMib -gt 0 -and $totalMib -le 8704) { 'eco' } else { 'fast' }
    }
    $ecoActive = ($resolvedMode -eq 'eco')

    if ($ecoActive) {
        if ($totalMib -gt 0) {
            $builtInHeadroomMib = [math]::Round($totalMib * 0.16)
            $headroomGb = [math]::Max(0.65, [math]::Round(($totalMib - 6450 - $builtInHeadroomMib) / 1024.0, 2))
            $reserveGb = [math]::Max(1.6, [math]::Round(($totalMib - 6350) / 1024.0, 2))
        }
        else {
            $headroomGb = 0.75
            $reserveGb = 1.8
        }
        return @{
            MemoryMode = $resolvedMode
            EcoActive  = $true
            HeadroomGb = $headroomGb
            ReserveGb  = $reserveGb
            TotalMib   = $totalMib
            Args       = @(
                '--vram-headroom', $headroomGb.ToString([System.Globalization.CultureInfo]::InvariantCulture),
                '--reserve-vram', $reserveGb.ToString([System.Globalization.CultureInfo]::InvariantCulture),
                '--disable-smart-memory'
            )
        }
    }

    return @{
        MemoryMode = $resolvedMode
        EcoActive  = $false
        HeadroomGb = 0
        ReserveGb  = 0
        TotalMib   = $totalMib
        Args       = @()
    }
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

    # Auto-seed bundled starter workflows and zero-restart VRAM hot-switch bridge into ComfyUI
    $bridgeSource = Join-Path $PSScriptRoot 'anima_vram_mode_bridge.py'
    $customNodesDir = Join-Path $portableDirectory 'ComfyUI\custom_nodes'
    $hasRuntimeBridge = $false
    if ((Test-Path -LiteralPath $bridgeSource) -and (Test-Path -LiteralPath (Join-Path $portableDirectory 'ComfyUI'))) {
        New-Item -ItemType Directory -Path $customNodesDir -Force | Out-Null
        Copy-Item -LiteralPath $bridgeSource -Destination (Join-Path $customNodesDir 'anima_vram_mode_bridge.py') -Force
        $hasRuntimeBridge = $true
    }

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
    $vramPlan = Get-EconomyVramArgs
    $arguments = @('-s', 'ComfyUI\main.py', '--windows-standalone-build', '--listen', '127.0.0.1', '--port', '8188', '--disable-auto-launch')
    if ((-not $hasRuntimeBridge) -and $vramPlan.Args.Count -gt 0) {
        $arguments += $vramPlan.Args
        Write-Output ("Economy VRAM mode enabled (--vram-headroom {0} GB, --disable-smart-memory)." -f $vramPlan.HeadroomGb.ToString([System.Globalization.CultureInfo]::InvariantCulture))
    }
    elseif ($hasRuntimeBridge -and $vramPlan.EcoActive) {
        Write-Output 'Economy VRAM mode active via zero-restart runtime bridge (/anima/vram_mode).'
    }
    $env:PYTHONUTF8 = '1'
    $process = Start-Process -FilePath $pythonPath -ArgumentList $arguments -WorkingDirectory $portableDirectory -WindowStyle Hidden -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru
    @{
        pid              = $process.Id
        stdout           = $stdoutPath
        stderr           = $stderrPath
        memory_mode      = $vramPlan.MemoryMode
        eco_mode         = $vramPlan.EcoActive
        vram_headroom_gb = $vramPlan.HeadroomGb
        reserve_vram_gb  = $vramPlan.ReserveGb
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $logDirectory 'last-startup.json') -Encoding utf8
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
