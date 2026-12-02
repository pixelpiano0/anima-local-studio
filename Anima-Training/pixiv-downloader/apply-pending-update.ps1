param([Parameter(Mandatory=$true)][string]$PackageRoot, [switch]$ProbeOnly)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSHOME 'Modules\Microsoft.PowerShell.Utility\Microsoft.PowerShell.Utility.psd1') -Force
Import-Module (Join-Path $PSHOME 'Modules\Microsoft.PowerShell.Management\Microsoft.PowerShell.Management.psd1') -Force
Import-Module (Join-Path $PSHOME 'Modules\CimCmdlets\CimCmdlets.psd1') -Force
$appDirectory = $PSScriptRoot
$trainingRoot = Split-Path -Parent $appDirectory
$pythonExe = Join-Path $trainingRoot 'python\python.exe'
$address = 'http://127.0.0.1:8190'
$packagePath = [System.IO.Path]::GetFullPath($PackageRoot)
$pendingPath = [System.IO.Path]::GetFullPath((Join-Path $appDirectory 'pending-updates')) + '\'
if (-not $packagePath.StartsWith($pendingPath, [System.StringComparison]::OrdinalIgnoreCase)) { throw '更新包位置不正确。' }
$statusPath = Join-Path $packagePath 'update-status.json'
$allowedFiles = @('server.py','pixiv_engine.py','index.html','README.txt')
$mutex = New-Object System.Threading.Mutex($false, 'Local\AnimaPixivDeferredUpdate8190')
$startupMutex = New-Object System.Threading.Mutex($false, 'Local\AnimaPixivDownloaderStartup8190')
$ownsMutex = $false
$ownsStartup = $false
$stopped = $false
$backup = $null
$lastState = $null

function Save-UpdateStatus([string]$phase, [string]$message, $job = $null) {
    $record = [ordered]@{state=$phase;message=$message;updated_at=(Get-Date).ToString('o');pid=$PID}
    if ($job) { $record.job_id=$job.id; $record.processed=$job.processed; $record.total=$job.total; $record.downloaded=$job.downloaded }
    if ($backup) { $record.backup=$backup }
    $temporary = $statusPath + '.tmp'
    [System.IO.File]::WriteAllText($temporary,($record | ConvertTo-Json -Depth 5),(New-Object System.Text.UTF8Encoding($false)))
    Move-Item -LiteralPath $temporary -Destination $statusPath -Force
}

function Get-AppHealth {
    try { return Invoke-RestMethod -Uri "$address/api/health" -TimeoutSec 3 } catch { return $null }
}

function Get-PackageHash([string]$path) {
    $algorithm = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($path)
    try { return [System.BitConverter]::ToString($algorithm.ComputeHash($stream)).Replace('-','') }
    finally { $stream.Dispose(); $algorithm.Dispose() }
}

function Start-AppServer {
    $scriptPath = Join-Path $appDirectory 'server.py'
    Start-Process -FilePath $pythonExe -ArgumentList @(('"'+$scriptPath+'"'),'--port','8190') -WorkingDirectory $appDirectory -WindowStyle Hidden -RedirectStandardOutput (Join-Path $appDirectory 'server.stdout.log') -RedirectStandardError (Join-Path $appDirectory 'server.stderr.log') | Out-Null
    for ($attempt=0; $attempt -lt 60; $attempt++) {
        Start-Sleep -Milliseconds 500
        $ready = Get-AppHealth
        if ($ready -and $ready.product -eq 'anima-pixiv-downloader') { return $ready }
    }
    throw '下载服务未能正常启动，请查看 server.stderr.log。'
}

try {
    $ownsMutex = $mutex.WaitOne(0)
    if (-not $ownsMutex) { throw '已有一个更新程序正在等待，未创建重复更新。' }
    $manifest = Get-Content -LiteralPath (Join-Path $packagePath 'manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($name in $allowedFiles) {
        $source = Join-Path $packagePath $name
        if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw "更新文件缺失：$name" }
        if ((Get-PackageHash $source) -ne $manifest.hashes.$name) { throw "更新文件校验失败：$name" }
    }
    while ($true) {
        $health = Get-AppHealth
        if (-not $health) {
            Save-UpdateStatus 'waiting' '正在等待下载服务就绪，不会停止其他程序。'
            Start-Sleep -Seconds 5
            continue
        }
        if ($health.product -ne 'anima-pixiv-downloader') { throw '8190 端口不是本下载工具，未更新。' }
        try { $lastState = Invoke-RestMethod -Uri "$address/api/state" -TimeoutSec 5 } catch {
            Save-UpdateStatus 'waiting' '暂时无法读取任务状态，稍后重试；不会停止下载。'
            Start-Sleep -Seconds 5
            continue
        }
        if ($lastState.job -and $lastState.job.state -in @('running','queued','cancelling')) {
            Save-UpdateStatus 'waiting' '当前下载继续运行，完成后自动更新小尺寸下载选项。' $lastState.job
            if ($ProbeOnly) { exit 0 }
            Start-Sleep -Seconds 5
            continue
        }
        if ($ProbeOnly) { Save-UpdateStatus 'ready' '当前没有运行任务，可以安全安装。' $lastState.job; exit 0 }
        $ownsStartup = $startupMutex.WaitOne(15000)
        if (-not $ownsStartup) { throw '启动锁暂时无法取得，未停止下载服务。' }
        # Recheck immediately before stopping: a newly started task takes priority.
        $health = Get-AppHealth
        try { $lastState = Invoke-RestMethod -Uri "$address/api/state" -TimeoutSec 5 } catch {
            $startupMutex.ReleaseMutex(); $ownsStartup=$false
            Save-UpdateStatus 'waiting' '暂时无法读取任务状态，稍后重试；不会停止下载。'
            Start-Sleep -Seconds 5
            continue
        }
        if ($lastState.job -and $lastState.job.state -in @('running','queued','cancelling')) {
            $startupMutex.ReleaseMutex(); $ownsStartup=$false
            continue
        }
        $processRecord = Get-CimInstance Win32_Process -Filter ('ProcessId=' + [int]$health.pid)
        if ($health.product -ne 'anima-pixiv-downloader' -or $processRecord.ExecutablePath -ne $pythonExe -or $processRecord.CommandLine -notlike ("*$appDirectory\server.py*")) {
            throw '下载服务进程身份不匹配，未停止任何程序。'
        }
        $backup = Join-Path $appDirectory ('backups\small-images-' + (Get-Date -Format yyyyMMdd_HHmmss))
        New-Item -ItemType Directory -Path $backup -Force | Out-Null
        foreach ($name in $allowedFiles) { Copy-Item -LiteralPath (Join-Path $appDirectory $name) -Destination (Join-Path $backup $name) }
        $lastState | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $backup 'last-job.json') -Encoding UTF8
        Save-UpdateStatus 'installing' '当前任务已结束，正在更新下载工具。' $lastState.job
        foreach ($name in $allowedFiles) {
            if ((Get-PackageHash (Join-Path $packagePath $name)) -ne $manifest.hashes.$name) {
                throw "安装前校验失败，未停止下载服务：$name"
            }
        }
        # Backups can take time. Give a task started during that time priority too.
        try {
            $latestHealth = Get-AppHealth
            $latestState = Invoke-RestMethod -Uri "$address/api/state" -TimeoutSec 5
        } catch {
            $startupMutex.ReleaseMutex(); $ownsStartup=$false
            Save-UpdateStatus 'waiting' '更新前的任务检查暂时失败，继续等待，不停止服务。'
            Start-Sleep -Seconds 5
            continue
        }
        if (-not $latestHealth -or $latestHealth.pid -ne $health.pid -or $latestHealth.product -ne 'anima-pixiv-downloader' -or
            ($latestState.job -and $latestState.job.state -in @('running','queued','cancelling'))) {
            $startupMutex.ReleaseMutex(); $ownsStartup=$false
            Save-UpdateStatus 'waiting' '检测到新任务或服务变化，继续等待。' $latestState.job
            Start-Sleep -Seconds 5
            continue
        }
        Stop-Process -Id ([int]$health.pid)
        $stopped = $true
        foreach ($name in $allowedFiles) { Copy-Item -LiteralPath (Join-Path $packagePath $name) -Destination (Join-Path $appDirectory $name) -Force }
        Copy-Item -LiteralPath (Join-Path $packagePath 'README.txt') -Destination (Join-Path $trainingRoot 'Pixiv素材下载说明.txt') -Force
        $health = Start-AppServer
        $startupMutex.ReleaseMutex(); $ownsStartup=$false
        if (-not $health -or -not $health.capabilities.small_images) { throw '新版功能检查未通过。' }
        Save-UpdateStatus 'completed' '小尺寸下载选项已更新。刷新下载界面即可使用；登录授权和素材均已保留。' $lastState.job
        break
    }
} catch {
    $failure = $_.Exception.Message
    if ($stopped -and $backup) {
        try {
            $currentHealth = Get-AppHealth
            if ($currentHealth -and $currentHealth.product -eq 'anima-pixiv-downloader') {
                $currentState = Invoke-RestMethod -Uri "$address/api/state" -TimeoutSec 5
                if ($currentState.job -and $currentState.job.state -in @('running','queued','cancelling')) { throw '新版已有任务运行，保留当前版本，请在任务结束后检查更新。' }
                $currentProcess = Get-CimInstance Win32_Process -Filter ('ProcessId=' + [int]$currentHealth.pid)
                if ($currentProcess.ExecutablePath -ne $pythonExe -or $currentProcess.CommandLine -notlike ("*$appDirectory\server.py*")) { throw '新版服务身份无法确认，未停止其他程序。' }
                Stop-Process -Id ([int]$currentHealth.pid)
            }
            foreach ($name in $allowedFiles) { Copy-Item -LiteralPath (Join-Path $backup $name) -Destination (Join-Path $appDirectory $name) -Force }
            if ($ownsStartup) { $startupMutex.ReleaseMutex(); $ownsStartup=$false }
            Start-AppServer | Out-Null
        } catch { $failure += '；恢复旧版时出现错误，请查看更新日志。' }
    }
    Save-UpdateStatus 'failed' $failure
    exit 1
} finally {
    if ($ownsStartup) { $startupMutex.ReleaseMutex() }
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $startupMutex.Dispose(); $mutex.Dispose()
}
