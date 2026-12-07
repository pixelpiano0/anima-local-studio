param([switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$appDirectory = $PSScriptRoot
$pythonPath = Join-Path (Split-Path -Parent $appDirectory) 'python\python.exe'
$address = 'http://127.0.0.1:8190'
$mutex = New-Object System.Threading.Mutex($false, 'Local\AnimaPixivDownloaderStartup8190')
$ownsMutex = $false

function Get-DownloaderHealth {
    try { return Invoke-RestMethod -Uri "$address/api/health" -TimeoutSec 2 } catch { return $null }
}

try {
    $ownsMutex = $mutex.WaitOne(15000)
    if (-not $ownsMutex) { throw '另一个启动程序正在运行，请稍后再次打开。' }
    $health = Get-DownloaderHealth
    if (-not $health -or $health.product -ne 'anima-pixiv-downloader') {
        $listener = Get-NetTCPConnection -LocalPort 8190 -State Listen -ErrorAction SilentlyContinue
        if ($listener) { throw '8190 端口被其他程序占用，下载工具没有重复启动。' }
        if (-not (Test-Path -LiteralPath $pythonPath)) { throw "找不到 Python：$pythonPath" }
        $serverPath = Join-Path $appDirectory 'server.py'
        $env:PYTHONUTF8 = '1'
        Start-Process -FilePath $pythonPath -ArgumentList @('-u', "`"$serverPath`"", '--port', '8190') -WorkingDirectory $appDirectory -WindowStyle Hidden -RedirectStandardOutput (Join-Path $appDirectory 'server.stdout.log') -RedirectStandardError (Join-Path $appDirectory 'server.stderr.log') | Out-Null
        for ($attempt = 0; $attempt -lt 60; $attempt++) {
            Start-Sleep -Milliseconds 500
            $health = Get-DownloaderHealth
            if ($health -and $health.product -eq 'anima-pixiv-downloader') { break }
        }
        if (-not $health -or $health.product -ne 'anima-pixiv-downloader') { throw "启动失败，请查看 $appDirectory\server.stderr.log" }
    }
    if (-not $NoBrowser) { Start-Process $address }
    Write-Output $address
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    if (-not $NoBrowser) { Read-Host '按回车关闭' | Out-Null }
    exit 1
} finally {
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
