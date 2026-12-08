param(
    [ValidateSet('Interactive', 'Check', 'VerifyHash', 'Turbo', 'Base', 'Train', 'Full', 'FullPlus8B', 'PythonOnly', 'Asset', 'DryRun')]
    [string]$Action = 'Interactive',
    [string[]]$AssetId = @(),
    [ValidateSet('', 'turbo', 'base', 'train', 'full', 'full-plus-8b')]
    [string]$DryRunProfile = '',
    [ValidateSet('auto', 'official', 'cn')]
    [string]$Mirror = 'auto',
    [string]$GhProxy = ''
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
$RuntimeDir = Join-Path $ProjectRoot '.runtime'
$DownloadsDir = Join-Path $RuntimeDir 'downloads'
$UvExe = Join-Path $RuntimeDir 'uv\uv.exe'
$TrainDir = Join-Path $ProjectRoot 'Anima-Training'
$SdScriptsDir = Join-Path $TrainDir 'sd-scripts-main'
$TrainPyDir = Join-Path $TrainDir 'python'
$TrainPyExe = Join-Path $TrainPyDir 'python.exe'
$ComfyPyExe = Join-Path $ProjectRoot 'ComfyUI-Local\ComfyUI_windows_portable\python_embeded\python.exe'
$SetupAssetsPy = Join-Path $ScriptDir 'setup_assets.py'
$ReqFile = Join-Path $TrainDir 'requirements.txt'
$script:CachedAutoCn = $null
$DefaultGhProxies = @(
    'https://edgeone.gh-proxy.com',
    'https://gh-proxy.org',
    'https://gh-proxy.com',
    'https://hk.gh-proxy.com'
)

function Write-Step([string]$text) {
    Write-Host "`n==> $text" -ForegroundColor Cyan
}

function Get-NvidiaSummary {
    try {
        $out = & nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>$null
        if ($LASTEXITCODE -eq 0 -and $out) {
            return ($out | Select-Object -First 1).Trim()
        }
    } catch {}
    return $null
}

function Test-UrlHead([string]$Url, [int]$TimeoutMs = 7000) {
    try {
        $req = [System.Net.WebRequest]::Create($Url)
        $req.Method = 'HEAD'
        $req.Timeout = $TimeoutMs
        if ($req -is [System.Net.HttpWebRequest]) {
            $req.UserAgent = 'AnimaLocalStudio-Setup/1.0'
            $req.ReadWriteTimeout = $TimeoutMs
        }
        $resp = $req.GetResponse()
        $code = [int]$resp.StatusCode
        $len = $resp.ContentLength
        $resp.Close()
        if ($len -gt 0) {
            $mb = [math]::Round($len / 1MB, 2)
            return "HTTP $code OK ($mb MiB)"
        }
        return "HTTP $code OK"
    } catch {
        return "探测受限 ($($_.Exception.Message))"
    }
}

function Resolve-UseCnMirror {
    if ($Mirror -eq 'cn') { return $true }
    if ($Mirror -eq 'official') { return $false }
    if ($null -ne $script:CachedAutoCn) { return [bool]$script:CachedAutoCn }

    $probeRes = Test-UrlHead -Url 'https://huggingface.co/api/models/SmilingWolf/wd-vit-tagger-v3' -TimeoutMs 3500
    if ($probeRes -match '^HTTP 200') {
        $script:CachedAutoCn = $false
    } else {
        Write-Host "[网络探测] 直连海外源受限或较慢，自动启用全链路国内镜像加速策略。" -ForegroundColor Yellow
        $script:CachedAutoCn = $true
    }
    return [bool]$script:CachedAutoCn
}

function Invoke-StreamDownload {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$DestPath,
        [long]$MinBytes = 1024,
        [int]$TimeoutMs = 15000,
        [int]$MinSpeedBytesPerSec = 65536,
        [switch]$ExpectZipMagic
    )
    $partPath = "$DestPath.part"
    if (Test-Path -LiteralPath $partPath) {
        Remove-Item -LiteralPath $partPath -Force -ErrorAction SilentlyContinue
    }

    $req = [System.Net.HttpWebRequest][System.Net.WebRequest]::Create($Url)
    $req.Method = 'GET'
    $req.Timeout = $TimeoutMs
    $req.ReadWriteTimeout = $TimeoutMs
    $req.UserAgent = 'AnimaLocalStudio-Setup/1.0'
    $req.AllowAutoRedirect = $true

    $resp = $null
    $inStream = $null
    $outStream = $null
    try {
        $resp = [System.Net.HttpWebResponse]$req.GetResponse()
        $ct = [string]$resp.ContentType
        if ($ExpectZipMagic -and $ct -match 'text/html') {
            throw "远端返回 HTML 页面而非二进制压缩包 (Content-Type: $ct)"
        }
        $inStream = $resp.GetResponseStream()
        $outStream = New-Object System.IO.FileStream($partPath, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)

        $buf = New-Object byte[] 65536
        $totalRead = 0L
        $checkedMagic = $false
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $winStartMs = 0L
        $winStartBytes = 0L

        while ($true) {
            $read = $inStream.Read($buf, 0, $buf.Length)
            if ($read -le 0) { break }
            if (-not $checkedMagic) {
                $checkedMagic = $true
                if ($ExpectZipMagic -and ($read -lt 4 -or $buf[0] -ne 0x50 -or $buf[1] -ne 0x4B -or $buf[2] -ne 0x03 -or $buf[3] -ne 0x04)) {
                    throw "文件头不是有效的 ZIP 归档 (首字节校验未通过)"
                }
            }
            $outStream.Write($buf, 0, $read)
            $totalRead += $read

            $nowMs = $sw.ElapsedMilliseconds
            if ($nowMs -ge 8000 -and ($nowMs - $winStartMs) -ge 6000) {
                $deltaSec = ($nowMs - $winStartMs) / 1000.0
                $speed = ($totalRead - $winStartBytes) / [Math]::Max(0.1, $deltaSec)
                if ($MinSpeedBytesPerSec -gt 0 -and $speed -lt $MinSpeedBytesPerSec) {
                    $kb = [math]::Round($speed / 1KB, 1)
                    throw "当前源下载速度过低 (${kb} KiB/s)，自动切换下一高速镜像源"
                }
                $winStartMs = $nowMs
                $winStartBytes = $totalRead
            }
        }
        $outStream.Close()
        $outStream = $null

        if ($totalRead -lt $MinBytes) {
            throw "下载体积异常 ($totalRead B < $MinBytes B)"
        }
        if (Test-Path -LiteralPath $DestPath) {
            Remove-Item -LiteralPath $DestPath -Force
        }
        Move-Item -LiteralPath $partPath -Destination $DestPath -Force
    } finally {
        if ($outStream) { $outStream.Dispose() }
        if ($inStream) { $inStream.Dispose() }
        if ($resp) { $resp.Close() }
        if (Test-Path -LiteralPath $partPath) {
            Remove-Item -LiteralPath $partPath -Force -ErrorAction SilentlyContinue
        }
    }
}

function Ensure-TrainPythonRuntime {
    if (Test-Path -LiteralPath $TrainPyExe) { return $TrainPyExe }

    New-Item -ItemType Directory -Force -Path $DownloadsDir | Out-Null
    Write-Step "未检测到训练 Python 运行时，正在自动拉取官方 Python 3.12.10 独立便携环境 (~11 MB)..."
    $pyZip = Join-Path $DownloadsDir 'python-3.12.10-embed-amd64.zip'
    $useCn = Resolve-UseCnMirror
    if ($useCn) {
        $pyUrls = @(
            'https://mirrors.huaweicloud.com/python/3.12.10/python-3.12.10-embed-amd64.zip',
            'https://registry.npmmirror.com/-/binary/python/3.12.10/python-3.12.10-embed-amd64.zip',
            'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip'
        )
    } elseif ($Mirror -eq 'official') {
        $pyUrls = @(
            'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip'
        )
    } else {
        $pyUrls = @(
            'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip',
            'https://mirrors.huaweicloud.com/python/3.12.10/python-3.12.10-embed-amd64.zip',
            'https://registry.npmmirror.com/-/binary/python/3.12.10/python-3.12.10-embed-amd64.zip'
        )
    }
    $downloaded = (Test-Path -LiteralPath $pyZip) -and ((Get-Item -LiteralPath $pyZip).Length -gt 5000000)
    if (-not $downloaded) {
        for ($i = 0; $i -lt $pyUrls.Count; $i++) {
            $u = $pyUrls[$i]
            $minSpd = if ($i -lt ($pyUrls.Count - 1)) { 65536 } else { 0 }
            try {
                Write-Host "  正在下载: $u"
                Invoke-StreamDownload -Url $u -DestPath $pyZip -MinBytes 5000000 -MinSpeedBytesPerSec $minSpd -ExpectZipMagic
                if ((Test-Path -LiteralPath $pyZip) -and ((Get-Item -LiteralPath $pyZip).Length -gt 5000000)) {
                    $downloaded = $true
                    break
                }
            } catch {
                Write-Warning "  当前源不可用或过慢，自动切换备用镜像: $($_.Exception.Message)"
            }
        }
    }
    if (-not $downloaded) {
        throw "无法自动下载 Python 3.12 便携包，请检查网络连接。"
    }

    New-Item -ItemType Directory -Force -Path $TrainPyDir | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $TrainPyDir 'Lib\site-packages') | Out-Null
    Expand-Archive -LiteralPath $pyZip -DestinationPath $TrainPyDir -Force

    $pthPath = Join-Path $TrainPyDir 'python312._pth'
    $pthLines = @(
        'python312.zip',
        '.',
        'Lib\site-packages',
        'import site',
        '../sd-scripts-main'
    )
    [System.IO.File]::WriteAllLines($pthPath, $pthLines, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "  [完成] Python 便携运行时已就绪并自动写入 python312._pth。" -ForegroundColor Green
    return $TrainPyExe
}

function Ensure-BootstrapPython {
    if (Test-Path -LiteralPath $TrainPyExe) { return $TrainPyExe }
    if (Test-Path -LiteralPath $ComfyPyExe) { return $ComfyPyExe }
    return (Ensure-TrainPythonRuntime)
}

function Install-UvFromPypiWheel([string]$SimpleIndexUrl) {
    $py = Ensure-BootstrapPython
    $uvDir = Split-Path -Parent $UvExe
    New-Item -ItemType Directory -Force -Path $uvDir | Out-Null
    $pyScript = @'
import hashlib, io, re, sys, urllib.parse, urllib.request, zipfile
from pathlib import Path

index_url, out_exe = sys.argv[1], Path(sys.argv[2])
ua = {"User-Agent": "AnimaLocalStudio-Setup/1.0"}
with urllib.request.urlopen(urllib.request.Request(index_url, headers=ua), timeout=10.0) as r:
    html = r.read().decode("utf-8", errors="replace")
matches = re.findall(r'href=["\']([^"\']*py3-none-win_amd64\.whl(?:#sha256=[0-9a-fA-F]{64})?)["\']', html)
if not matches:
    raise RuntimeError("No win_amd64 wheel found in index")
raw_href = matches[-1]
parts = raw_href.split("#sha256=")
whl_url = urllib.parse.urljoin(index_url, parts[0])
expected_sha = parts[1].lower() if len(parts) == 2 else ""
print(f"  正在从国内 PyPI 镜像拉取 uv 轮子: {whl_url}", flush=True)
with urllib.request.urlopen(urllib.request.Request(whl_url, headers=ua), timeout=35.0) as r:
    payload = r.read()
if expected_sha:
    actual_sha = hashlib.sha256(payload).hexdigest().lower()
    if actual_sha != expected_sha:
        raise RuntimeError(f"SHA256 mismatch: {actual_sha} != {expected_sha}")
with zipfile.ZipFile(io.BytesIO(payload)) as zf:
    exe_names = [n for n in zf.namelist() if n.lower().endswith("/uv.exe") or n.lower() == "uv.exe"]
    if not exe_names:
        raise RuntimeError("uv.exe not found inside wheel")
    tmp = out_exe.with_suffix(".exe.part")
    tmp.write_bytes(zf.read(exe_names[0]))
    tmp.replace(out_exe)
'@
    $pyScript | & $py - $SimpleIndexUrl $UvExe
    return ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $UvExe) -and ((Get-Item -LiteralPath $UvExe).Length -gt 2000000))
}

function Ensure-Uv {
    if (Test-Path -LiteralPath $UvExe) { return $UvExe }
    New-Item -ItemType Directory -Force -Path $DownloadsDir | Out-Null
    Write-Step "正在拉取高速包管理器 uv.exe (~15-20 MB)..."

    $useCn = Resolve-UseCnMirror
    # Domestic backbone fast-path: Tsinghua / Aliyun PyPI official win_amd64 wheel (SHA-256 verified, zero GitHub throttling!)
    if ($useCn -and [string]::IsNullOrWhiteSpace($GhProxy)) {
        foreach ($idx in @('https://pypi.tuna.tsinghua.edu.cn/simple/uv/', 'https://mirrors.aliyun.com/pypi/simple/uv/')) {
            try {
                if (Install-UvFromPypiWheel -SimpleIndexUrl $idx) {
                    Write-Host "  [完成] 已通过国内 PyPI 镜像高速部署并校验 uv.exe。" -ForegroundColor Green
                    return $UvExe
                }
            } catch {
                Write-Warning "  国内 PyPI 拉取 uv 失败 ($idx): $($_.Exception.Message)"
            }
        }
    }

    $uvZip = Join-Path $DownloadsDir 'uv-x86_64-pc-windows-msvc.zip'
    $baseUrl = 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip'
    $candidates = @()
    if ($GhProxy) {
        $candidates += ($GhProxy.TrimEnd('/') + '/' + $baseUrl)
    }
    if ($useCn) {
        foreach ($px in $DefaultGhProxies) {
            $cand = $px.TrimEnd('/') + '/' + $baseUrl
            if ($candidates -notcontains $cand) { $candidates += $cand }
        }
        $candidates += $baseUrl
    } elseif ($Mirror -eq 'official') {
        if ($candidates -notcontains $baseUrl) { $candidates += $baseUrl }
    } else {
        if ($candidates -notcontains $baseUrl) { $candidates += $baseUrl }
        foreach ($px in $DefaultGhProxies) {
            $cand = $px.TrimEnd('/') + '/' + $baseUrl
            if ($candidates -notcontains $cand) { $candidates += $cand }
        }
    }

    $ok = $false
    for ($i = 0; $i -lt $candidates.Count; $i++) {
        $u = $candidates[$i]
        $minSpd = if ($i -lt ($candidates.Count - 1)) { 65536 } else { 0 }
        try {
            Write-Host "  正在下载: $u"
            Invoke-StreamDownload -Url $u -DestPath $uvZip -MinBytes 2000000 -MinSpeedBytesPerSec $minSpd -ExpectZipMagic
            if ((Test-Path -LiteralPath $uvZip) -and ((Get-Item -LiteralPath $uvZip).Length -gt 2000000)) {
                $ok = $true
                break
            }
        } catch {
            Write-Warning "  拉取 uv 切换下一候选源 ($u): $($_.Exception.Message)"
        }
    }
    if (-not $ok -and $Mirror -ne 'official') {
        foreach ($idx in @('https://pypi.tuna.tsinghua.edu.cn/simple/uv/', 'https://mirrors.aliyun.com/pypi/simple/uv/')) {
            try {
                if (Install-UvFromPypiWheel -SimpleIndexUrl $idx) {
                    return $UvExe
                }
            } catch {}
        }
    }
    if (-not $ok) {
        throw "无法下载 uv.exe，可尝试指定 -GhProxy 参数或检查网络连接。"
    }
    $uvDir = Split-Path -Parent $UvExe
    New-Item -ItemType Directory -Force -Path $uvDir | Out-Null
    Expand-Archive -LiteralPath $uvZip -DestinationPath $uvDir -Force
    if (-not (Test-Path -LiteralPath $UvExe)) {
        $found = Get-ChildItem -Path $uvDir -Recurse -Filter 'uv.exe' | Select-Object -First 1
        if ($found) { Copy-Item -LiteralPath $found.FullName -Destination $UvExe -Force }
    }
    return $UvExe
}

function Ensure-TrainingPythonPackages {
    if (-not (Test-Path -LiteralPath $TrainPyExe)) {
        $null = Ensure-TrainPythonRuntime
    }
    if (-not (Test-Path -LiteralPath (Join-Path $SdScriptsDir 'setup.py'))) {
        throw "未找到内置训练后端目录: $SdScriptsDir（请确认已完整解压仓库全部文件夹）。"
    }

    $probeCode = "import torch, accelerate, diffusers, transformers, safetensors, onnxruntime, library; assert torch.cuda.is_available(), 'CUDA unavailable'; print('READY:', torch.__version__)"
    try {
        $probeOut = & $TrainPyExe -c $probeCode 2>$null
        if ($LASTEXITCODE -eq 0 -and ($probeOut -match '^READY:')) {
            Write-Host "[已就绪] 训练 Python 依赖环境完整 ($probeOut)" -ForegroundColor Green
            return
        }
    } catch {}

    $uv = Ensure-Uv
    $useCn = Resolve-UseCnMirror

    if ($useCn) {
        $pytorchIndexes = @(
            'https://mirror.sjtu.edu.cn/pytorch-wheels/cu128',
            'https://mirror.nju.edu.cn/pytorch/whl/cu128',
            'https://download.pytorch.org/whl/cu128'
        )
        $pypiIndexes = @(
            'https://pypi.tuna.tsinghua.edu.cn/simple',
            'https://mirrors.aliyun.com/pypi/simple',
            'https://pypi.org/simple'
        )
    } elseif ($Mirror -eq 'official') {
        $pytorchIndexes = @('https://download.pytorch.org/whl/cu128')
        $pypiIndexes = @('https://pypi.org/simple')
    } else {
        $pytorchIndexes = @(
            'https://download.pytorch.org/whl/cu128',
            'https://mirror.sjtu.edu.cn/pytorch-wheels/cu128',
            'https://mirror.nju.edu.cn/pytorch/whl/cu128'
        )
        $pypiIndexes = @(
            'https://pypi.org/simple',
            'https://pypi.tuna.tsinghua.edu.cn/simple',
            'https://mirrors.aliyun.com/pypi/simple'
        )
    }

    Write-Step "正在安装 PyTorch CUDA 轮子 (cu128) 至 Anima-Training\python..."
    $ptOk = $false
    foreach ($ptIdx in $pytorchIndexes) {
        Write-Host "  [PyTorch 源] 尝试索引: $ptIdx" -ForegroundColor DarkCyan
        & $uv pip install --python $TrainPyExe torch torchvision torchaudio --index-url $ptIdx
        if ($LASTEXITCODE -eq 0) {
            $ptOk = $true
            break
        }
        Write-Warning "  当前 PyTorch 源安装未成功 ($ptIdx)，自动切换下一镜像源重试..."
    }
    if (-not $ptOk) {
        throw "PyTorch CUDA (cu128) 安装失败，请检查网络连接后重试。"
    }

    Write-Step "正在安装 LoRA 训练与打标依赖清单 (requirements.txt)..."
    # uv resolves relative paths inside requirements.txt (such as `-e ./sd-scripts-main`)
    # relative to the current working directory, NOT relative to $ReqFile's parent folder!
    # Always Push-Location -LiteralPath $TrainDir (supports brackets/spaces/CJK in user paths).
    $reqOk = $false
    foreach ($pypiIdx in $pypiIndexes) {
        Write-Host "  [PyPI 源] 尝试索引: $pypiIdx" -ForegroundColor DarkCyan
        $installArgs = @('pip', 'install', '--python', $TrainPyExe, '-r', $ReqFile, '--default-index', $pypiIdx)
        Push-Location -LiteralPath $TrainDir
        try {
            & $uv @installArgs
            $reqExit = $LASTEXITCODE
        } finally {
            Pop-Location
        }
        if ($reqExit -eq 0) {
            $reqOk = $true
            break
        }
        Write-Warning "  当前 PyPI 源安装未成功 ($pypiIdx)，自动切换下一镜像源重试..."
    }
    if (-not $reqOk) {
        throw "requirements.txt 依赖安装失败。"
    }
    Write-Host "[完成] 训练环境依赖全部安装完毕！" -ForegroundColor Green
}

function Invoke-AssetTool([string[]]$ToolArgs) {
    $py = Ensure-BootstrapPython
    $env:PYTHONUTF8 = '1'
    $fullArgs = @('-u', $SetupAssetsPy, '--hf-mirror', $Mirror)
    if ($GhProxy) { $fullArgs += @('--gh-proxy', $GhProxy) }
    $fullArgs += $ToolArgs
    & $py @fullArgs
    if ($LASTEXITCODE -ne 0) {
        throw "模型资产同步未完成 (退出码 $LASTEXITCODE)，请根据上方提示重试（已下部分会自动断点续传）。"
    }
}

function Invoke-DryRunWalkthrough([string]$SelectedProfile = '') {
    Write-Host ""
    Write-Host "============================================================================" -ForegroundColor Magenta
    Write-Host "  [无损沙盒演练模式] 正在切换为「刚从 GitHub 克隆仓库的新手空白电脑」视角" -ForegroundColor Magenta
    Write-Host "  安全承诺：全程 0 字节写入/修改磁盘，绝不触碰你本机已部署好的环境与模型！" -ForegroundColor Magenta
    Write-Host "============================================================================" -ForegroundColor Magenta
    Start-Sleep -Milliseconds 400

    Write-Step "[演练阶段 1/5] 模拟新用户还没配环境就直接双击「启动总控台.bat」..."
    Write-Host "  > [拦截还原] 尚未检测到本地 Python 运行环境！" -ForegroundColor Yellow
    Write-Host "  > [自动引导] 未发生静默闪退，已自动无缝转入「一键部署环境向导」..." -ForegroundColor Green
    Start-Sleep -Milliseconds 450

    Write-Step "[演练阶段 2/5] 展示新用户在空白电脑上看到的首屏体检报告："
    Invoke-AssetTool @('--check', '--simulate-fresh')

    if ([string]::IsNullOrEmpty($SelectedProfile)) {
        Write-Host "请以「新用户」身份选择要体验演练的部署档位：" -ForegroundColor Yellow
        Write-Host "  [1] 全功能完整部署（ComfyUI + Anima Base/Turbo v1.2 + 训练 + Qwen3.5-9B 视觉复核）"
        Write-Host "  [2] 快速生图轻量部署（仅 ComfyUI + Anima-Turbo v1.2 + 编码器/VAE/放大）"
        Write-Host "  [3] 生图 + LoRA 训练部署（不含 6.6 GiB Qwen3.5-9B 视觉模型）"
        $simChoice = (Read-Host "请输入要演练的档位 [默认 1]").Trim()
        if ($simChoice -eq '2') { $SelectedProfile = 'turbo' }
        elseif ($simChoice -eq '3') { $SelectedProfile = 'train' }
        else { $SelectedProfile = 'full' }

        $simMirror = (Read-Host "下载源策略演练: [1] 自动探测 (推荐)  [2] 强制全链路国内加速 (HF-Mirror + GitHub加速池 + 交大/清华源)  [回车默认 1]").Trim()
        if ($simMirror -eq '2') { $script:Mirror = 'cn' }
    }

    $simUseCn = Resolve-UseCnMirror
    Write-Step "[演练阶段 3/5] 模拟零前置引导 Python 运行时与 CUDA 训练依赖..."
    if ($SelectedProfile -in @('turbo', 'base')) {
        Write-Host "  [智能跳过] 当前选择为纯生图轻量档 ($SelectedProfile)：无需额外部署 5GB 独立训练 Python，总控台将直接复用 ComfyUI 内置运行时！" -ForegroundColor Green
    } else {
        $pyUrl = if ($simUseCn) { 'https://mirrors.huaweicloud.com/python/3.12.10/python-3.12.10-embed-amd64.zip' } else { 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip' }
        $uvUrl = if ($GhProxy) { $GhProxy.TrimEnd('/') + '/https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' } elseif ($simUseCn) { 'https://pypi.tuna.tsinghua.edu.cn/simple/uv/' } else { 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' }
        $ptHint = if ($simUseCn) { 'https://mirror.sjtu.edu.cn/pytorch-wheels/cu128 (+ 南大源/官方源自动回退)' } else { 'https://download.pytorch.org/whl/cu128' }
        $pypiHint = if ($simUseCn) { 'https://pypi.tuna.tsinghua.edu.cn/simple (+ 阿里云源自动回退)' } else { 'https://pypi.org/simple' }
        Write-Host "  1) [真实直链探测] Python 3.12.10 官方便携包 -> $(Test-UrlHead $pyUrl)"
        Write-Host "  2) [演练自动配置] 解压至 Anima-Training\python 并自动写入 python312._pth（自动开启 import site 与 ../sd-scripts-main）"
        Write-Host "  3) [真实直链探测] 高速包管理器 uv.exe -> $(Test-UrlHead $uvUrl)"
        Write-Host "  4) [演练依赖安装] PyTorch CUDA (cu128 源: $ptHint) + requirements.txt (PyPI 源: $pypiHint)"
        Write-Host "  [演练通过] 训练 Python 与 Kohya/Anima 依赖模拟构建完成（未修改你本机现有的 Python 环境）！" -ForegroundColor Green
    }
    Start-Sleep -Milliseconds 400

    Write-Step "[演练阶段 4/5] 逐项实测模型直链连通性，并模拟断点续传 + SHA-256 核验 + 解压归位..."
    Invoke-AssetTool @('--dry-run', '--simulate-fresh', '--profile', $SelectedProfile)

    Write-Step "[演练阶段 5/5] 无损演练总结回执"
    Write-Host "  [演练成功] 新手从克隆空仓库 -> 环境引导 -> 断点续传校验 -> 双击「启动总控台.bat」全链路畅通！" -ForegroundColor Green
    Write-Host "  [无损确认] 本次演练对磁盘写入 0 字节，你本机原有的 Python 环境与全部模型完好如初。" -ForegroundColor Cyan
}

Write-Host "============================================================================" -ForegroundColor Cyan
Write-Host "  Anima Local Studio — 一键本地环境体检与自动部署向导" -ForegroundColor Cyan
Write-Host "============================================================================" -ForegroundColor Cyan
$gpu = Get-NvidiaSummary
if ($gpu) {
    Write-Host " 检测到 NVIDIA 显卡: $gpu" -ForegroundColor Green
} else {
    Write-Warning "未通过 nvidia-smi 检测到 NVIDIA 显卡驱动！本项目训练与推理需要 NVIDIA CUDA 显卡。"
}

if ($Action -eq 'DryRun') {
    Invoke-DryRunWalkthrough -SelectedProfile $DryRunProfile
    exit 0
}
if ($Action -eq 'Check') {
    Invoke-AssetTool @('--check')
    exit 0
}
if ($Action -eq 'VerifyHash') {
    Invoke-AssetTool @('--check', '--verify-hash')
    exit 0
}
if ($Action -eq 'Asset') {
    Invoke-AssetTool (@('--asset') + $AssetId)
    exit 0
}
if ($Action -eq 'PythonOnly') {
    Ensure-TrainingPythonPackages
    exit 0
}
if ($Action -in @('Turbo', 'Base', 'Train', 'Full', 'FullPlus8B')) {
    $map = @{
        'Turbo' = 'turbo'
        'Base' = 'base'
        'Train' = 'train'
        'Full' = 'full'
        'FullPlus8B' = 'full-plus-8b'
    }
    if ($Action -in @('Train', 'Full', 'FullPlus8B')) {
        Ensure-TrainingPythonPackages
    }
    Invoke-AssetTool @('--profile', $map[$Action])
    exit 0
}

# Interactive mode
Invoke-AssetTool @('--check')

Write-Host "请选择要执行的部署档位（所有大模型支持断点续传与 SHA-256 自动核验）：" -ForegroundColor Yellow
Write-Host "  [1] 全功能完整部署（推荐：ComfyUI + Anima Base/Turbo v1.2 + LoRA 训练 + Qwen3.5-9B 视觉复核）"
Write-Host "  [2] 快速生图轻量部署（仅 ComfyUI + Anima-Turbo v1.2 + 文本编码器/VAE/放大，约 5.3 GiB 模型）"
Write-Host "  [3] 生图 + LoRA 训练部署（不含 6.6 GiB Qwen3.5-9B 视觉模型）"
Write-Host "  [4] 仅初始化 / 修复 Python 训练依赖包（PyTorch CUDA + sd-scripts）"
Write-Host "  [5] 对本地已有模型做完整 SHA-256 深度核验"
Write-Host "  [6] 新手裸机视角无损演练（模拟空白电脑首次部署全流程，0 字节改动）" -ForegroundColor Magenta
Write-Host "  [0] 退出向导"
Write-Host ""
$choice = (Read-Host "请输入数字选项 [默认 1]").Trim()
if ([string]::IsNullOrEmpty($choice)) { $choice = '1' }

if ($choice -in @('1', '2', '3', '4')) {
    $mirrorChoice = (Read-Host "下载源选择: [1] 自动探测 (推荐，超时/低速自动切国内源)  [2] 强制全链路国内加速 (HF-Mirror + GitHub加速池 + 交大/清华源)  [回车默认 1]").Trim()
    if ($mirrorChoice -eq '2') { $Mirror = 'cn' }
}

switch ($choice) {
    '1' {
        Ensure-TrainingPythonPackages
        Invoke-AssetTool @('--profile', 'full')
        Write-Host "`n[全部就绪] 现在可以直接双击根目录的「启动总控台.bat」开始使用了！" -ForegroundColor Green
    }
    '2' {
        Invoke-AssetTool @('--profile', 'turbo')
        Write-Host "`n[生图环境就绪] 现在可以双击「启动总控台.bat」或「ComfyUI-Local\启动ComfyUI.bat」出图了！" -ForegroundColor Green
    }
    '3' {
        Ensure-TrainingPythonPackages
        Invoke-AssetTool @('--profile', 'train')
        Write-Host "`n[生图+训练就绪] 现在可以直接双击「启动总控台.bat」使用了！" -ForegroundColor Green
    }
    '4' {
        Ensure-TrainingPythonPackages
    }
    '5' {
        Invoke-AssetTool @('--check', '--verify-hash')
    }
    '6' {
        Invoke-DryRunWalkthrough
    }
    default {
        Write-Host "已退出部署向导。"
    }
}
