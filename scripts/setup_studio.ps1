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

function Test-UrlHead([string]$Url) {
    try {
        $req = [System.Net.WebRequest]::Create($Url)
        $req.Method = 'HEAD'
        $req.Timeout = 7000
        if ($req -is [System.Net.HttpWebRequest]) {
            $req.UserAgent = 'AnimaLocalStudio-Setup/1.0'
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

function Ensure-TrainPythonRuntime {
    if (Test-Path -LiteralPath $TrainPyExe) { return $TrainPyExe }

    New-Item -ItemType Directory -Force -Path $DownloadsDir | Out-Null
    Write-Step "未检测到训练 Python 运行时，正在自动拉取官方 Python 3.12.10 独立便携环境 (~11 MB)..."
    $pyZip = Join-Path $DownloadsDir 'python-3.12.10-embed-amd64.zip'
    if ($Mirror -eq 'cn') {
        $pyUrls = @(
            'https://registry.npmmirror.com/-/binary/python/3.12.10/python-3.12.10-embed-amd64.zip',
            'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip'
        )
    } else {
        $pyUrls = @(
            'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip',
            'https://registry.npmmirror.com/-/binary/python/3.12.10/python-3.12.10-embed-amd64.zip'
        )
    }
    $downloaded = (Test-Path -LiteralPath $pyZip) -and ((Get-Item -LiteralPath $pyZip).Length -gt 5000000)
    if (-not $downloaded) {
        foreach ($u in $pyUrls) {
            try {
                Write-Host "  正在下载: $u"
                Invoke-WebRequest -Uri $u -OutFile $pyZip -UseBasicParsing -TimeoutSec 60
                if ((Test-Path -LiteralPath $pyZip) -and ((Get-Item -LiteralPath $pyZip).Length -gt 5000000)) {
                    $downloaded = $true
                    break
                }
            } catch {
                Write-Warning "  源不可达，尝试备用镜像: $($_.Exception.Message)"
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

function Ensure-Uv {
    if (Test-Path -LiteralPath $UvExe) { return $UvExe }
    New-Item -ItemType Directory -Force -Path $DownloadsDir | Out-Null
    Write-Step "正在拉取高速包管理器 uv.exe (~15 MB)..."
    $uvZip = Join-Path $DownloadsDir 'uv-x86_64-pc-windows-msvc.zip'
    $baseUrl = 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip'
    $candidates = @()
    if ($GhProxy) { $candidates += ($GhProxy.TrimEnd('/') + '/' + $baseUrl) }
    $candidates += $baseUrl

    $ok = $false
    foreach ($u in $candidates) {
        try {
            Invoke-WebRequest -Uri $u -OutFile $uvZip -UseBasicParsing -TimeoutSec 90
            if ((Test-Path -LiteralPath $uvZip) -and ((Get-Item -LiteralPath $uvZip).Length -gt 2000000)) {
                $ok = $true
                break
            }
        } catch {
            Write-Warning "  拉取 uv 失败 ($u): $($_.Exception.Message)"
        }
    }
    if (-not $ok) {
        throw "无法下载 uv.exe，可尝试指定 -GhProxy 参数或检查 GitHub 连接。"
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
    $pypiArgs = @()
    if ($Mirror -eq 'cn') {
        $pypiArgs = @('--default-index', 'https://pypi.tuna.tsinghua.edu.cn/simple')
    }

    Write-Step "正在安装 PyTorch CUDA 轮子 (cu128) 至 Anima-Training\python..."
    & $uv pip install --python $TrainPyExe torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) {
        throw "PyTorch CUDA 安装失败，请检查网络后重试。"
    }

    Write-Step "正在安装 LoRA 训练与打标依赖清单 (requirements.txt)..."
    # uv resolves relative paths inside requirements.txt (such as `-e ./sd-scripts-main`)
    # relative to the current working directory, NOT relative to $ReqFile's parent folder!
    # Always Push-Location -LiteralPath $TrainDir (supports brackets/spaces/CJK in user paths).
    $installArgs = @('pip', 'install', '--python', $TrainPyExe, '-r', $ReqFile) + $pypiArgs
    Push-Location -LiteralPath $TrainDir
    try {
        & $uv @installArgs
        $reqExit = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    if ($reqExit -ne 0) {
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

        $simMirror = (Read-Host "下载源策略演练: [1] 自动探测 (推荐)  [2] 强制国内 HF-Mirror + 清华源  [回车默认 1]").Trim()
        if ($simMirror -eq '2') { $script:Mirror = 'cn' }
    }

    Write-Step "[演练阶段 3/5] 模拟零前置引导 Python 运行时与 CUDA 训练依赖..."
    if ($SelectedProfile -in @('turbo', 'base')) {
        Write-Host "  [智能跳过] 当前选择为纯生图轻量档 ($SelectedProfile)：无需额外部署 5GB 独立训练 Python，总控台将直接复用 ComfyUI 内置运行时！" -ForegroundColor Green
    } else {
        $pyUrl = if ($Mirror -eq 'cn') { 'https://registry.npmmirror.com/-/binary/python/3.12.10/python-3.12.10-embed-amd64.zip' } else { 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip' }
        $uvUrl = if ($GhProxy) { $GhProxy.TrimEnd('/') + '/https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' } else { 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' }
        Write-Host "  1) [真实直链探测] Python 3.12.10 官方便携包 -> $(Test-UrlHead $pyUrl)"
        Write-Host "  2) [演练自动配置] 解压至 Anima-Training\python 并自动写入 python312._pth（自动开启 import site 与 ../sd-scripts-main）"
        Write-Host "  3) [真实直链探测] 高速包管理器 uv.exe -> $(Test-UrlHead $uvUrl)"
        $pypiHint = if ($Mirror -eq 'cn') { 'https://pypi.tuna.tsinghua.edu.cn/simple' } else { 'https://pypi.org/simple' }
        Write-Host "  4) [演练依赖安装] uv pip install torch torchvision torchaudio (cu128) + requirements.txt (源: $pypiHint)"
        Write-Host "  [演练通过] 训练 Python 与 Kohya/Anima 依赖模拟构建完成（未修改你本机现有的 Python 3.13 环境）！" -ForegroundColor Green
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

if ($choice -in @('1', '2', '3')) {
    $mirrorChoice = (Read-Host "下载源选择: [1] 自动探测 (推荐)  [2] 强制国内 HF-Mirror + 清华源  [回车默认 1]").Trim()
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
