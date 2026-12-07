# Anima Local Studio（Anima 本地生图与 LoRA 训练一体工作台）

面向 **Anima 动漫大模型** 打造的纯本地、全链路一体化工作站：在一个统一的本地 Web 总控台中，串联 **Pixiv 素材采集归档 → 双盲视觉打标与防污染准入复核 → 11GB 显卡友好的 LoRA 训练/断点续训 → 提示词库统计与本地 Qwen 翻译 → ComfyUI 开箱自带中文工作流一键生图**。

---

> [!IMPORTANT]
> ## 硬件配置要求（必读）
>
> 本项目针对单机本地推理与训练设计，运行前请确认满足以下硬件条件：
>
> | 硬件项 | 最低可用配置（实机验证基准） | 推荐配置 | 说明 |
> | :--- | :--- | :--- | :--- |
> | **显卡 (GPU)** | **NVIDIA CUDA 显卡，物理显存 >= 11 GB**（已在 **RTX 2080 Ti 11 GB** 完整调优验证） | **RTX 3060 12GB / 4070 12GB / 4070 Ti Super 16GB 及以上** | **不支持 AMD / Intel 核显或纯 CPU 训练**。11 GB 显卡已内置 `skip_blocks=6`（峰值约 `9.4 GB`）与 `safe` 低显存档（约 `7 GB`），8 GB 显卡仅可尝试纯生图或低显存档且无法流畅运行 9B 视觉复核。 |
> | **系统内存 (RAM)** | **>= 16 GB**（需开启系统虚拟内存页面文件） | **>= 32 GB** | 加载底模、缓存潜空间 `.npz`、运行 ComfyUI 与 `llama.cpp` 视觉服务均需较多主机内存。 |
> | **硬盘空间 (SSD)** | **>= 50 GB 可用固态硬盘空间** | **>= 80 GB NVMe SSD** | 仓库本体仅约 `23 MB`，但**完整全套外部模型权重、ComfyUI 便携包与独立 Python 运行时合计约占 `32 ~ 40 GB`**（纯快速生图轻量档仅需约 `12 ~ 15 GB`），强烈建议放在固态硬盘。 |
> | **操作系统** | **Windows 10 / 11 64-bit** | **Windows 11 64-bit** | 依赖 Windows 原生 PowerShell 5.1+、进程管理与 DPAPI 本机凭据加密；可选的 Pixiv 窗口登录功能需本机装有 **Microsoft Edge**。 |

---

## 保姆级一键部署说明（从 GitHub 到直接运行）

本 Git 仓库仅包含源代码、前端界面、启动脚本、`sd-scripts` 训练后端与 ComfyUI 工作流模板（约 `23 MB`），不包含数十 GB 的模型权重。**你无需在电脑上预装 Python、CUDA Toolkit 或 7-Zip，也无需手动改任何配置文件**，照着下面三步即可跑通：

### 第一步：下载仓库到本地固态硬盘
- **方式 A（使用 Git 克隆，方便日后一键 `git pull` 更新）**：
  ```powershell
  git clone https://github.com/pixelpiano0/anima-local-studio.git
  ```
- **方式 B（免装 Git 直接下载压缩包）**：
  点击本页面右上角绿色 **`<> Code` → `Download ZIP`**，将压缩包完整解压到剩余空间充足的固态硬盘目录（例如 `D:\Anima-Local-Studio\`）。
- **前置小检查**：建议 NVIDIA 显卡驱动版本 `>= 550`（可在终端输入 `nvidia-smi` 查看）；首次双击 `.bat` 若遇到 Windows 蓝框提示 *“Windows 已保护你的电脑”*，点击 **「更多信息」→「仍要运行」** 即可。

### 第二步：双击运行 `一键部署环境.bat`
进入解压后的项目根目录，双击 **`一键部署环境.bat`**。脚本会自动检查显卡状态、展示本地资产体检表，并提供以下按需安装档位：

| 菜单编号 | 部署套餐档位 | 自动配置的组件与模型 | 预计下载量 | 适合谁？ |
| :---: | :--- | :--- | :---: | :--- |
| **`[1]`** | **全功能完整部署（推荐）** | 独立 Python 3.12 + PyTorch CUDA + ComfyUI + `anima-base-v1.0` + `anima-turbo-v1.2` + 编码器/VAE/放大 + WD14 + `llama.cpp` + `Qwen3.5-9B` | 约 `22 GB` | 想完整使用 **采图 + 9B 双盲洗标 + LoRA 炼丹 + 词库翻译 + 快速生图** 的用户 |
| **`[2]`** | **快速生图轻量部署** | ComfyUI 便携包 + `anima-turbo-v1.2` + 编码器/VAE/放大 + **自动预装置顶 `v1.2` 中文工作流**（免装 5GB 训练环境） | 约 `7.2 GB` | 只想在本地打开自带工作流 8 步极速画图、暂不训练 LoRA 的用户 |
| **`[3]`** | **生图 + LoRA 训练基础部署** | 含 `[1]` 中除 `Qwen3.5-9B` 与 `llama.cpp` 外的全部生图、WD14 快速打标与训练环境 | 约 `15.5 GB` | 只需 WD14 自动打标 + 手工修标训练 LoRA、不需要 9B 大模型视觉复核的用户 |

- **国内网络加速**：选择档位后，向导会询问下载源。海外或代理顺畅选 **`[1] 自动探测`**；国内直连慢请选 **`[2] 强制国内 HF-Mirror + 清华源`**，脚本会自动把 HuggingFace 与 PyPI 切换为国内高速镜像。
- **断网无损续传 + SHA-256 强校验**：下载中途可随时关闭窗口或按 `Ctrl+C` 暂停，已下载进度保存在 `.part` 临时文件中，**下次重新运行会自动从断点处继续拉取**；每个模型下载完都会流式核对完整 64 位 `SHA-256`（定义于 [`assets.manifest.json`](assets.manifest.json)），杜绝坏包入库。
- **命令行进阶用法（支持 0 字节写盘的新手演练 / CI 体检）**：
  ```powershell
  .\scripts\setup_studio.ps1 -Action Check                              # 仅打印本地环境与模型就绪体检表
  .\scripts\setup_studio.ps1 -Action DryRun                             # 无损沙盒演练（模拟空白电脑首次部署并实测外链连通性，0 字节写盘）
  .\scripts\setup_studio.ps1 -Action Full -Mirror cn                    # 全自动无人值守使用国内源完整部署
  .\scripts\setup_studio.ps1 -Action Full -Mirror cn -GhProxy https://ghfast.top  # 同时为 GitHub Releases 压缩包指定加速前缀
  .\scripts\setup_studio.ps1 -Action Asset -AssetId anima-turbo-v1.2    # 单独拉取并校验指定模型
  ```

### 第三步：双击 `启动总控台.bat` 开始使用
部署完成后，日常只需双击根目录的 **`启动总控台.bat`**：
- 后台会自动拉起统一总控台并弹出独立应用窗口（`http://127.0.0.1:8180`）；
- 若新用户跳过第二步直接双击了 `启动总控台.bat`，脚本也会自动拦截并引导进入部署向导，不会黑框闪退。

---

## 全流程分步使用教学（Step-by-Step Tutorial）

打开 `8180` 总控台后，顶部状态栏会实时显示 GPU 显存占用与四个子服务的运行状态：

### 教学一：3 分钟直接用「仓库自带工作流」生成第一张 `Anima-Turbo v1.2` 动漫图

> [!TIP]
> **开箱即用，无需自己连节点或到处找工作流！**
> 本项目仓库内已直接自带 **5 套专为 Anima 调优的零插件原生中文工作流**（位于 `ComfyUI-Local/`）。当你跑完一键部署或首次启动 ComfyUI 时，系统会**自动将全套工作流预装进 ComfyUI 左侧「工作流（Workflows）」菜单，并将主力版 `Anima-Turbo-v1.2-Studio.json` 自动收藏置顶**，同时默认切换为简中界面！
>
> | 仓库自带工作流文件 | 默认底模与参数 | 核心定位与功能说明 |
> | :--- | :--- | :--- |
> | **`Anima-Turbo-v1.2-Studio.json`（★ 默认置顶推荐）** | `anima-turbo-v1.2`（`8 步` / `CFG 1` / `896×1344`） | **专为 `v1.2` 打造的四分区全能主力台**：内置画布调参速查便签、**双槽可选 LoRA 挂载位（`Lora1` / `Lora2`，选中按 `Ctrl+B` 激活/关闭）** 及 **2x 动漫高清放大分支**（刷草图可框选按 `Ctrl+B` 跳过省显存） |
> | **`Anima-Text2Image-Start.json`** | `anima-turbo-v1.2`（`8 步` / `CFG 1` / `1344×768`） | **新手极简横屏直出模板**：节点最少、一目了然，适合 16:9 壁纸快速尝鲜 |
> | **`Anima-Image2Image-Start.json`** | `anima-base-v1.0`（`30 步` / `CFG 4` / `denoise 0.35`） | **图生图重绘与垫图模板**：上传本地图片自动等比缩放至百万像素重绘，内置可选 LoRA 旁路槽 |
> | **`Anima-MyLoRA-Text2Image.json`** | `anima-base-v1.0`（`30 步` / `CFG 4` / `1280×720`） | **个人 LoRA 标准测试模板**：用于在未蒸馏底座上测试自己训练的 LoRA 原味表现 |
> | **`Anima-Turbo.json`** | `anima-turbo-v1.2`（`8 步` / `CFG 1` / `896×1344`） | **竖屏超分标准模板 & 训练自动导出母版**：供训练引擎完成后自动衍生生成专属 LoRA 验收工作流 |

**快速生图实操步骤：**
1. 在总控台顶部切换到 **「图片生成器 (ComfyUI - 8188)」** 标签页（首次切过去点击启动按钮按需拉起 ComfyUI，平时不用时不占显存）。
2. 在 ComfyUI 界面左侧点开 **「工作流（Workflows）」** 图标，直接点击置顶收藏的 **`Anima-Turbo-v1.2-Studio.json`**（画布左下角已附带完整的调参速查便签）。
3. 在绿/紫区的 **「2 正向提示词」** 节点输入小写英文词条（使用空格代替下划线；**注意 `v1.2` 默认无需添加 `masterpiece, best quality` 等质量词**，想要传统番剧赛璐璐平涂风可加 `anime coloring`），例如：
   ```text
   safe, 1girl, solo, long silver hair, blue eyes, white sundress, straw hat, standing by a sunlit coastal railing, summer clouds, detailed background
   ```
4. *(可选)* 若想挂载自己练好的 LoRA：点选画布上方的 **`Lora1`** 或 **`Lora2`** 节点，按键盘 **`Ctrl + B`** 激活（再次按 `Ctrl + B` 关闭），在下拉框选好你的 `.safetensors`（挂载 LoRA 时若边缘微毛，把采样器步数从 `8` 改成 `10` 即可）。
5. 点击界面右上角 **运行（Queue Prompt）**，数秒内即可同时拿到原生直出图与 `1792×2688` 2x 超清放大图（若只想极速刷草图，鼠标框选右下角四个放大节点按 **`Ctrl + B`** 即可暂时跳过超分）。
6. **重要习惯**：画完图准备去跑视觉打标或 LoRA 训练前，点击总控台右上角的 **「释放生图显存」**（训练与打标启动前也会自动礼让卸载空闲缓存，但先确保 ComfyUI 没有正在排队的生图任务）。

### 教学二：从采集素材、双盲洗标到练出你的第一个专属 LoRA
1. **收集或准备参考图（可选用 `8190` 素材下载器）**
   - 你可以自己准备 `15 ~ 50` 张画风统一或同一角色的清晰参考图（`.png` / `.jpg` / `.webp`）放在任意独立文件夹中。
   - 也可以切到总控台的 **「素材下载器 (8190)」**：输入 Pixiv 画师主页链接或数字 ID → 先点 **「预览下载量」** 查看作品张数与磁盘占用 → 再点 **「开始下载原图」**。素材会自动按 `Anima-Training/source/<作者名>/<下载时间>-<张数>` 规范归档并跨批次去重（如需登录账号，点「登录 Pixiv」在专用沙盒窗口登录，Cookie 经本机 DPAPI 加密保存）。
2. **双盲视觉打标与去噪复核（`8189` 训练工作台）**
   - 切到 **「训练工作台 (8189)」**，点击 **「选择文件夹」**（或粘贴上一步复制的素材路径）加载图片。
   - 在右侧描述面板选择 **`Qwen3.5-9B`** 与 **「融合精细描述」**，点击 **「生成融合建议」**：
     - 系统会先用 `WD14` 提取候选特征，再启动本地 `Qwen3.5-9B` **盲看原图**记录真实可见的人数、发色瞳色、服装部件与动作场景，最后反向核验文件名中的原始网页标签——**画面里看不见的“求赞/新刊宣传/游戏 IP 名/合集其他页泳装”等污染词会被直接过滤剔除**。
3. **采纳描述并通过「准入守卫（Caption Guard）」**
   - AI 生成的内容会先进入下方的 **「待采纳建议」**，不会直接覆盖你的 `.txt`。
   - 点击 **「批量采纳规则通过的建议」** 将无冲突描述一键写入 `.txt`；若个别图片被标记为“存在颜色冲突 / 遮挡待核实”，点击 **「下一张需重点检查」** 对照原图核对修改，勾选风险确认后采纳。
4. **启动 11GB 防溢出 LoRA 训练（底模自动使用 `anima-base-v1.0`）**
   - 选择 **「训练新 LoRA」**（或选 **「从已有 LoRA 续训」** 在旧成果上增量学习新图）。
   - 填写专属触发词（例如 `mystyle`，生图时加在提示词开头即可召唤该风格），训练步数首次建议 `200 ~ 300` 步（每 `100` 步保存一次中间快照）。
   - **显存档位**：`11 GB / 12 GB` 及以上显卡直接选 **「高效档」**（锁定 `skip_blocks=6`，峰值显存压在 `~9.4 GB`，彻底避开 Windows WDDM 溢出到系统内存导致暴跌 5~8 倍速的暗坑；万一显存吃紧会自动按 `6 -> 4 -> 0` 降级重试）。
   - 点击开始训练即可实时查看进度与 Loss；中途暂停或断电重启后，可直接在界面选中历史任务继续跑完剩余步数。
5. **在 ComfyUI 一键验收成果 & 检索丹炉词库（`8191`）**
   - 训练跑完并通过有限值（`finite`）权重自检后，系统会自动将 `.safetensors` 放入 ComfyUI 的 `models/loras/`，并在 `user/default/workflows/` 生成同名的专属工作流（自动挂载 `anima-base-v1.0` + 你的新 LoRA + 触发词）。回到 **图片生成器** 刷新页面打开该工作流即可直接出图验货！
   - 切到 **「提示词库 (8191)」**，系统已自动统计你历次训练快照中所有词条的覆盖率与出现频次；点击界面上的本地翻译按钮，还能调用本地 Qwen 把生僻英文短标签批量汉化成简中词典，方便日后写提示词直接勾选复制。

---

## 常见问题排障（FAQ）

- **Q1：国内网络运行 `一键部署环境.bat` 时，HuggingFace 模型很快但 `ComfyUI` 或 `llama.cpp` 下载慢怎么办？**
  - HuggingFace 模型在选 `[2] 国内镜像` 后走 `hf-mirror.com`；而 `ComfyUI` 便携包和 `llama.cpp` 托管在 GitHub Releases 上。若本机直连 GitHub 慢，可在 PowerShell 中传入加速前缀：
    `.\scripts\setup_studio.ps1 -Action Full -Mirror cn -GhProxy https://你的GitHub加速站`；或者自行用下载工具把对应压缩包下好放进 `.runtime/downloads/` 目录，重新双击 `一键部署环境.bat` 会自动识别校验并直接解压。
- **Q2：启动视觉打标或训练时报错提示 `GPU Busy` 或显存剩余不足？**
  - 先看 ComfyUI 是否有正在排队生图的任务；若已生图完毕，点 `8180` 总控台顶部的 **「释放生图显存」**，并关闭占用大量显存的游戏、本地大模型客户端或浏览器后台重负载视频页面后再试。
- **Q3：为什么训练底模是 `anima-base-v1.0`，而生图默认是 `anima-turbo-v1.2`？**
  - 官方规定 LoRA 训练必须基于未蒸馏的原始底座 `anima-base-v1.0`（在蒸馏过的 `Turbo` 上训练会破坏梯度分布）；而日常文生图用新版的 `anima-turbo-v1.2` 仅需 `8~12` 步（`CFG 1`）就能高速出图。练好的 LoRA 既可在自动导出的 `Base` 工作流（30 步 / CFG 4）上原味使用，也可在 ComfyUI 中手动挂载到 `Turbo v1.2` 上快速出图。

---

<details>
<summary><strong>展开查看：完整外部目录结构树与公开模型手动下载参考（进阶）</strong></summary>

### 1. 外部目录与资源清单

```text
<项目根目录>/
├── 一键部署环境.bat                   # [仓库自带] 零前置一键环境初始化与模型断点续传向导
├── 启动总控台.bat                     # [仓库自带] 统一总控台启动入口（缺环境会自动引导部署）
├── assets.manifest.json               # [仓库自带] 全量外部模型直链、体积与 SHA-256 校验清单
├── scripts/
│   ├── setup_studio.ps1               # [仓库自带] 环境引导与交互菜单主控脚本
│   └── setup_assets.py                # [仓库自带] 零依赖断点续传、SHA-256 核验与自动解压引擎
├── Anima-Console/                     # [仓库自带] 8180 统一总控台
├── Anima-Training/
│   ├── requirements.txt               # [仓库自带] Python 训练依赖清单
│   ├── sd-scripts-main/               # [仓库自带] Anima LoRA 训练后端
│   ├── training-ui/                   # [仓库自带] 8189 训练与标注工作台
│   ├── pixiv-downloader/              # [仓库自带] 8190 Pixiv 素材下载器
│   ├── prompt-library/                # [仓库自带] 8191 丹炉提示词库
│   ├── python/                        # [自动或手动配置] Python 3.12/3.13 (64-bit) 独立环境
│   │   ├── python.exe                 # 安装 PyTorch (CUDA) 及 requirements.txt
│   │   └── python312._pth             # 部署脚本自动配置 `import site` 与 `../sd-scripts-main`
│   ├── cache/
│   │   └── wd-vit-tagger-v3/          # [自动或手动下载] SmilingWolf/wd-vit-tagger-v3 快速打标模型
│   │       ├── model.onnx             # SHA256 前缀: 35f23693620b...
│   │       └── selected_tags.csv      # SHA256 前缀: 298633d94d00...
│   └── caption-models/                # [自动或手动下载] 本地视觉复核与词条翻译模型 (llama.cpp)
│       ├── runtime/llama-b12359-cuda12.4/
│       │   └── llama-server.exe       # 自动识别 runtime/ 下的 llama-server.exe 及 cudart DLL
│       ├── qwen3.5-9b/                # 默认主力精度模型（推荐）
│       │   ├── Qwen3.5-9B-Q4_K_M.gguf # unsloth/Qwen3.5-9B-GGUF (~5.29 GiB)
│       │   └── mmproj-F16.gguf        # unsloth/Qwen3.5-9B-GGUF (~876 MiB)
│       └── qwen3-vl-8b/               # 可选备选视觉模型（按需）
│           ├── Qwen3VL-8B-Instruct-Q4_K_M.gguf
│           └── mmproj-Qwen3VL-8B-Instruct-F16.gguf
└── ComfyUI-Local/
    ├── Anima-Turbo-v1.2-Studio.json   # [仓库自带] 专为 v1.2 定制的主力工作流（8步/双槽可选LoRA/便签/2x超分）
    ├── Anima-Turbo.json               # [仓库自带] 训练导出基准与 Turbo v1.2 快速生图模板
    ├── Start-ComfyUI.ps1              # [仓库自带] 单实例守护启动脚本
    └── ComfyUI_windows_portable/      # [自动或手动解压] 官方 ComfyUI Windows Portable (NVIDIA 版)
        ├── python_embeded/python.exe
        └── ComfyUI/models/            # [自动或手动放入以下模型文件]
            ├── diffusion_models/
            │   ├── anima-base-v1.0.safetensors        # 训练底模 & 标准生图底模 (~3.89 GiB，必需，SHA256 前缀: bd43b7cffe1e...)
            │   └── anima-turbo-v1.2.safetensors       # 快速生图新版底模 (~3.89 GiB，推荐，SHA256 前缀: 613999141758...)
            ├── text_encoders/
            │   └── qwen_3_06b_base.safetensors        # Anima 专用文本编码器 (~1.11 GiB，必需，不可替换，SHA256 前缀: cd2a512003e2...)
            ├── vae/
            │   └── qwen_image_vae.safetensors         # Anima 专用 VAE (~242 MiB，必需，SHA256 前缀: a70580f0213e...)
            └── upscale_models/
                └── RealESRGAN_x4plus_anime_6B.pth     # 工作流高清放大节点模型 (~17 MiB，SHA256 前缀: f872d837d3c9...)
```

### 2. 公开模型与运行包参考获取渠道
- **Anima 官方底模全家桶（全部来自 HuggingFace [`circlestone-labs/Anima`](https://huggingface.co/circlestone-labs/Anima/tree/main/split_files)）**：
  - `anima-base-v1.0.safetensors`：[`split_files/diffusion_models/anima-base-v1.0.safetensors`](https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-base-v1.0.safetensors)
  - `anima-turbo-v1.2.safetensors`：[`split_files/diffusion_models/anima-turbo-v1.2.safetensors`](https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-turbo-v1.2.safetensors)（默认推荐快速底模；亦兼容旧版 [`v1.1`](https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-turbo-v1.1.safetensors) 或 [`v1.2b`](https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-turbo-v1.2b.safetensors)）
  - `qwen_3_06b_base.safetensors`：[`split_files/text_encoders/qwen_3_06b_base.safetensors`](https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors)（切勿替换为其他尺寸 Qwen，Anima 内部 `LLMAdapter` 维度固定为 `1024`）
  - `qwen_image_vae.safetensors`：[`split_files/vae/qwen_image_vae.safetensors`](https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors)
- **RealESRGAN 动漫放大模型**：GitHub [`xinntao/Real-ESRGAN` Releases](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth)（`RealESRGAN_x4plus_anime_6B.pth`）。
- **ComfyUI Windows 便携包**：GitHub [`comfyanonymous/ComfyUI` Releases](https://github.com/comfyanonymous/ComfyUI/releases/latest)（下载 `ComfyUI_windows_portable_nvidia.7z` 并解压至 `ComfyUI-Local/ComfyUI_windows_portable/`）。
- **WD14 Tagger (`wd-vit-tagger-v3`)**：HuggingFace [`SmilingWolf/wd-vit-tagger-v3`](https://huggingface.co/SmilingWolf/wd-vit-tagger-v3/tree/main)（`model.onnx` 与 `selected_tags.csv`）。
- **Qwen3.5-9B 视觉 GGUF**：HuggingFace [`unsloth/Qwen3.5-9B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/main)（`Qwen3.5-9B-Q4_K_M.gguf` + `mmproj-F16.gguf`）。
- **Qwen3-VL-8B 视觉 GGUF（可选）**：HuggingFace [`Qwen/Qwen3-VL-8B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/tree/main)（`Qwen3VL-8B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen3VL-8B-Instruct-F16.gguf`）。
- **llama.cpp CUDA 运行时**：GitHub [`ggml-org/llama.cpp` Releases](https://github.com/ggml-org/llama.cpp/releases/tag/b12359)（默认自动拉取 `llama-b12359-bin-win-cuda-12.4-x64.zip` + `cudart-llama-bin-win-cuda-12.4-x64.zip`；`caption_model_adapter.py` 支持自动识别 `runtime/` 下任意包含 `llama-server.exe` 的新版本目录）。

</details>

---

## 项目亮点（Highlights）

1. **单入口多服务统一总控台（`Anima-Console`，端口 `8180`）**
   - 双击根目录 `启动总控台.bat` 即可打开集成面板，在一个窗口内切换 **训练工作台（`8189`）**、**图片生成器 ComfyUI（`8188`，按需启动省显存）**、**Pixiv 素材下载器（`8190`）** 与 **丹炉提示词库（`8191`）**。
   - 实时显示显卡显存与利用率，内置一键通知 ComfyUI 卸载缓存释放显存，以及跨四路服务的运行态防误杀锁（训练中、生图中、下载中、翻译中均自动禁止强停）。

2. **防标签污染的“双盲看图 + 准入守卫”打标管线（`Hybrid Caption` + `Caption Guard`）**
   - 爬取自插画站的文件名/作品标签往往夹杂大量非画面噪声（如商业宣传、游戏名、求赞词、多页合集里其他页的服饰标签）。
   - 本项目先用 `WD14` 与本地 `Qwen3.5-9B / Qwen3-VL-8B` **盲测看图**提取可见特征与衣物部件证据，再对文件名候选标签做逐项图像核验，**只有画面中真实可见的来源标签才会被确认写入**。
   - 训练启动前强制执行准入检查（`Caption Guard`）：每张图的描述与原图 `SHA-256` 强绑定（即使移动或重命名文件夹也能按内容哈希自动找回审核记录），拦截空描述、未核实风险项或改图后失效的旧描述。

3. **针对 11 GB 甜点显卡深度压榨的防溢出与断点恢复引擎**
   - 针对 Windows WDDM 在显存逼近上限（如 `1024×1024` 分辨率桶）时会悄悄溢出到共享系统内存、导致单步耗时暴涨 5~8 倍的问题，将高显存模式精确标定在 `skip_blocks=6`（峰值约 `9.4 GB`），兼顾最高吞吐与约 `1.8 GB` 安全余量；若遇极端 OOM 自动按 `6 -> 4 -> 0` 降块重试。
   - **跨服务显存自动礼让**：启动训练或视觉复核前，自动检查 ComfyUI 队列并卸载空闲模型缓存；若提示词库正在后台跑 Qwen 翻译，守护线程会在 `< 1 秒` 内自动中断让出 GPU 并保存已翻进度。
   - **完善的崩溃/暂停恢复**：训练中途暂停或意外中断后，可直接在界面选择任意历史步数检查点（`.safetensors`）一键续跑剩余步数，或直接将该中间检查点连同自动生成的专属工作流导入 ComfyUI 测试效果。

4. **只读解耦的丹炉提示词库 + 本地 Qwen 短词条自动汉化**
   - 独立 SQLite 索引库只读扫描每次训练冻结的快照，统计所有短标签与自然语言片段的图片覆盖率、批次引用数与历史演变，支持导出 CSV。
   - 内置多语种高频动漫词表映射，并可一键调用本地部署的 Qwen 模型对未收录的英文短词条（`<= 4` 词）批量补充简中释义，支持中英文双向检索。

5. **规范化分批归档的 Pixiv 素材采集器**
   - 采用独立 Edge 沙盒窗口登录 + Windows DPAPI 当前用户加密存储会话，不以明文落盘 Cookie。
   - 每次下载自动归档至 `source/<画师名>/<下载时间>-<数量>张` 批次目录，完整保留 `_metadata` 来源元数据，并支持跨历史批次按作品页码与 `SHA-256` 自动去重、先预览磁盘占用再下载。

---

## 缺点与局限性（Limitations & Trade-offs）

为了保持架构透明，使用前请了解本项目的客观局限：

1. **仅支持 Windows 平台，无跨平台支持**
   - 启动器（`.bat` / `.ps1`）、单实例命名互斥锁（`System.Threading.Mutex`）、进程树清理（`taskkill` / WMI `Win32_Process`）、盘符枚举以及 Pixiv 登录态的 `CryptProtectData`（DPAPI）加密全部基于 Windows 原生机制编写，无法直接在 Linux 或 macOS 上运行。
2. **首次部署需下载较大体积的模型权重与运行包**
   - 完整工作站（ComfyUI + 双底模 + 训练环境 + 9B 视觉模型）合计约需下载 `22 GB` 外部压缩包与模型（解压后占约 `35 GB`）；已内置 **`一键部署环境.bat`** 支持按需分档安装、断点续传与 `SHA-256` 自动核验（纯快速生图轻量档仅需下载约 `7.2 GB`）。
3. **专为 Anima 底模定制，非通用多架构训练器**
   - 训练参数（`networks.lora_anima`）、LoRA 权重兼容性头校验器（`lora_inspection.py`）和 ComfyUI 工作流生成器均围绕 `anima-base-v1.0` + `qwen_3_06b_base` 构建，不能直接用于训练 SD1.5、SDXL 或 Flux 模型。
4. **单机单卡串行设计**
   - 默认绑定 `cuda:0` 单卡运行；在 `11 GB ~ 12 GB` 显存级别上，训练、9B 视觉打标和 ComfyUI 生图属于互斥重负载任务，需串行交替执行，不支持多卡并行或后台排队调度队列。
5. **轻量单文件 Web 架构，仅限本机单人使用**
   - 各子服务均基于 Python 标准库 `ThreadingHTTPServer` 与原生单文件 HTML/JS 构建（零 Node/前端打包依赖），虽然部署极简且带有 Host / Origin / CSRF Token 校验，但**严格仅限本机 `127.0.0.1` 环回访问**，未设计多用户鉴权，切勿通过反向代理或端口转发暴露至公网。

---

## 目录与端口一览

| 模块 | 默认端口 | 单独启动脚本 | 目录位置 | 核心职责 |
| :--- | :---: | :--- | :--- | :--- |
| **Anima-Console** | `8180` | `启动总控台.bat` | `Anima-Console/` | 统一多标签页总控台、显存监控、服务启停与防误杀锁 |
| **ComfyUI** | `8188` | `ComfyUI-Local\启动ComfyUI.bat` | `ComfyUI-Local/` | 本地生图推理、自动接收训练导出的 LoRA 与专属工作流 |
| **Training UI** | `8189` | `Anima-Training\启动训练界面.bat` | `Anima-Training/training-ui/` | 素材扫描、双盲 AI 打标复核、准入守卫、LoRA 训练/续训/崩溃恢复 |
| **Pixiv Downloader** | `8190` | `Anima-Training\启动Pixiv素材下载.bat` | `Anima-Training/pixiv-downloader/` | 画师作品检索、下载量预览、按时间-数量分批归档与去重 |
| **Prompt Library** | `8191` | `Anima-Training\prompt-library\启动提示词库.bat` | `Anima-Training/prompt-library/` | 历史训练快照词频统计、覆盖率分析、本地 Qwen 短词条翻译 |
| **Vision Runtime** | `8192 / 8193` | 按需后台自动拉起 | `Anima-Training/caption-models/` | 按需临时拉起的本地 `llama-server` 视觉复核（`8192`）与词库翻译（`8193`） |

---

## 致谢与许可说明

- `Anima-Training/sd-scripts-main` 基于 [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)（Apache-2.0 License）构建与扩展。
- 请遵守所使用底模（Anima、Qwen、WD14、RealESRGAN）及图像素材来源平台的各自许可证与使用条款。
