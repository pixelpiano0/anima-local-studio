# Anima Local Studio（Anima 本地生图与 LoRA 训练一体工作台）

面向 **Anima 动漫大模型** 打造的纯本地、全链路一体化工作站：在一个统一的本地 Web 总控台中，串联 **Pixiv 素材采集归档 → 双盲视觉打标与防污染准入复核 → 8GB / 11GB+ 家用显卡友好的 LoRA 训练/断点续训 → 提示词库统计与本地 Qwen 翻译 → ComfyUI 开箱自带中文工作流一键生图**。

---

> [!IMPORTANT]
> ## 硬件配置要求（必读）
>
> 本项目针对单机本地推理与训练设计，运行前请确认满足以下硬件条件：
>
> | 硬件项 | 最低可用配置（实机验证基准） | 推荐配置 | 说明 |
> | :--- | :--- | :--- | :--- |
> | **显卡 (GPU)** | **NVIDIA CUDA 显卡，物理显存 >= 8 GB**（内置 **经济模式 · 约 6.5 GB**，适配 RTX 3060 Ti / 3070 / 4060 / 4060 Ti 8G 等主流 8 GB 家用显卡；已在 **RTX 2080 Ti 11 GB** 与 `6.5 GB` 限额下完整调优验证） | **RTX 2080 Ti 11GB / 3060 12GB / 4070 12GB / 4070 Ti Super 16GB 及以上** | **不支持 AMD / Intel 核显或纯 CPU 训练**。提供 **高显存档（约 9.5 GB，11G/12G+）**、**低显存档（约 7.5 GB，10G）** 与 **经济模式（约 6.5 GB，8G 显卡默认自动启用）** 三档全链路保护，8 GB 显卡亦可流畅跑通生图、9B/8B 视觉打标、词库翻译与 LoRA 训练。 |
> | **系统内存 (RAM)** | **>= 16 GB**（需开启系统虚拟内存页面文件） | **>= 32 GB** | 加载底模、缓存潜空间 `.npz`、运行 ComfyUI、异步块交换（`blocks_to_swap`）与 `llama.cpp` 混合卸载均需充足主机内存。 |
> | **硬盘空间 (SSD)** | **>= 50 GB 可用固态硬盘空间** | **>= 80 GB NVMe SSD** | 仓库本体仅约 `23 MB`，但**完整全套外部模型权重、ComfyUI 便携包与独立 Python 运行时合计约占 `32 ~ 40 GB`**（纯快速生图轻量档仅需约 `12 ~ 15 GB`），强烈建议放在固态硬盘。 |
> | **操作系统** | **Windows 10 / 11 64-bit** | **Windows 11 64-bit** | 依赖 Windows 原生 PowerShell 5.1+、进程管理与 DPAPI 本机凭据加密；可选的 Pixiv 窗口登录功能需本机装有 **Microsoft Edge**。 |
>
> **三档显存模式完整共存、随时一键热切换（`8180` 总控台顶栏与 `8189` 训练工作台双向实时同步）：**
> - **保留完整标准链路（`高显存档 · 约 9.5 GB` / `低显存档 · 约 7.5 GB`）**：11 GB / 12 GB+ 主力显卡默认运行原汁原味的全速链路（训练保留 `6` 块激活、9B 视觉模型全量 `-ngl 99` 上卡、ComfyUI 全速智能显存缓存），不损失一丁点吞吐速度，随时可在顶栏下拉框自由来回切换；
> - **生图端经济模式 (`8188`)**：内置 `VAEDecodeTiled` 分块解码 + 原生 `comfy-aimdo` 零重启热切模块（`anima_vram_mode_bridge.py`），**切换显存模式时毫秒级实时生效，无需重启 ComfyUI、不丢失当前工作流画布状态**（`896×1344` + `2x` 高清放大整卡峰值实测约 `5.7–6.2 GB`）；
> - **9B/8B 双盲视觉打标与词库翻译 (`8189` / `8191`)**：经济模式下保留 GPU 视觉投影头高速识图 + 按实时余量动态混合卸载 LLM 层（将原本 `~9.5 GB` 峰值压至 `~6.1–6.3 GB`，切回标准档立即恢复 `-ngl 99` 全量上卡）；
> - **LoRA 训练端 (`8189`)**：三档并存——**高显存档（约 9.5 GB，11G/12G+ 推荐）**、**低显存档（约 7.5 GB，10G 适用）** 与 **经济模式（约 6.5 GB，8G 显卡首次自动默认，`blocks_to_swap=8` 异步交换 + `AdamW8bit` + `split_attn`）**。

---

## 重大更新说明：全工作流 6.5 GB 经济模式（8 GB 显卡适配）与显存分档原理

### 一、本次更新了什么？

本次更新在不改动、不阉割原有 **`高显存档（约 9.5 GB）`** 与 **`低显存档（约 7.5 GB）`** 全速链路的前提下，新增了覆盖 **训练、9B 双盲打标、词库本地翻译、ComfyUI 高清生图** 四大环节的 **`经济模式（预期整卡占用约 6.5 GB）`**，彻底打通 **RTX 3060 Ti / 3070 / 4060 / 4060 Ti 8 GB** 等主流 8 GB 家用显卡的全流程本地闭环：

1. **LoRA 训练引擎新增 `6.5 GB 经济模式`（`Anima-Training/training-ui/`）**
   - 启用双流 **`blocks_to_swap=8` 异步 CPU/GPU 块交换 + `AdamW8bit` 量化优化器 + `split_attn` 分块注意力 + `expandable_segments:True` 弹性无碎片显存池**；
   - 在最严苛的 **`1024×1024` 五种长宽比分桶满载**压测下，整卡峰值（含 Windows 桌面与浏览器常驻）实测稳压在 **`6.10 GiB`（`6,249 MiB`）**；若遇后台高占用极端环境还会自动二次降级至 `blocks_to_swap=14`（`~5.7 GiB`）兜底续跑。
2. **9B / 8B 双盲视觉打标与词库翻译动态混合卸载（`caption_model_adapter.py`）**
   - 检测到经济模式或显存余量不足时，`llama-server` **保留 GPU 视觉投影头高速编码**（避开纯 CPU 视觉编码慢 5 倍的瓶颈），同时按实时显存余量动态计算 `-ngl` 将部分 LLM 层分流至多线程 CPU，把 `Qwen3.5-9B` 整卡峰值从原本的 **`9.46 GiB`（`9,685 MiB`）** 直降至 **`6.13 GiB`（`6,281 MiB`）**。
3. **ComfyUI 分块解码与 `~40–60 ms` 零重启毫秒级显存热切（`anima_vram_mode_bridge.py`）**
   - 内置主力工作流 `Anima-Turbo-v1.2-Studio.json` 与训练导出母版 `Anima-Turbo.json` 原位升级为原生 **`VAEDecodeTiled` 分块解码**，消除大图解码瞬时尖峰；
   - 新增 ComfyUI 原生 `comfy-aimdo` 运行时桥接模块，**在 `8180` 总控台右上角或 `8189` 训练台切换显存档位时仅需 `~40–60 ms` 实时生效，完全无需重启 ComfyUI 进程、不刷新画布、不丢失正在编写的提示词**；经济模式下 `896×1344 + 2x 超分（1792×2688）` 整卡峰值从 **`8.24 GiB`** 降至 **`5.68 GiB`**。
4. **三档完整共存与双向实时同步**
   - `8 GB` 显卡首次部署默认预选 **经济模式（6.5G）**，`11 GB / 12 GB+` 显卡默认保持 **标准高显存档（9.5G）**；用户可随时在总控台顶栏一键来回切换，8G 卡不爆显存，大显存卡不降吞吐。
5. **一键部署全链路国内加速闭环（`setup_studio.ps1` / `setup_assets.py`）**
   - 补齐此前仅加速 HuggingFace 与普通 PyPI、导致国内直连 `ComfyUI` / `llama.cpp`（GitHub Releases）或 `PyTorch cu128` 卡慢的短板：现在选择国内加速（或自动探测到海外直连受限）时，自动启用 **HF-Mirror 模型源 + GitHub Releases 多节点加速池（内置二进制文件头魔数防劫持与 `< 128 KiB/s` 低速自动切源断点续传）+ 上海交大/南大 `PyTorch cu128` 镜像 + 清华/阿里 PyPI 与 `uv` 轮子 + 华为云/阿里云 Python 便携包与 `7-Zip` 解压组件**。
6. **首屏直达画布 + 按部署档位自适应裁剪的文生图/图生图 Studio 工作流体系（`workflow_distributor.py` / `anima_starter_workflow.js`）**
   - **打开生图台即铺好画布**：彻底替换 ComfyUI 官方首屏默认的 SD 1.5 空壳占位图，新用户首次打开 `8188` 图片生成器直接在画布中央铺开专属四分区主力工作流 `Anima-Turbo-v1.2-Studio.json`，到手一键即出图；
   - **按已部署环境零报错裁剪**：轻量档（或尚无本地 LoRA 时）自动移除空 LoRA 节点直连采样器并屏蔽未安装的 `Base` 模板，练出或放入 LoRA 后自动原地升级解锁双槽 `Lora1 / Lora2`；完整档/训练档额外加配 `30步/CFG4` 标准底座台 `Anima-Base-v1.0-Studio.json`；
   - **五分区图生图主力台重构**：`Anima-Image2Image-Start.json` 全面升级为彩色五分区布局，内置 `denoise` 三档重绘幅度便签、原图 `1.0 MP`（64 对齐）等比规整、双向 `VAE` 分块编解码、双槽可选 LoRA 与 `2x` 动漫高清超分分支，并支持 `Base v1.0` 与 `Turbo v1.2` 全档位自动适配。

---

### 二、为什么只是跑 Anima 本地生图明明对显存要求不高，却必须对显存设置不同档位？

很多初次接触的朋友会有疑问：*“Anima 的生图底模只有 `2.1B` 参数（`BF16` 权重仅 `3.90 GiB`），连 6G/8G 显卡单跑一张文生图都很轻松，为什么要大费周章设计 `9.5G / 7.5G / 6.5G` 三档显存模式？”*

原因在于：**“单跑一张裸生图”与“跑通洗标 → 炼丹 → 翻译 → 超分全链路工作站”在物理显存账本上完全是两码事**，背后有三个客观硬件规律：

1. **全链路工作站里藏着三座远超“裸底模 `3.9 GiB`”的显存洪峰**
   - **洪峰 ①：`1024×1024` 原生精度 LoRA 训练的反向传播与多分桶碎片**。生图推理是“算完一层扔一层”，而训练必须同时驻留底模权重、反向传播中间激活图、梯度张量以及 `AdamW` 双动量状态；一旦素材集包含横图、竖图、方图等多种长宽比分桶，PyTorch 传统缓存池还会在切桶时额外膨胀出 **`~750–980 MiB` 的缓存碎片尖峰**（哪怕开了全量梯度检查点的 `7.5G 低显存档`，遇到 5 分桶 `1024×1024` 也会在瞬时冲到 **`7.92 GiB / 8,113 MiB`**，贴死 8G 卡的 `8,192 MiB` 物理极限）。
   - **洪峰 ②：负责双盲洗标和翻译的 `Qwen3.5-9B` 多模态大脑（`90 亿` 参数）比画图底模大 3 倍以上**。即使采用 `Q4_K_M` 量化，语言主干（`5.29 GiB`）+ `FP16` 视觉投影头（`0.86 GiB`）+ 高清图像 Token 激活与 KV 缓存全量上卡时，整卡占用高达 **`9.46 GiB`**——如果不做分档混合卸载，8 GB 显卡在第一步“AI 洗标”就会直接炸显存。
   - **洪峰 ③：Windows 系统基线 + ComfyUI 多模型常驻缓存叠加**。Windows 10/11 桌面合成器（DWM）与浏览器本身常驻吃掉 **`1.1 ~ 1.4 GiB`** 显存；ComfyUI 默认为了二次出图快，会把文本编码器（`1.11 GiB`）、主模型（`3.90 GiB`）、VAE（`0.24 GiB`）和 `RealESRGAN` 超分特征全部留在显存里不释放，整卡峰值直接来到 **`8.24 GiB`**。
2. **峰值超限导致显存溢出的两种后果：直接 OOM 崩盘，或更隐蔽的「WDDM 共享内存降速地狱」**
   - 当某一瞬间的显存峰值越过显卡物理红线（如 `8 GB = 8,192 MiB`）时，轻则直接抛出 `CUDA out of memory` 导致训练/打标中断；
   - **更常见也更隐蔽的情况**是：Windows WDDM 驱动没有报错，而是悄悄把溢出的几百 MB 张量挪进了主板系统内存（任务管理器里的“共享 GPU 内存”）。一旦训练循环每一步都要跨低速 PCIe 总线来回读写系统内存，**单步训练或生图速度会瞬间暴跌 `5 ~ 8 倍`**（原本 `1.8 秒/步` 直接卡成 `12~15 秒/步`）！
3. **为什么不干脆“一刀切”让所有显卡都只跑 6.5G 经济模式？**
   - 因为压低显存水位是有调度代价的（CPU/GPU 异步块交换、`8-bit` 优化器量化状态、9B 模型部分层走 CPU 运算、生图模型用完即卸）；
   - 对于拥有 **`11 GB / 12 GB / 16 GB+`** 显存的用户，物理空间明明足够，就应当使用 **`9.5 GB 高显存档`** 让激活块和模型全量常驻显存，榨干满血吞吐速度；`10 GB` 显卡适合 **`7.5 GB 低显存档`**；而 **`8 GB` 家用显卡**切入 **`6.5 GB 经济模式`** 即可在 `8.0 GiB` 红线下方留出近 `1.5 ~ 1.9 GiB` 的安全缓冲带。**分档共存 + 毫秒级热切，才能做到小显存卡绝不溢出、大显存卡绝不陪跑降速。**

![Anima LoRA 训练三档显存模式占用对比与物理溢出红线](docs/images/vram_modes_training_comparison.png)

| 显存模式档位 | 预期整卡占用 | 1024×1024 五分桶训练实测峰值 | 9B 视觉打标实测峰值 | ComfyUI 生图+2x超分峰值 | 对 8 GB 显卡（`8,192 MiB`）的溢出判定与推荐场景 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **高显存档 (`fast`)** | **约 `9.5 GB`** | `9.42 GiB` (`9,646 MiB`) | `9.46 GiB` (`9,685 MiB`) | `8.24 GiB` (`8,433 MiB`) | **峰值严重超限（`+1.4 GiB`）→ 8G 卡必触发 OOM 或 WDDM 暴跌降速**；强烈推荐 **11GB / 12GB+** 显卡满血使用 |
| **低显存档 (`safe`)** | **约 `7.5 GB`** | `7.92 GiB` (`8,113 MiB`) | `9.46 GiB` (`9,685 MiB`) | `8.24 GiB` (`8,433 MiB`) | **训练距 8G 红线仅剩 `79 MiB`、打标/超分仍超限 → 峰值极易临界溢出**；适合 **10GB** 显卡 |
| **经济模式 (`eco`)** | **约 `6.5 GB`** | **`6.10 GiB` (`6,249 MiB`)** | **`6.13 GiB` (`6,281 MiB`)** | **`5.68 GiB` (`5,818 MiB`)** | **全链路稳压在 `6.5 GB` 预期内（留足 `~1.9 GiB` 余量）→ 彻底杜绝溢出**；**8GB 家用显卡默认推荐** |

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

- **全链路国内网络加速（零死角覆盖）**：选择档位后，向导会询问下载源。选 **`[1] 自动探测`**（直连受限或中途持续低于 `128 KiB/s` 会自动无缝切国内节点并保留 `.part` 续传）或 **`[2] 强制全链路国内加速`**，脚本会将 **HuggingFace 模型（`hf-mirror.com`）、GitHub Releases 压缩包（`ComfyUI` / `llama.cpp` 多节点加速池自动回退）、`RealESRGAN`（HF-Mirror 双源）、`PyTorch CUDA cu128`（上海交大/南大镜像）、Python 依赖与 `uv`（清华/阿里源）、Python 3.12 便携包与 `7-Zip`（华为云/阿里云源）** 全部切至国内高速链路。
- **断网无损续传 + 文件头防劫持 + SHA-256 强校验**：下载中途可随时关闭窗口或按 `Ctrl+C` 暂停，已下载进度保存在 `.part` 临时文件中，**下次重新运行或跨节点自动切源时均直接从断点处 `HTTP 206` 继续拉取**；内置二进制文件头魔数校验（自动剔除异常代理返回的 HTML 错误页）与完整 64 位 `SHA-256` 校验（定义于 [`assets.manifest.json`](assets.manifest.json)），杜绝坏包入库。
- **命令行进阶用法（支持 0 字节写盘的新手演练 / CI 体检）**：
  ```powershell
  .\scripts\setup_studio.ps1 -Action Check                              # 仅打印本地环境与模型就绪体检表
  .\scripts\setup_studio.ps1 -Action DryRun                             # 无损沙盒演练（模拟空白电脑首次部署并实测外链连通性，0 字节写盘）
  .\scripts\setup_studio.ps1 -Action Full -Mirror cn                    # 全自动无人值守使用全链路国内源完整部署（自动启用 GitHub 加速池）
  .\scripts\setup_studio.ps1 -Action Turbo -Mirror cn -GhProxy https://edgeone.gh-proxy.com  # 可选：手动指定最高优先级的自定义 GitHub 加速前缀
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
> **开箱直达画布、按部署档位智能裁剪适配，无需自己连节点或到处找工作流！**
> 本项目内置了专为 Anima 调优的四分区主力工作流体系（由 `scripts/workflow_distributor.py` 与前端扩展自动驱动）。当你完成任意档位部署并打开 **图片生成器 (`8188`)** 时：
> - **首屏自动铺开**：系统会**直接在画布中央自动打开适配你当前环境的四分区主力台 `Anima-Turbo-v1.2-Studio.json`**（同时置顶收藏于左侧「工作流（Workflows）」菜单，默认简中界面），点一下右上角运行即可立刻出第一张图！
> - **按已部署版本智能派生（零缺模型报错）**：
>   - **快速生图轻量档 (`[2]`) / 尚无本地 LoRA 时**：自动派发**纯净直连版**（移除空 `LoraLoaderModelOnly` 节点避免缺模型弹窗与误触报错，并自动屏蔽未安装 `anima-base-v1.0` 的模板；图生图模板也会自动切换为 `Turbo v1.2` 8 步内核）；一旦日后放入或练出首个 `.safetensors` LoRA，工作流会自动原地升级解锁双槽 `Lora1 / Lora2`！
>   - **全功能档 (`[1]`) / 训练档 (`[3]`)**：同时派发 `Turbo v1.2` 极速四分区台与 **`Anima-Base-v1.0-Studio.json`（30 步 / CFG 4 未蒸馏标准底座四分区台）**；若自定义精简安装未下载 `RealESRGAN`，也会自动裁剪第 ④ 超分分区保证直出无阻。
>
> | 自动分发的适配工作流 | 适用部署档位与参数 | 核心定位与自适应行为 |
> | :--- | :--- | :--- |
> | **`Anima-Turbo-v1.2-Studio.json`（★ 首屏默认自动打开 & 置顶）** | 全档位通用（`anima-turbo-v1.2` · `8 步` / `CFG 1` / `896×1344`） | **四分区全能主力台**：内置调参速查便签、`VAEDecodeTiled` 分块解码（8G 显卡友好）及 2x 动漫超分分支；无本地 LoRA 时自动纯净直连防报错，有 LoRA 时自动挂载双槽可选 `Lora1 / Lora2`（按 `Ctrl+B` 激活） |
> | **`Anima-Base-v1.0-Studio.json`（★ 完整档/训练档自动加配）** | `[1]` 完整档 / `[3]` 训练档（`anima-base-v1.0` · `30 步` / `CFG 4`） | **未蒸馏标准底座四分区主力台**：保持与 Studio 一致的清晰四分区布局，专为精细原味直出与验收自训 LoRA 设计（轻量档 `[2]` 自动隐藏防缺模型报错） |
> | **`Anima-Text2Image-Start.json`** | 全档位通用（`1344×768` 横屏） | **新手极简横屏直出模板**：节点最少、内置分块解码，适合 16:9 壁纸快速尝鲜 |
> | **`Anima-Image2Image-Start.json`（★ 收藏置顶 · 五分区图生图主力台）** | 全档位自适应（有 Base 用 `30步/CFG4/denoise 0.35`，轻量档自动切 `Turbo 8步/CFG1/denoise 0.40`） | **五分区图生图重绘/垫图/转画风主力台**：内置 `denoise` 三档重绘幅度速查便签、原图 `1.0 MP`（64 对齐）等比规整、双向 `VAE` 分块编解码（8G 显卡友好）、自适应双槽可选 LoRA 及 `2x` 动漫高清超分分支 |
> | **`Anima-Turbo.json`** | 全档位通用（`896×1344`） | **竖屏超分标准模板 & 训练自动导出母版**：供训练引擎完成后自动衍生生成专属 LoRA 验收工作流 |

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
     - **8G 显卡 / 经济模式自动降峰**：检测到 8 GB 显卡或已开启 **「经济模式（约 6.5 GB）」** 时，`llama-server` 会保留 GPU 视觉投影头加速并按物理余量动态混合卸载部分 LLM 层，把 9B/8B 视觉复核显存峰值从原本的 `~9.5 GB` 稳压至 `<= 6.5 GB`。
3. **采纳描述并通过「准入守卫（Caption Guard）」**
   - AI 生成的内容会先进入下方的 **「待采纳建议」**，不会直接覆盖你的 `.txt`。
   - 点击 **「批量采纳规则通过的建议」** 将无冲突描述一键写入 `.txt`；若个别图片被标记为“存在颜色冲突 / 遮挡待核实”，点击 **「下一张需重点检查」** 对照原图核对修改，勾选风险确认后采纳。
4. **启动防溢出 LoRA 训练（支持 8GB 经济模式 / 10GB 低显存档 / 11GB+ 高显存档，底模自动使用 `anima-base-v1.0`）**
   - 选择 **「训练新 LoRA」**（或选 **「从已有 LoRA 续训」** 在旧成果上增量学习新图）。
   - 填写专属触发词（例如 `mystyle`，生图时加在提示词开头即可召唤该风格），训练步数首次建议 `200 ~ 300` 步（每 `100` 步保存一次中间快照）。
   - **三档显存模式（8G 显卡首次启动自动默认选中「经济模式」）**：
     - **高显存档（约 9.5 GB，`11 GB / 12 GB+` 推荐）**：锁定 `skip_blocks=6`（峰值压在 `~9.4–9.5 GB`），彻底避开 Windows WDDM 溢出到共享系统内存导致暴跌 5~8 倍速的暗坑；万一显存吃紧会自动按 `6 -> 4 -> 0` 降级重试。
     - **低显存档（约 7.5 GB，`10 GB` 显卡适用）**：进一步收紧常驻激活占用，留足系统余量。
     - **经济模式（约 6.5 GB，`8 GB` 家用显卡推荐，如 RTX 3060 Ti / 3070 / 4060 / 4060 Ti 8G）**：启用 `blocks_to_swap=8` 异步块交换 + `AdamW8bit` + `split_attn`，联动生图端 `VAEDecodeTiled` + `--vram-headroom` 动态水位保护（`896×1344` + `2x` 高清放大约 `6.4–6.5 GB`）以及打标/词库翻译的动态混合卸载，让 8 GB 显卡全流程稳压在 `~6.5 GB` 以内；与标准高显存档完全共存，可在 `8180` 总控台顶栏或 `8189` 训练设置中随时来回切换。
   - 点击开始训练即可实时查看进度与 Loss；中途暂停或断电重启后，可直接在界面选中历史任务继续跑完剩余步数。
5. **在 ComfyUI 一键验收成果 & 检索丹炉词库（`8191`）**
   - 训练跑完并通过有限值（`finite`）权重自检后，系统会自动将 `.safetensors` 放入 ComfyUI 的 `models/loras/`，并在 `user/default/workflows/` 生成同名的专属工作流（自动挂载 `anima-base-v1.0` + 你的新 LoRA + 触发词 + `VAEDecodeTiled` 分块解码）。回到 **图片生成器** 刷新页面打开该工作流即可直接出图验货！
   - 切到 **「提示词库 (8191)」**，系统已自动统计你历次训练快照中所有词条的覆盖率与出现频次；点击界面上的本地翻译按钮，还能调用本地 Qwen 把生僻英文短标签批量汉化成简中词典（8G 卡/经济模式下同样自动走动态层混合卸载，峰值 `<= 6.5 GB`），方便日后写提示词直接勾选复制。

---

## 常见问题排障（FAQ）

- **Q1：国内网络运行 `一键部署环境.bat` 时，遇到个别 GitHub 节点波动或想用迅雷/IDM 手动加速怎么办？**
  - 最新版向导在选 **`[2] 强制全链路国内加速`**（或 `[1] 自动探测` 识别到海外受限）时，已内置多节点 GitHub Releases 加速池（`edgeone.gh-proxy.com` / `gh-proxy.org` 等）与 `< 128 KiB/s` 低速自动换源断点续传，无需手动传参即可全套国内加速。
  - 若你有自建或偏好的加速站，仍可通过 `一键部署环境.bat -Action Full -Mirror cn -GhProxy https://你的GitHub加速站` 指定首选前缀；或者用下载工具把完整压缩包（务必 **100% 下载完成**后再移动）放入 `.runtime/downloads/` 目录，重新双击 `一键部署环境.bat` 会自动校验文件头并直接解压。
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

3. **覆盖 8 GB ~ 12 GB+ 家用显卡的三档防溢出与断点恢复引擎**
   - 针对 Windows WDDM 在显存逼近上限（如 `1024×1024` 分辨率桶）时会悄悄溢出到共享系统内存、导致单步耗时暴涨 5~8 倍的问题，提供三档精确标定：**高显存档（约 `9.5 GB`，`skip_blocks=6`，11G/12G+ 推荐）**、**低显存档（约 `7.5 GB`，10G 适用）** 与 **经济模式（约 `6.5 GB`，`blocks_to_swap=8` 异步交换 + `AdamW8bit` + `split_attn`，8G 显卡默认启用）**，并在经济模式下全链路联动 ComfyUI `VAEDecodeTiled` + `comfy-aimdo` 零重启热切模块与 `llama.cpp` 动态混合卸载。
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
   - 默认绑定 `cuda:0` 单卡运行；在 `8 GB ~ 12 GB` 显存级别上，训练、9B 视觉打标和 ComfyUI 生图属于互斥重负载任务，需串行交替执行，不支持多卡并行或后台排队调度队列。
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
