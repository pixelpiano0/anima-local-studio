# Anima Local Studio（Anima 本地生图与 LoRA 训练一体工作台）

面向 **Anima 动漫大模型** 打造的纯本地、全链路一体化工作站：在一个统一的本地 Web 总控台中，串联 **Pixiv 素材采集归档 → 双盲视觉打标与防污染准入复核 → 11GB 显卡友好的 LoRA 训练/断点续训 → 提示词库统计与本地 Qwen 翻译 → ComfyUI 一键工作流生图**。

---

> [!IMPORTANT]
> ## 硬件配置要求（必读）
>
> 本项目针对单机本地推理与训练设计，运行前请确认满足以下硬件条件：
>
> | 硬件项 | 最低可用配置（实机验证基准） | 推荐配置 | 说明 |
> | :--- | :--- | :--- | :--- |
> | **显卡 (GPU)** | **NVIDIA CUDA 显卡，物理显存 >= 11 GB**（已在 **RTX 2080 Ti 11 GB** 完整调优验证） | **RTX 3060 12GB / 4070 12GB / 4070 Ti Super 16GB 及以上** | **不支持 AMD / Intel 核显或纯 CPU 训练**。11 GB 显卡已内置 `skip_blocks=6`（峰值约 `9.4 GB`）与 `safe` 低显存档（约 `7 GB`），8 GB 显卡仅可尝试低显存档且无法流畅运行 9B 视觉复核。 |
> | **系统内存 (RAM)** | **>= 16 GB**（需开启系统虚拟内存页面文件） | **>= 32 GB** | 加载底模、缓存潜空间 `.npz`、运行 ComfyUI 与 `llama.cpp` 视觉服务均需较多主机内存。 |
> | **硬盘空间 (SSD)** | **>= 50 GB 可用固态硬盘空间** | **>= 80 GB NVMe SSD** | 仓库本体仅约 `23 MB`，但**外部模型权重、ComfyUI 便携包与独立 Python 运行时合计约需 `38 ~ 45 GB`**，且训练快照读写强烈依赖 SSD。 |
> | **操作系统** | **Windows 10 / 11 64-bit** | **Windows 11 64-bit** | 强依赖 PowerShell 5.1+、Windows 进程管理与 DPAPI 本机凭据加密；可选的 Pixiv 窗口登录功能需本机装有 **Microsoft Edge**。 |

---

> [!WARNING]
> ## 直接使用本项目的资源配置注意事项（必读）
>
> **本 Git 仓库仅包含源代码、前端界面、启动脚本、`sd-scripts` 训练后端与 ComfyUI 工作流模板，不包含任何大模型权重（`.safetensors` / `.gguf` / `.onnx`）、Python 便携环境、ComfyUI 本体及个人素材数据。**
>
> 克隆仓库后**不能直接双击运行**，请严格按照下方目录结构自行准备并放置对应运行环境与模型文件（路径与文件名必须一致）：
>
> ### 1. 必需的外部目录与资源清单
>
> ```text
> <项目根目录>/
> ├── 启动总控台.bat
> ├── Anima-Console/                     # [仓库自带] 8180 统一总控台
> ├── Anima-Training/
> │   ├── requirements.txt               # [仓库自带] Python 依赖清单
> │   ├── sd-scripts-main/               # [仓库自带] Anima LoRA 训练脚本
> │   ├── training-ui/                   # [仓库自带] 8189 训练与标注工作台
> │   ├── pixiv-downloader/              # [仓库自带] 8190 Pixiv 素材下载器
> │   ├── prompt-library/                # [仓库自带] 8191 丹炉提示词库
> │   │
> │   ├── python/                        # [需自行配置] Python 3.13 (64-bit) 独立环境
> │   │   ├── python.exe                 # 需安装 PyTorch (CUDA) 及 requirements.txt
> │   │   └── python313._pth             # 若使用嵌入式包，需开启 `import site` 并加入 `../sd-scripts-main`
> │   │
> │   ├── cache/
> │   │   └── wd-vit-tagger-v3/          # [需自行下载] SmilingWolf/wd-vit-tagger-v3 快速打标模型
> │   │       ├── model.onnx             # SHA256 前缀: 35f23693620b...
> │   │       └── selected_tags.csv      # SHA256 前缀: 298633d94d00...
> │   │
> │   └── caption-models/                # [需自行下载] 本地视觉复核与词条翻译模型 (llama.cpp)
> │       ├── runtime/llama-b12359-cuda12.4/
> │       │   └── llama-server.exe       # 来自 ggml-org/llama.cpp b12359 Windows CUDA 版及 cudart DLL
> │       ├── qwen3.5-9b/                # 默认主力精度模型（推荐）
> │       │   ├── Qwen3.5-9B-Q4_K_M.gguf # unsloth/Qwen3.5-9B-GGUF (~5.42 GB)
> │       │   └── mmproj-F16.gguf        # unsloth/Qwen3.5-9B-GGUF (~875 MB)
> │       └── qwen3-vl-8b/               # 可选备选视觉模型（二选一或同时保留）
> │           ├── Qwen3VL-8B-Instruct-Q4_K_M.gguf
> │           └── mmproj-Qwen3VL-8B-Instruct-F16.gguf
> │
> └── ComfyUI-Local/
>     ├── Anima-Turbo.json               # [仓库自带] 训练导出与生图工作流模板
>     ├── Start-ComfyUI.ps1              # [仓库自带] 单实例守护启动脚本
>     └── ComfyUI_windows_portable/      # [需自行解压] 官方 ComfyUI Windows Portable (NVIDIA 版)
>         ├── python_embeded/python.exe
>         └── ComfyUI/models/            # [需自行放入以下模型文件]
>             ├── diffusion_models/
>             │   ├── anima-base-v1.0.safetensors        # 训练底模 & 标准生图底模 (~3.99 GB，必需)
>             │   └── anima-turbo-v1.1.safetensors       # 快速生图底模 (~3.99 GB，工作流模板可选)
>             ├── text_encoders/
>             │   └── qwen_3_06b_base.safetensors        # Anima 专用文本编码器 (~1.14 GB，必需，不可替换为大参数 Qwen)
>             ├── vae/
>             │   └── qwen_image_vae.safetensors         # Anima 专用 VAE (~242 MB，必需)
>             └── upscale_models/
>                 └── RealESRGAN_x4plus_anime_6B.pth     # 工作流高清放大节点模型 (~17 MB)
> ```
>
> ### 2. 公开模型参考获取渠道
> - **WD14 Tagger (`wd-vit-tagger-v3`)**：HuggingFace `SmilingWolf/wd-vit-tagger-v3`（下载 `model.onnx` 与 `selected_tags.csv`，注意代码会校验官方文件 SHA-256 以防损坏）。
> - **Qwen3.5-9B 视觉 GGUF**：HuggingFace `unsloth/Qwen3.5-9B-GGUF`（`Qwen3.5-9B-Q4_K_M.gguf` + `mmproj-F16.gguf`）。
> - **Qwen3-VL-8B 视觉 GGUF**：HuggingFace `Qwen/Qwen3-VL-8B-Instruct-GGUF`（`Qwen3VL-8B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen3VL-8B-Instruct-F16.gguf`）。
> - **llama.cpp CUDA 运行时**：GitHub `ggml-org/llama.cpp` Releases（配置路径默认对应 `llama-b12359-bin-win-cuda-12.4-x64.zip` + `cudart-llama-bin-win-cuda-12.4-x64.zip`，若使用更新版本可在 `Anima-Training/training-ui/caption_model_adapter.py` 中修改 `RUNTIME` 常量）。
> - **Anima 底模组件**：放入对应的 `anima-base-v1.0.safetensors`、`qwen_3_06b_base.safetensors`（切勿替换为其他尺寸 Qwen，Anima 内部 `LLMAdapter` 维度固定为 `1024`）及 `qwen_image_vae.safetensors`。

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
2. **首次环境搭建需要手动准备大量大体积文件**
   - 由于未编写自动下载器且模型体积近 `40 GB`，新用户必须手动配置便携版 Python、ComfyUI 及多个 GGUF / Safetensors / ONNX 模型后才能完整跑通所有模块。
3. **专为 Anima 底模定制，非通用多架构训练器**
   - 训练参数（`networks.lora_anima`）、LoRA 权重兼容性头校验器（`lora_inspection.py`）和 ComfyUI 工作流生成器均围绕 `anima-base-v1.0` + `qwen_3_06b_base` 构建，不能直接用于训练 SD1.5、SDXL 或 Flux 模型。
4. **单机单卡串行设计**
   - 默认绑定 `cuda:0` 单卡运行；在 `11 GB ~ 12 GB` 显存级别上，训练、9B 视觉打标和 ComfyUI 生图属于互斥重负载任务，需串行交替执行，不支持多卡并行或后台排队调度队列。
5. **轻量单文件 Web 架构，仅限本机单人使用**
   - 各子服务均基于 Python 标准库 `ThreadingHTTPServer` 与原生单文件 HTML/JS 构建（零 Node/前端打包依赖），虽然部署极简且带有 Host / Origin / CSRF Token 校验，但**严格仅限本机 `127.0.0.1` 环回访问**，未设计多用户鉴权，切勿通过反向代理或端口转发暴露至公网。

---

## 快速启动步骤

1. 按上方 **「直接使用本项目的资源配置注意事项」** 配齐 `Anima-Training/python`、`Anima-Training/caption-models`、`Anima-Training/cache/wd-vit-tagger-v3` 与 `ComfyUI-Local/ComfyUI_windows_portable`。
2. 双击项目根目录的 **`启动总控台.bat`**（会自动在后台拉起总控台 `http://127.0.0.1:8180` 并以独立窗口打开界面）。
3. 也可按需单独启动各子模块：
   - 训练与标注工作台：`Anima-Training\启动训练界面.bat`（`http://127.0.0.1:8189`）
   - Pixiv 素材下载器：`Anima-Training\启动Pixiv素材下载.bat`（`http://127.0.0.1:8190`）
   - 丹炉提示词库：`Anima-Training\prompt-library\启动提示词库.bat`（`http://127.0.0.1:8191`）
   - ComfyUI 本地生图：`ComfyUI-Local\启动ComfyUI.bat`（`http://127.0.0.1:8188`）

---

## 目录与端口一览

| 模块 | 默认端口 | 目录位置 | 核心职责 |
| :--- | :---: | :--- | :--- |
| **Anima-Console** | `8180` | `Anima-Console/` | 统一多标签页总控台、显存监控、服务启停与防误杀锁 |
| **ComfyUI** | `8188` | `ComfyUI-Local/` | 本地生图推理、自动接收训练导出的 LoRA 与专属工作流 |
| **Training UI** | `8189` | `Anima-Training/training-ui/` | 素材扫描、双盲 AI 打标复核、准入守卫、LoRA 训练/续训/崩溃恢复 |
| **Pixiv Downloader** | `8190` | `Anima-Training/pixiv-downloader/` | 画师作品检索、下载量预览、按时间-数量分批归档与去重 |
| **Prompt Library** | `8191` | `Anima-Training/prompt-library/` | 历史训练快照词频统计、覆盖率分析、本地 Qwen 短词条翻译 |
| **Vision Runtime** | `8192 / 8193` | `Anima-Training/caption-models/` | 按需临时拉起的本地 `llama-server` 视觉复核（`8192`）与词库翻译（`8193`） |

---

## 致谢与许可说明

- `Anima-Training/sd-scripts-main` 基于 [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)（Apache-2.0 License）构建与扩展。
- 请遵守所使用底模（Anima、Qwen、WD14、RealESRGAN）及图像素材来源平台的各自许可证与使用条款。

