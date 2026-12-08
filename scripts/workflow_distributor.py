"""Environment-adaptive ComfyUI Studio workflow distributor for Anima Local Studio.

Ensures every newly deployed or updated user immediately receives runnable, zero-warning
versions of the 4-zone Anima Studio workflow tailored to their exact deployed profile
and locally installed models (Turbo-only lightweight, Base+Turbo full/train, with or
without local LoRAs, and with or without the RealESRGAN 2x upscaler).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import struct
import zlib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COMFY_LOCAL_DIR = PROJECT_ROOT / "ComfyUI-Local"
PORTABLE_COMFY_DIR = COMFY_LOCAL_DIR / "ComfyUI_windows_portable" / "ComfyUI"
DEPLOY_STATE_PATH = PROJECT_ROOT / ".runtime" / "deploy-profile.json"

STUDIO_MASTER_TEMPLATE = COMFY_LOCAL_DIR / "Anima-Turbo-v1.2-Studio.json"
T2I_START_TEMPLATE = COMFY_LOCAL_DIR / "Anima-Text2Image-Start.json"
I2I_START_TEMPLATE = COMFY_LOCAL_DIR / "Anima-Image2Image-Start.json"
TURBO_STD_TEMPLATE = COMFY_LOCAL_DIR / "Anima-Turbo.json"
MYLORA_T2I_TEMPLATE = COMFY_LOCAL_DIR / "Anima-MyLoRA-Text2Image.json"

MANAGED_STARTER_FILENAMES: tuple[str, ...] = (
    "Anima-Turbo-v1.2-Studio.json",
    "Anima-Base-v1.0-Studio.json",
    "Anima-Text2Image-Start.json",
    "Anima-Image2Image-Start.json",
    "Anima-Turbo.json",
    "Anima-MyLoRA-Text2Image.json",
)


def save_deploy_profile(profile: str, project_root: Path = PROJECT_ROOT) -> None:
    if not profile:
        return
    state_path = project_root / ".runtime" / "deploy-profile.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"profile": profile.strip().lower()}
    state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_deploy_profile(project_root: Path = PROJECT_ROOT) -> str:
    state_path = project_root / ".runtime" / "deploy-profile.json"
    if state_path.is_file():
        try:
            data = json.loads(state_path.read_text(encoding="utf-8-sig"))
            prof = str(data.get("profile") or "").strip().lower()
            if prof:
                return prof
        except Exception:
            pass
    has_train_py = (project_root / "Anima-Training" / "python" / "python.exe").is_file()
    has_9b = (project_root / "Anima-Training" / "caption-models" / "qwen3.5-9b" / "Qwen3.5-9B-Q4_K_M.gguf").is_file()
    comfy_models = project_root / "ComfyUI-Local" / "ComfyUI_windows_portable" / "ComfyUI" / "models"
    has_base = (comfy_models / "diffusion_models" / "anima-base-v1.0.safetensors").is_file()
    if has_train_py and has_9b:
        return "full"
    if has_train_py:
        return "train"
    if has_base:
        return "base"
    return "turbo"


def _make_minimal_placeholder_png(width: int = 512, height: int = 512) -> bytes:
    """Generate a valid soft-slate 512x512 RGB PNG using pure stdlib zlib/struct for I2I LoadImage."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    # Soft pastel sky-blue gradient rows so img2img preview looks clean instead of black
    rows = []
    for y in range(height):
        r = 222 - (y * 24) // height
        g = 232 - (y * 16) // height
        b = 246 - (y * 8) // height
        row = b"\x00" + bytes((r, g, b)) * width
        rows.append(row)
    idat = zlib.compress(b"".join(rows), level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _list_loras(loras_dir: Path) -> list[str]:
    if not loras_dir.is_dir():
        return []
    found: list[str] = []
    for p in sorted(loras_dir.rglob("*.safetensors")):
        if p.is_file() and p.stat().st_size > 1024:
            rel = str(p.relative_to(loras_dir)).replace("/", os.sep).replace("\\", os.sep)
            found.append(rel)
    return found


def inspect_comfy_environment(
    project_root: Path = PROJECT_ROOT,
    *,
    profile_hint: str | None = None,
    simulated_asset_ids: set[str] | None = None,
) -> dict:
    comfy_app = project_root / "ComfyUI-Local" / "ComfyUI_windows_portable" / "ComfyUI"
    models_dir = comfy_app / "models"

    if simulated_asset_ids is not None:
        has_turbo_v12 = "anima-turbo-v1.2" in simulated_asset_ids
        has_turbo_v11 = "anima-turbo-v1.1" in simulated_asset_ids
        has_base_v10 = "anima-base-v1.0" in simulated_asset_ids
        has_clip = "qwen-3-06b-base" in simulated_asset_ids
        has_vae = "qwen-image-vae" in simulated_asset_ids
        upscale_model = "RealESRGAN_x4plus_anime_6B.pth" if "realesrgan-anime-6b" in simulated_asset_ids else None
        installed_loras: list[str] = []
    else:
        diff_dir = models_dir / "diffusion_models"
        has_turbo_v12 = (diff_dir / "anima-turbo-v1.2.safetensors").is_file()
        has_turbo_v11 = (diff_dir / "anima-turbo-v1.1.safetensors").is_file()
        has_base_v10 = (diff_dir / "anima-base-v1.0.safetensors").is_file()
        has_clip = (models_dir / "text_encoders" / "qwen_3_06b_base.safetensors").is_file()
        has_vae = (models_dir / "vae" / "qwen_image_vae.safetensors").is_file()

        up_dir = models_dir / "upscale_models"
        if (up_dir / "RealESRGAN_x4plus_anime_6B.pth").is_file():
            upscale_model = "RealESRGAN_x4plus_anime_6B.pth"
        elif up_dir.is_dir():
            candidates = sorted(
                p.name for p in up_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pth", ".safetensors", ".pt"}
            )
            upscale_model = candidates[0] if candidates else None
        else:
            upscale_model = None

        installed_loras = _list_loras(models_dir / "loras")

    turbo_model: str | None = None
    if has_turbo_v12:
        turbo_model = "anima-turbo-v1.2.safetensors"
    elif has_turbo_v11:
        turbo_model = "anima-turbo-v1.1.safetensors"

    base_model = "anima-base-v1.0.safetensors" if has_base_v10 else None
    profile = (profile_hint or load_deploy_profile(project_root)).strip().lower()

    return {
        "comfy_exists": comfy_app.is_dir() or (simulated_asset_ids is not None and "comfyui-portable" in simulated_asset_ids),
        "profile": profile,
        "turbo_model": turbo_model,
        "base_model": base_model,
        "has_clip": has_clip,
        "has_vae": has_vae,
        "upscale_model": upscale_model,
        "installed_loras": installed_loras,
        "has_loras": len(installed_loras) > 0,
    }


def _build_note_text(*, is_base: bool, has_loras: bool, has_upscaler: bool, profile: str, turbo_model_name: str) -> str:
    if is_base:
        header = "【Anima-Base v1.0 标准未蒸馏底座食用指南】"
        sec1 = (
            "1. 标准底座甜点参数：\n"
            "   • 步数 (steps) = 28 ~ 35（默认 30）  |  CFG = 4.0\n"
            "   • 采样器 = euler / simple（或 euler_ancestral）"
        )
        sec2 = (
            "2. 适用场景与提示词建议：\n"
            "   • Anima-Base v1.0 为未蒸馏完整训练底座，最适合验收自训 LoRA 的原味画风与细节层次。\n"
            "   • 画师词需加 @ 前缀（例：@artist name），常规英文词条使用小写+空格代替下划线；想要传统番剧赛璐璐平涂感可在开头加 anime coloring。"
        )
    else:
        ver_tag = "v1.1" if "v1.1" in turbo_model_name else "v1.2"
        header = f"【Anima-Turbo {ver_tag} 官方最佳食用指南】"
        sec1 = (
            "1. 裸跑甜点参数：\n"
            "   • 步数 (steps) = 8  |  CFG = 1.0\n"
            "   • 采样器 = euler / simple（喜欢柔和线条可试 euler_ancestral）"
        )
        sec2 = (
            "2. 提示词重大变化（切勿照搬旧版）：\n"
            "   • 默认【不要写】masterpiece, best quality 或 score_9 等质量词！v1.2 已内置美学与强化学习，乱加质量词反而油腻过曝。\n"
            "   • 默认偏精细立体光影（2.5D感）；若想要传统番剧赛璐璐平涂感，在正向词开头加上：anime coloring\n"
            "   • 画师词需加 @ 前缀（例：@artist name），常规词条用小写+空格代替下划线。"
        )

    if has_loras:
        if is_base:
            sec3 = (
                "3. 挂载个人 LoRA 技巧：\n"
                "   • 上方「Lora1 / Lora2」已自动关联本地可用 LoRA（默认旁路关闭），选中按 Ctrl + B 即可一键激活或关闭。\n"
                "   • Base 底座挂载自训 LoRA 推荐强度 0.75~1.0，步数保持 30、CFG 保持 4.0 即可。"
            )
        else:
            sec3 = (
                "3. 挂载个人 LoRA 技巧：\n"
                "   • 上方「Lora1 / Lora2」已自动关联本地可用 LoRA（默认旁路关闭），选中按 Ctrl + B 即可一键激活或关闭。\n"
                "   • 挂 LoRA（强度建议 0.7~0.9）会轻微扰动 8 步蒸馏轨迹，若边缘发毛，把步数从 8 调至 10~12 即可完美收敛（CFG 仍保持 1）。"
            )
    elif profile in {"turbo", "base"}:
        sec3 = (
            "3. 当前部署版本适配说明（快速生图纯净版）：\n"
            "   • 检测到当前为快速生图部署且 models/loras/ 目录暂无 LoRA 文件，已自动为您切换为「主模型直连采样器」纯净链路，零缺模型警告、点运行即可立刻出图！\n"
            "   • 日后若您下载或放入任何 .safetensors LoRA 模型并刷新/重启生图台，系统会自动为您升级解锁上方双槽 Lora1 / Lora2 挂载位。"
        )
    else:
        sec3 = (
            "3. 个人 LoRA 自动解锁说明：\n"
            "   • 当前 models/loras/ 目录尚无 LoRA 文件，系统已自动精简空 LoRA 节点直连采样器，零报错到手即点运行出图！\n"
            "   • 等您在 8189 训练台练完首个 LoRA（或将外部 LoRA 放入 models/loras/）后，本工作流会自动升级解锁双槽 Lora1 / Lora2 挂载位。"
        )

    if has_upscaler:
        sec4 = (
            "4. 8GB / 11GB+ 显存推荐直出画布（64 整除）：\n"
            "   • 竖图：896 × 1344（默认）或 832 × 1216  |  方图：1024 × 1024  |  横图：1344 × 768 或 1280 × 720\n"
            "   • 已预启用 VAE 分块解码（VAEDecodeTiled），8GB 显卡在经济模式（~6.5GB）下也能流畅生成 896×1344 + 2x 高清放大，消除解码显存尖峰。\n"
            "   • 右下角高清超分分支默认将直出图放大 2 倍（1792×2688）；快速刷草图时可框选右下角四个节点按 Ctrl + B 暂时跳过省显存。"
        )
    else:
        sec4 = (
            "4. 画布分辨率与高清放大说明（当前为无超分直出版）：\n"
            "   • 竖图：896 × 1344（默认）或 832 × 1216  |  方图：1024 × 1024  |  横图：1344 × 768 或 1280 × 720\n"
            "   • 已启用 VAE 分块解码（VAEDecodeTiled），8GB 显卡亦可稳压直出。\n"
            "   • 检测到本地尚未安装 RealESRGAN 超分模型，已自动为您裁剪右下角超分节点避免报错；随时运行「一键部署环境.bat -Action Asset -AssetId realesrgan-anime-6b」即可自动解锁 2x 高清放大分支。"
        )

    return f"{header}\n\n{sec1}\n\n{sec2}\n\n{sec3}\n\n{sec4}"


def build_tailored_studio_workflow(
    master_template: dict,
    *,
    is_base: bool,
    model_filename: str,
    installed_loras: list[str],
    upscale_model: str | None,
    profile: str,
) -> dict:
    """Derive a 100% runnable, zero-warning Studio workflow tailored to the user's deployed assets."""
    wf = copy.deepcopy(master_template)
    has_loras = len(installed_loras) > 0
    has_upscaler = bool(upscale_model)

    if is_base:
        wf["id"] = "b120f8e4-5c31-4b9a-9e72-100000b10dc0"

    nodes_by_id = {n["id"]: n for n in wf["nodes"]}

    # 1. Adapt diffusion backbone & sampler parameters
    n_unet = nodes_by_id[10]
    n_unet["widgets_values"] = [model_filename, "default"]
    n_note = nodes_by_id[13]
    n_pos = nodes_by_id[22]
    n_sampler = nodes_by_id[30]
    n_save_raw = nodes_by_id[32]

    if is_base:
        n_unet["title"] = "1 主模型：Anima-Base v1.0（标准未蒸馏底座）"
        n_note["title"] = "Anima-Base v1.0 调参速查便签"
        n_pos["title"] = "2 正向提示词（Base 标准底座 · 精细直出与自训 LoRA 原味验收）"
        n_sampler["title"] = "4 采样器（Base 标准 30 步 / CFG 4.0）"
        n_sampler["widgets_values"] = [42, "randomize", 30, 4, "euler", "simple", 1]
        n_save_raw["widgets_values"] = ["Anima-Base-v1.0"]
        if 43 in nodes_by_id:
            nodes_by_id[43]["widgets_values"] = ["Anima-Base-v1.0-HD"]
    else:
        ver_label = "v1.1" if "v1.1" in model_filename else "v1.2"
        n_unet["title"] = f"1 主模型：Anima-Turbo {ver_label}"
        n_note["title"] = f"Anima-Turbo {ver_label} 调参速查便签"

    n_note["widgets_values"] = [
        _build_note_text(
            is_base=is_base,
            has_loras=has_loras,
            has_upscaler=has_upscaler,
            profile=profile,
            turbo_model_name=model_filename,
        )
    ]

    # 2. Adapt LoRA slots (Nodes 20 & 21)
    if has_loras:
        lora1_file = installed_loras[-1]
        lora2_file = installed_loras[-2] if len(installed_loras) >= 2 else installed_loras[-1]
        nodes_by_id[20]["widgets_values"] = [lora1_file, 0.8]
        nodes_by_id[21]["widgets_values"] = [lora2_file, 0.8]
    else:
        # Remove un-enableable empty LoraLoaderModelOnly nodes & connect UNETLoader -> KSampler directly
        wf["nodes"] = [n for n in wf["nodes"] if n["id"] not in (20, 21)]
        wf["links"] = [lnk for lnk in wf["links"] if lnk[0] not in (1, 2, 3)]
        wf["links"].insert(0, [1, 10, 0, 30, 0, "MODEL"])
        n_unet["outputs"][0]["links"] = [1]
        for inp in n_sampler.get("inputs", []):
            if inp.get("name") == "model":
                inp["link"] = 1

    # 3. Adapt 2x HD Upscale branch (Nodes 40, 41, 42, 43)
    if has_upscaler:
        if 40 in nodes_by_id:
            nodes_by_id[40]["widgets_values"] = [upscale_model]
    else:
        wf["nodes"] = [n for n in wf["nodes"] if n["id"] not in (40, 41, 42, 43)]
        wf["links"] = [lnk for lnk in wf["links"] if lnk[0] not in (12, 13, 14, 15)]
        n_vae_dec = nodes_by_id[31]
        n_vae_dec["outputs"][0]["links"] = [11]

    # 4. Update section group titles & bounds cleanly
    updated_groups: list[dict] = []
    for grp in wf.get("groups", []):
        title = grp.get("title", "")
        if title.startswith("①"):
            grp["title"] = "① Anima-Base v1.0 核心模型底座" if is_base else "① Anima v1.2 核心模型底座"
            updated_groups.append(grp)
        elif title.startswith("②"):
            grp["title"] = (
                "② 可选双槽 LoRA + 提示词与画布"
                if has_loras
                else "② 提示词与画布（纯净直出 · 放入或训练 LoRA 后自动解锁挂载槽）"
            )
            updated_groups.append(grp)
        elif title.startswith("③"):
            grp["title"] = "③ 30步标准采样与直出" if is_base else "③ 8步极速采样与直出"
            if not has_upscaler:
                # Trim right group width cleanly around SaveImage (node 32 ends at x=1880)
                grp["bounding"] = [1075, -25, 830, 720]
            updated_groups.append(grp)
        elif title.startswith("④"):
            if has_upscaler:
                updated_groups.append(grp)
        else:
            updated_groups.append(grp)
    wf["groups"] = updated_groups

    # Normalize node execution order indices
    for idx, node in enumerate(wf["nodes"]):
        node["order"] = idx

    return wf


def _upgrade_vae_decode_to_tiled(wf: dict) -> None:
    for node in wf.get("nodes", []):
        if node.get("type") == "VAEDecode":
            node["type"] = "VAEDecodeTiled"
            node["title"] = "VAE 分块解码"
            node["size"] = [240, 126]
            props = node.setdefault("properties", {})
            props["Node name for S&R"] = "VAEDecodeTiled"
            node["widgets_values"] = [512, 64, 64, 8]


def _adapt_t2i_start_workflow(template: dict, *, model_filename: str, is_base: bool) -> dict:
    wf = copy.deepcopy(template)
    _upgrade_vae_decode_to_tiled(wf)
    for node in wf.get("nodes", []):
        if node.get("type") == "UNETLoader":
            node["widgets_values"] = [model_filename, "default"]
            node["title"] = "1 主模型：Anima-Base v1.0" if is_base else "1 主模型：Anima-Turbo v1.2"
        elif node.get("type") == "KSampler":
            if is_base:
                node["widgets_values"] = [42, "randomize", 30, 4, "euler", "simple", 1]
                node["title"] = "3 采样器（Base 标准 30步 / CFG 4）"
            else:
                node["widgets_values"] = [42, "randomize", 8, 1, "euler", "simple", 1]
                node["title"] = "3 采样器（Turbo 8步 / CFG 1）"
    return wf


def _build_i2i_note_text(*, is_base: bool, has_loras: bool, has_upscaler: bool, model_filename: str) -> str:
    sec1 = (
        "【Anima 图生图（重绘 / 垫图 / 转画风）最佳食用指南】\n\n"
        "1. 三步极简上手：\n"
        "   ① 在第 ② 区「1 上传参考原图」选择或拖入本地图片\n"
        "   ② 在第 ③ 区「2 目标画面正向提示词」输入期望画面的英文描述\n"
        "   ③ 在第 ④ 区「3 重绘采样器」按需求调节底部 denoise（重绘幅度），点击右上角运行！"
    )
    sec2 = (
        "2. 灵魂参数 denoise（改动强度）怎么选：\n"
        "   • 0.25 ~ 0.38（精修推荐 0.35）：【细节精修 / 统一质感】严格保留原图构图、动作与五官，优化光影与笔触。\n"
        "   • 0.45 ~ 0.60：【换装 / 改发色瞳色 / 线稿上色 / 转 LoRA 画风】保留大体轮廓姿态，允许局部造型重塑。\n"
        "   • 0.65 ~ 0.80：【大幅创意重绘 / 色块草图成图】仅借用原图配色与大致构图，生成全新细节。"
    )
    if is_base:
        base_line = "   • 当前使用 Anima-Base v1.0 标准未蒸馏底座（精修与自训 LoRA 首选）：步数 30 | CFG 4.0 | 默认 denoise 0.35。"
    else:
        ver_tag = "v1.1" if "v1.1" in model_filename else "v1.2"
        base_line = (
            f"   • 当前使用 Anima-Turbo {ver_tag} 极速底座（轻量部署自动适配）：步数 8~10 | CFG 1.0 | 默认 denoise 0.40"
            "（无需加 masterpiece 等质量词；番剧平涂风可加 anime coloring）。"
        )
    if has_loras:
        lora_line = "   • 上方「Lora1 / Lora2」已自动关联本地可用 LoRA（默认旁路关闭），选中按 Ctrl + B 即可激活或关闭个人画风/角色 LoRA。"
    else:
        lora_line = "   • 当前 models/loras/ 暂无 LoRA 文件，已自动切换为主模型直连纯净模式防报错；放入或训练 LoRA 后将自动解锁双槽挂载位。"
    sec3 = f"3. 模型底座与 LoRA 挂载：\n{base_line}\n{lora_line}"

    if has_upscaler:
        sec4 = (
            "4. 智能防爆显存与 2x 高清放大：\n"
            "   • 任意尺寸原图均会自动等比规整至 1.0 百万像素（64 像素对齐）并启用 VAE 双向分块编解码，8GB 显卡经济模式亦可稳压运行。\n"
            "   • 右下角默认同步输出 2x 动漫高清放大图（约 400 万像素）；若只想快速试重绘幅度，框选右下角第 ⑤ 区四个节点按 Ctrl + B 即可暂时跳过。"
        )
    else:
        sec4 = (
            "4. 智能防爆显存说明（当前为无超分直出版）：\n"
            "   • 任意尺寸原图均会自动等比规整至 1.0 百万像素（64 像素对齐）并启用 VAE 双向分块编解码，8GB 显卡亦可稳压直出。\n"
            "   • 检测到本地未安装 RealESRGAN 超分模型，已自动裁剪超分节点避免报错；补装 realesrgan-anime-6b 后会自动解锁 2x 高清放大分支。"
        )
    return f"{sec1}\n\n{sec2}\n\n{sec3}\n\n{sec4}"


def _adapt_i2i_start_workflow(
    template: dict,
    *,
    model_filename: str,
    is_base: bool,
    installed_loras: list[str],
    upscale_model: str | None = "RealESRGAN_x4plus_anime_6B.pth",
    sample_image_name: str = "example.png",
) -> dict:
    wf = copy.deepcopy(template)
    _upgrade_vae_decode_to_tiled(wf)
    has_loras = len(installed_loras) > 0
    has_upscaler = bool(upscale_model)
    nodes_by_id = {n["id"]: n for n in wf.get("nodes", [])}

    # 1. Adapt diffusion model, LoadImage, Note & KSampler
    if 10 in nodes_by_id:
        nodes_by_id[10]["widgets_values"] = [model_filename, "default"]
        nodes_by_id[10]["title"] = (
            "主模型：Anima-Base v1.0（图生图标准底座）"
            if is_base
            else "主模型：Anima-Turbo v1.2（轻量极速图生图）"
        )
    if 13 in nodes_by_id:
        nodes_by_id[13]["widgets_values"] = [
            _build_i2i_note_text(
                is_base=is_base,
                has_loras=has_loras,
                has_upscaler=has_upscaler,
                model_filename=model_filename,
            )
        ]
    if 20 in nodes_by_id:
        wv = nodes_by_id[20].get("widgets_values") or ["example.png", "image"]
        wv[0] = sample_image_name
        nodes_by_id[20]["widgets_values"] = wv
    if 40 in nodes_by_id:
        if is_base:
            nodes_by_id[40]["widgets_values"] = [42, "randomize", 30, 4, "euler", "simple", 0.35]
            nodes_by_id[40]["title"] = "3 重绘采样器（Base 30步 / CFG 4 / 底部 denoise 默认 0.35）"
        else:
            nodes_by_id[40]["widgets_values"] = [42, "randomize", 8, 1, "euler", "simple", 0.40]
            nodes_by_id[40]["title"] = "3 重绘采样器（Turbo 8步 / CFG 1 / 底部 denoise 默认 0.40）"

    # 2. Adapt dual LoRA slots (Nodes 30 & 31)
    if has_loras:
        lora1_file = installed_loras[-1]
        lora2_file = installed_loras[-2] if len(installed_loras) >= 2 else installed_loras[-1]
        if 30 in nodes_by_id:
            nodes_by_id[30]["widgets_values"] = [lora1_file, 0.8]
        if 31 in nodes_by_id:
            nodes_by_id[31]["widgets_values"] = [lora2_file, 0.8]
    elif 10 in nodes_by_id and 40 in nodes_by_id:
        wf["nodes"] = [n for n in wf["nodes"] if n["id"] not in (30, 31)]
        wf["links"] = [lnk for lnk in wf["links"] if lnk[0] not in (1, 2, 3)]
        wf["links"].insert(0, [1, 10, 0, 40, 0, "MODEL"])
        nodes_by_id[10]["outputs"][0]["links"] = [1]
        for inp in nodes_by_id[40].get("inputs", []):
            if inp.get("name") == "model":
                inp["link"] = 1

    # 3. Adapt 2x HD Upscale branch (Nodes 50, 51, 52, 53)
    if has_upscaler:
        if 50 in nodes_by_id:
            nodes_by_id[50]["widgets_values"] = [upscale_model]
    else:
        wf["nodes"] = [n for n in wf["nodes"] if n["id"] not in (50, 51, 52, 53)]
        wf["links"] = [lnk for lnk in wf["links"] if lnk[0] not in (15, 16, 17, 18)]
        if 41 in nodes_by_id:
            nodes_by_id[41]["outputs"][0]["links"] = [14]

    # 4. Update visual group titles & bounds
    updated_groups: list[dict] = []
    for grp in wf.get("groups", []):
        title = grp.get("title", "")
        if title.startswith("③"):
            grp["title"] = (
                "③ 可选双槽 LoRA + 目标画面提示词"
                if has_loras
                else "③ 目标画面提示词（纯净直出 · 放入或训练 LoRA 后自动解锁挂载槽）"
            )
            updated_groups.append(grp)
        elif title.startswith("④"):
            if not has_upscaler:
                grp["bounding"] = [1455, -25, 830, 645]
            updated_groups.append(grp)
        elif title.startswith("⑤"):
            if has_upscaler:
                updated_groups.append(grp)
        else:
            updated_groups.append(grp)
    wf["groups"] = updated_groups

    for idx, node in enumerate(wf["nodes"]):
        node["order"] = idx

    return wf


def _adapt_turbo_standard_workflow(template: dict, *, model_filename: str, upscale_model: str | None) -> dict:
    wf = copy.deepcopy(template)
    _upgrade_vae_decode_to_tiled(wf)
    for node in wf.get("nodes", []):
        if node.get("type") == "UNETLoader":
            node["widgets_values"] = [model_filename, "default"]
        elif node.get("type") == "UpscaleModelLoader" and upscale_model:
            node["widgets_values"] = [upscale_model]
    if not upscale_model:
        # Remove upscale nodes if user didn't deploy upscaler
        up_types = {"UpscaleModelLoader", "ImageUpscaleWithModel", "ImageScaleBy"}
        up_ids = {n["id"] for n in wf.get("nodes", []) if n.get("type") in up_types}
        # Also remove secondary HD SaveImage fed by ImageScaleBy
        scale_out_links: set[int] = set()
        for n in wf.get("nodes", []):
            if n.get("type") == "ImageScaleBy":
                for out in n.get("outputs", []):
                    scale_out_links.update(out.get("links") or [])
        for n in wf.get("nodes", []):
            if n.get("type") == "SaveImage":
                for inp in n.get("inputs", []):
                    if inp.get("link") in scale_out_links:
                        up_ids.add(n["id"])
        removed_links = {lnk[0] for lnk in wf.get("links", []) if lnk[1] in up_ids or lnk[3] in up_ids}
        wf["nodes"] = [n for n in wf.get("nodes", []) if n["id"] not in up_ids]
        wf["links"] = [lnk for lnk in wf.get("links", []) if lnk[0] not in removed_links]
        for n in wf["nodes"]:
            for out in n.get("outputs", []):
                if out.get("links"):
                    out["links"] = [lid for lid in out["links"] if lid not in removed_links]
    return wf


def _adapt_mylora_workflow(template: dict, *, base_model: str, lora_filename: str) -> dict:
    wf = copy.deepcopy(template)
    _upgrade_vae_decode_to_tiled(wf)
    for node in wf.get("nodes", []):
        if node.get("type") == "UNETLoader":
            node["widgets_values"] = [base_model, "default"]
        elif node.get("type") in {"LoraLoaderModelOnly", "LoraLoader"}:
            wv = node.get("widgets_values") or [lora_filename, 0.8]
            wv[0] = lora_filename
            node["widgets_values"] = wv
    return wf


def compute_workflow_bundle(
    project_root: Path = PROJECT_ROOT,
    *,
    profile_hint: str | None = None,
    simulated_asset_ids: set[str] | None = None,
) -> dict:
    """
    Build the exact dictionary of tailored workflows to distribute for this environment.
    Returns metadata + {"workflows": {filename: dict}, "remove_filenames": [...], ...}.
    """
    env = inspect_comfy_environment(
        project_root,
        profile_hint=profile_hint,
        simulated_asset_ids=simulated_asset_ids,
    )
    comfy_local = project_root / "ComfyUI-Local"
    master_path = comfy_local / "Anima-Turbo-v1.2-Studio.json"
    if not master_path.is_file():
        raise FileNotFoundError(f"Missing Studio master workflow template: {master_path}")
    master_tpl = json.loads(master_path.read_text(encoding="utf-8-sig"))

    turbo_model = env["turbo_model"]
    base_model = env["base_model"]
    installed_loras = env["installed_loras"]
    upscale_model = env["upscale_model"]
    profile = env["profile"]

    # If ComfyUI was just extracted before diffusion models finished downloading, default to Turbo v1.2 starter
    effective_turbo = turbo_model or (None if base_model else "anima-turbo-v1.2.safetensors")

    workflows_to_write: dict[str, dict] = {}
    primary_filename = ""

    if effective_turbo:
        workflows_to_write["Anima-Turbo-v1.2-Studio.json"] = build_tailored_studio_workflow(
            master_tpl,
            is_base=False,
            model_filename=effective_turbo,
            installed_loras=installed_loras,
            upscale_model=upscale_model if (upscale_model or turbo_model or base_model) else "RealESRGAN_x4plus_anime_6B.pth",
            profile=profile,
        )
        primary_filename = "Anima-Turbo-v1.2-Studio.json"

    if base_model:
        workflows_to_write["Anima-Base-v1.0-Studio.json"] = build_tailored_studio_workflow(
            master_tpl,
            is_base=True,
            model_filename=base_model,
            installed_loras=installed_loras,
            upscale_model=upscale_model,
            profile=profile,
        )
        if not primary_filename:
            primary_filename = "Anima-Base-v1.0-Studio.json"

    # Companion minimal landscape Text2Image starter
    t2i_path = comfy_local / "Anima-Text2Image-Start.json"
    if t2i_path.is_file():
        use_base_for_t2i = bool(base_model and not effective_turbo)
        workflows_to_write["Anima-Text2Image-Start.json"] = _adapt_t2i_start_workflow(
            json.loads(t2i_path.read_text(encoding="utf-8-sig")),
            model_filename=base_model if use_base_for_t2i else (effective_turbo or "anima-turbo-v1.2.safetensors"),
            is_base=use_base_for_t2i,
        )

    # Companion Image2Image Studio starter (adapts seamlessly to Base v1.0 OR Turbo v1.2 lightweight + upscaler!)
    i2i_path = comfy_local / "Anima-Image2Image-Start.json"
    if i2i_path.is_file():
        use_base_for_i2i = bool(base_model)
        workflows_to_write["Anima-Image2Image-Start.json"] = _adapt_i2i_start_workflow(
            json.loads(i2i_path.read_text(encoding="utf-8-sig")),
            model_filename=base_model if use_base_for_i2i else (effective_turbo or "anima-turbo-v1.2.safetensors"),
            is_base=use_base_for_i2i,
            installed_loras=installed_loras,
            upscale_model=upscale_model if (upscale_model or not (turbo_model or base_model)) else None,
        )

    # Companion vertical Turbo standard template (only if Turbo is available)
    turbo_std_path = comfy_local / "Anima-Turbo.json"
    if effective_turbo and turbo_std_path.is_file():
        workflows_to_write["Anima-Turbo.json"] = _adapt_turbo_standard_workflow(
            json.loads(turbo_std_path.read_text(encoding="utf-8-sig")),
            model_filename=effective_turbo,
            upscale_model=upscale_model if (upscale_model or not (turbo_model or base_model)) else None,
        )

    # Personal LoRA Base test template (ONLY distribute when BOTH Base v1.0 AND >=1 local LoRA exist!)
    mylora_path = comfy_local / "Anima-MyLoRA-Text2Image.json"
    if base_model and installed_loras and mylora_path.is_file():
        workflows_to_write["Anima-MyLoRA-Text2Image.json"] = _adapt_mylora_workflow(
            json.loads(mylora_path.read_text(encoding="utf-8-sig")),
            base_model=base_model,
            lora_filename=installed_loras[-1],
        )

    remove_filenames = [fn for fn in MANAGED_STARTER_FILENAMES if fn not in workflows_to_write]

    # Build a crisp human-readable variant summary
    parts = []
    if primary_filename == "Anima-Base-v1.0-Studio.json":
        parts.append("Base v1.0 标准底座 (30步/CFG4)")
    else:
        parts.append("Turbo v1.2 极速底座 (8步/CFG1)")
    parts.append(f"双槽 LoRA 已就绪 ({len(installed_loras)} 个可用)" if installed_loras else "无 LoRA 纯净直连防报错版")
    parts.append("含 2x 动漫高清超分" if (upscale_model or not (turbo_model or base_model)) else "无超分轻量直出版")
    variant_summary = " + ".join(parts)
    variant_id = (
        f"{'base' if primary_filename.startswith('Anima-Base') else 'turbo'}_"
        f"{'lora' if installed_loras else 'nolora'}_"
        f"{'hd' if upscale_model else 'nohd'}"
    )

    return {
        "env": env,
        "primary_filename": primary_filename,
        "primary_path": f"workflows/{primary_filename}",
        "variant_id": variant_id,
        "variant_summary": variant_summary,
        "workflows": workflows_to_write,
        "remove_filenames": remove_filenames,
    }


def sync_comfy_workflows(
    project_root: Path = PROJECT_ROOT,
    *,
    profile_hint: str | None = None,
    dry_run: bool = False,
    simulated_asset_ids: set[str] | None = None,
    quiet: bool = False,
) -> dict:
    if profile_hint and not dry_run:
        save_deploy_profile(profile_hint, project_root=project_root)

    bundle = compute_workflow_bundle(
        project_root,
        profile_hint=profile_hint,
        simulated_asset_ids=simulated_asset_ids,
    )
    written_names = list(bundle["workflows"].keys())
    primary_fn = bundle["primary_filename"]

    if dry_run:
        if not quiet:
            print(
                f"[演练工作流定制分发] 已根据当前套餐 ({bundle['env']['profile']}) 自动裁剪生成 {len(written_names)} 套零报错工作流:\n"
                f"  • 首屏默认直开 & 收藏置顶: {primary_fn} [{bundle['variant_summary']}]\n"
                f"  • 分发清单: {', '.join(written_names)}"
            )
            if bundle["remove_filenames"]:
                print(f"  • 自动屏蔽当前环境不可用模板: {', '.join(bundle['remove_filenames'])}\n")
            else:
                print()
        return bundle

    comfy_app = project_root / "ComfyUI-Local" / "ComfyUI_windows_portable" / "ComfyUI"
    if not comfy_app.is_dir():
        return bundle

    user_default = comfy_app / "user" / "default"
    wf_dir = user_default / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)

    # Ensure ComfyUI/input/example.png exists so Image2Image LoadImage never triggers a missing media badge
    input_dir = comfy_app / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    example_png = input_dir / "example.png"
    if not example_png.is_file():
        try:
            example_png.write_bytes(_make_minimal_placeholder_png(512, 512))
        except Exception:
            pass

    # Write/update tailored starter workflows atomically
    for fn, wf_obj in bundle["workflows"].items():
        dst = wf_dir / fn
        serialized = json.dumps(wf_obj, ensure_ascii=False, indent=2) + "\n"
        if dst.is_file():
            try:
                if dst.read_text(encoding="utf-8") == serialized:
                    continue
            except Exception:
                pass
        tmp = dst.with_suffix(".json.tmp")
        tmp.write_text(serialized, encoding="utf-8")
        os.replace(tmp, dst)

    # Remove managed starter templates whose required models are NOT installed in this profile
    for stale_fn in bundle["remove_filenames"]:
        stale_path = wf_dir / stale_fn
        if stale_path.is_file():
            stale_path.unlink(missing_ok=True)

    # Update workflows/.index.json favorites: pin primary Studio workflow #1, keep valid user bookmarks
    index_file = wf_dir / ".index.json"
    existing_favs: list[str] = []
    if index_file.is_file():
        try:
            idx_data = json.loads(index_file.read_text(encoding="utf-8-sig"))
            raw_favs = idx_data.get("favorites")
            if isinstance(raw_favs, list):
                existing_favs = [str(x) for x in raw_favs if isinstance(x, str)]
        except Exception:
            existing_favs = []

    pinned: list[str] = [f"workflows/{primary_fn}"]
    if "Anima-Base-v1.0-Studio.json" in bundle["workflows"] and primary_fn != "Anima-Base-v1.0-Studio.json":
        pinned.append("workflows/Anima-Base-v1.0-Studio.json")
    if "Anima-Image2Image-Start.json" in bundle["workflows"]:
        pinned.append("workflows/Anima-Image2Image-Start.json")

    stale_set = {f"workflows/{fn}" for fn in bundle["remove_filenames"]}
    merged_favs: list[str] = []
    for item in pinned + existing_favs:
        if item in stale_set:
            continue
        rel_name = item[len("workflows/"):] if item.startswith("workflows/") else item
        if (wf_dir / rel_name).is_file() and item not in merged_favs:
            merged_favs.append(item)

    index_file.write_text(json.dumps({"favorites": merged_favs}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Ensure Simplified Chinese UI & skip stock SD1.5 onboarding tutorial modal without clobbering user tweaks
    settings_file = user_default / "comfy.settings.json"
    settings_data: dict = {}
    if settings_file.is_file():
        try:
            loaded = json.loads(settings_file.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                settings_data = loaded
        except Exception:
            settings_data = {}

    changed_settings = False
    if "Comfy.Locale" not in settings_data:
        settings_data["Comfy.Locale"] = "zh"
        changed_settings = True
    if settings_data.get("Comfy.TutorialCompleted") is not True:
        settings_data["Comfy.TutorialCompleted"] = True
        changed_settings = True
    if changed_settings or not settings_file.is_file():
        settings_file.write_text(json.dumps(settings_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not quiet:
        print(
            f"[内置工作流就绪] 已按当前环境分发 {len(written_names)} 套适配工作流 "
            f"(首屏默认直开: {primary_fn} | {bundle['variant_summary']})"
        )

    return bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Anima Local Studio 自适应 ComfyUI 工作流裁剪与分发工具")
    parser.add_argument("--profile", default="", help="记录或指定部署套餐标识 (turbo/base/train/full/full-plus-8b)")
    parser.add_argument("--dry-run", action="store_true", help="仅演练输出裁剪结果，0 字节写盘")
    parser.add_argument("--quiet", action="store_true", help="静默同步模式")
    args = parser.parse_args()

    sync_comfy_workflows(
        PROJECT_ROOT,
        profile_hint=args.profile or None,
        dry_run=args.dry_run,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

