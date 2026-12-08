"""Anima LoRA training adapter. Imports heavy GPU libraries only for validation."""

from collections import deque
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
import uuid

from lora_inspection import inspect_lora, resolve_lora
from workflow_naming import build_workflow_identity
from caption_guard import validate_guard


TRAINING_ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = TRAINING_ROOT.parent / "ComfyUI-Local" / "ComfyUI_windows_portable" / "ComfyUI"
TRAINER_DIR = TRAINING_ROOT / "sd-scripts-main"
PYTHON = TRAINING_ROOT / "python" / "python.exe"
MODEL_DIR = COMFY_ROOT / "models"
LORA_DIR = MODEL_DIR / "loras"
WORKFLOW_DIR = COMFY_ROOT / "user" / "default" / "workflows"
WORKFLOW_TEMPLATE = TRAINING_ROOT.parent / "ComfyUI-Local" / "Anima-Turbo.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
OOM_PATTERN = re.compile(r"CUDA out of memory|CUDA_ERROR_OUT_OF_MEMORY|CUDA error: out of memory", re.I)
BAD_LOSS = re.compile(r"\b(?:avr_)?loss\s*[=:]\s*[-+]?(?:nan|inf(?:inity)?)\b", re.I)
STEP_PROGRESS = re.compile(r"steps:.*?\b(\d+)/(\d+)\s+\[", re.I)
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
MEMORY_MODES = ("fast", "safe", "eco")
GPU_8GB_THRESHOLD_MIB = 8704
# Keep fast-mode peak total VRAM near ~9.2-9.5 GB even on 1024x1024 buckets so
# 11 GB GPUs avoid Windows WDDM shared-memory spilling, stepping down cleanly if tight.
FAST_MODE_BLOCKS = (6, 4, 0)
SAFE_MODE_BLOCKS = (0, 0)


def gpu_memory_info_mib():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        parts = [part.strip() for part in result.stdout.splitlines()[0].split(",")]
        return int(parts[0]), int(parts[1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None, None


def gpu_used_mib():
    return gpu_memory_info_mib()[0]


def is_8gb_class_gpu(total_mib=None):
    if total_mib is None:
        total_mib = gpu_memory_info_mib()[1]
    return bool(total_mib is not None and total_mib <= GPU_8GB_THRESHOLD_MIB)


def default_memory_mode(total_mib=None):
    return "eco" if is_8gb_class_gpu(total_mib) else "fast"


def attempts_for_memory_mode(mode):
    """Return ordered training attempt specs for a memory mode."""
    if mode == "fast":
        return [
            {"dir": "blocks_6", "blocks": 6, "blocks_to_swap": 0, "optimizer": "AdamW", "split_attn": False},
            {"dir": "blocks_4", "blocks": 4, "blocks_to_swap": 0, "optimizer": "AdamW", "split_attn": False},
            {"dir": "blocks_0", "blocks": 0, "blocks_to_swap": 0, "optimizer": "AdamW", "split_attn": True},
        ]
    if mode == "safe":
        return [
            {"dir": "blocks_0", "blocks": 0, "blocks_to_swap": 0, "optimizer": "AdamW", "split_attn": True},
            {"dir": "blocks_0_swap8", "blocks": 0, "blocks_to_swap": 8, "optimizer": "AdamW8bit", "split_attn": True},
        ]
    if mode == "eco":
        return [
            {"dir": "blocks_0_swap8", "blocks": 0, "blocks_to_swap": 8, "optimizer": "AdamW8bit", "split_attn": True},
            {"dir": "blocks_0_swap14", "blocks": 0, "blocks_to_swap": 14, "optimizer": "AdamW8bit", "split_attn": True},
        ]
    raise ValueError("未知的显存配置。")


def blocks_for_memory_mode(mode):
    """Return the gradient-checkpointing skip_blocks fallback sequence for a memory mode."""
    return [item["blocks"] for item in attempts_for_memory_mode(mode)]


def atomic_bytes(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.05)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_bytes(path, json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8"))


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def normalize_caption(text, trigger, old_trigger=""):
    text = text.strip().lstrip("\ufeff")
    parts = [part.strip() for part in text.split(",") if part.strip()]
    replaceable = {trigger.casefold()}
    old_triggers = old_trigger if isinstance(old_trigger, list) else [old_trigger]
    replaceable.update(value.casefold() for value in old_triggers if value)
    while parts and parts[0].casefold() in replaceable:
        parts.pop(0)
    return ", ".join([trigger] + parts) + "\n"


def checked_caption(item):
    """Bind admission to the exact image and caption approved in the interface."""
    image = Path(item["path"])
    stat = image.stat()
    signature = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha256(image)}
    source = image.with_suffix(".txt")
    raw = source.read_bytes() if source.is_file() else b""
    if (item.get("image_signature") != signature or
            item.get("source_caption_hash") != hashlib.sha256(raw).hexdigest()):
        raise ValueError(f"{image.name} 的图片或描述在确认后发生变化，请重新读取和复核。")
    text = raw.decode("utf-8-sig")
    valid, reasons = validate_guard(item.get("caption_guard"), text, signature)
    if not valid:
        messages = "；".join(reason["message"] for reason in reasons[:3])
        raise ValueError(f"{image.name} 尚未通过描述准入检查：{messages}")
    return raw, text, signature


def dataset_pairs(images, *, require_guard=False):
    if not images:
        raise ValueError("请先选择至少一张图片。")
    pairs, seen_paths, seen_hashes = [], set(), {}
    for item in images:
        image = Path(item["path"]).resolve()
        if image in seen_paths:
            raise ValueError(f"重复的图片路径：{image.name}")
        seen_paths.add(image)
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"图片不存在或格式不支持：{image}")
        caption = image.with_suffix(".txt")
        if not caption.is_file() or not caption.read_bytes().decode("utf-8-sig").strip():
            raise ValueError(f"{image.name} 缺少描述，请先自动描述或填写并保存。")
        if require_guard:
            checked_caption(item)
        digest = sha256(image)
        if require_guard:
            checked_caption(item)
        if digest in seen_hashes:
            raise ValueError(f"图片内容重复：{seen_hashes[digest]} 和 {image.name}")
        seen_hashes[digest] = image.name
        pairs.append((image, caption, digest))
    return pairs


def create_snapshot(pairs, job_dir, trigger, old_trigger, *, approved_items=None):
    snapshot = job_dir / "dataset"
    snapshot.mkdir(exist_ok=False)
    manifest = []
    approvals = ({Path(item["path"]).resolve(): item for item in approved_items}
                 if approved_items is not None else None)
    for index, (source, caption, digest) in enumerate(pairs, 1):
        approval = approvals.get(source.resolve()) if approvals is not None else None
        if approvals is not None and approval is None:
            raise ValueError(f"{source.name} 缺少训练描述准入记录。")
        if approval is not None:
            raw, caption_text, signature = checked_caption(approval)
        else:
            caption_text = caption.read_bytes().decode("utf-8-sig")
        # Independent names prevent collisions between different image extensions or subfolders.
        name = f"{index:06d}"
        destination = snapshot / (name + source.suffix.lower())
        shutil.copy2(source, destination)
        if sha256(destination) != digest:
            raise ValueError(f"{source.name} 在建立训练快照时发生变化，已停止训练。")
        if approval is not None:
            # Check again after copying so an edit made during a large file copy
            # cannot silently enter a snapshot with an older approval.
            checked_caption(approval)
        text = normalize_caption(caption_text, trigger, old_trigger)
        data = text.encode("utf-8")
        atomic_bytes(snapshot / (name + ".txt"), data)
        record = {"image": destination.name, "source": str(source), "image_sha256": digest,
                  "caption_sha256": hashlib.sha256(data).hexdigest()}
        if approval is not None:
            record.update(source_caption_sha256=hashlib.sha256(raw).hexdigest(),
                          caption_guard=approval["caption_guard"])
        manifest.append(record)
    write_json(job_dir / "snapshot.json", manifest)
    config = job_dir / "dataset.toml"
    text = (
        "[general]\ncaption_extension = '.txt'\nshuffle_caption = false\nkeep_tokens = 1\n"
        "enable_bucket = true\nmin_bucket_reso = 256\nmax_bucket_reso = 1024\nbucket_reso_steps = 64\n"
        "\n[[datasets]]\nresolution = 1024\nbatch_size = 1\n\n[[datasets.subsets]]\n"
        f"image_dir = {json.dumps(snapshot.as_posix(), ensure_ascii=False)}\nnum_repeats = 1\n"
    )
    atomic_bytes(config, text.encode("utf-8"))
    return config


def training_command(config, weights_dir, name, steps, interval, blocks, *, learning_rate=0.0001,
                     parent_weights=None, parent_info=None, blocks_to_swap=0,
                     optimizer_type="AdamW", split_attn=False):
    command = [
        str(PYTHON), "-u", str(TRAINER_DIR / "anima_train_network.py"),
        "--pretrained_model_name_or_path", str(MODEL_DIR / "diffusion_models" / "anima-base-v1.0.safetensors"),
        "--qwen3", str(MODEL_DIR / "text_encoders" / "qwen_3_06b_base.safetensors"),
        "--vae", str(MODEL_DIR / "vae" / "qwen_image_vae.safetensors"),
        "--dataset_config", str(config), "--output_dir", str(weights_dir), "--output_name", name,
        "--save_model_as", "safetensors", "--network_module", "networks.lora_anima",
        "--network_train_unet_only", "--learning_rate", format(learning_rate, ".12g"),
        "--optimizer_type", str(optimizer_type),
        "--lr_scheduler", "constant", "--timestep_sampling", "sigmoid", "--discrete_flow_shift", "1.0",
        "--max_train_steps", str(steps), "--save_every_n_steps", str(interval),
        "--mixed_precision", "fp16", "--save_precision", "fp16", "--seed", "42",
        "--gradient_checkpointing", "--gradient_checkpointing_skip_blocks", str(blocks),
        "--cache_latents_to_disk", "--cache_text_encoder_outputs_to_disk", "--qwen_image_vae_2d",
        "--max_data_loader_n_workers", "0",
    ]
    if int(blocks_to_swap) > 0:
        command.extend(["--blocks_to_swap", str(int(blocks_to_swap))])
    if split_attn:
        command.append("--split_attn")
    if parent_weights is not None:
        # Native Anima creation reads each module's original rank and alpha, then
        # loads its learned tensors; optimizer and additional-step counter start fresh.
        command.extend(["--network_weights", str(parent_weights), "--dim_from_weights"])
        if parent_info and parent_info.get("rank") is not None:
            command.extend(["--network_dim", str(parent_info["rank"])])
        if parent_info and parent_info.get("alpha") is not None:
            command.extend(["--network_alpha", format(parent_info["alpha"], ".12g")])
    else:
        command.extend(["--network_dim", "8"])
    return command


def prepare_training_gpu(report=None, mode="fast"):
    """Ensure ComfyUI is not actively generating, unload its idle VRAM cache, and wait for prompt-library translation to yield."""
    try:
        with urlopen("http://127.0.0.1:8188/queue", timeout=2.5) as resp:
            queue_data = json.loads(resp.read().decode("utf-8", errors="replace") or "{}")
        if queue_data.get("queue_running") or queue_data.get("queue_pending"):
            raise RuntimeError("图片生成器 (ComfyUI) 正在执行或排队生图任务，请等待生图完成后再开始训练。")
        free_req = Request(
            "http://127.0.0.1:8188/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(free_req, timeout=8.0) as resp:
            resp.read()
        time.sleep(1.0)
    except URLError as exc:
        if not isinstance(getattr(exc, "reason", None), ConnectionRefusedError):
            pass
    except OSError:
        pass

    min_free_mib = 4600 if mode == "eco" else 5600
    deadline = time.monotonic() + 15.0
    notified = False
    while time.monotonic() < deadline:
        translating = False
        try:
            with urlopen("http://127.0.0.1:8191/api/health", timeout=1.5) as resp:
                h = json.loads(resp.read().decode("utf-8", errors="replace") or "{}")
                translating = bool(isinstance(h, dict) and h.get("translating"))
        except (URLError, OSError, ValueError):
            translating = False
        if not translating:
            used, total = gpu_memory_info_mib()
            if used is None or (used <= 2560 and (total is None or (total - used) >= min_free_mib)):
                break
        if report is not None and not notified:
            report(progress=4, message="正在等待后台词库翻译或空闲缓存释放显存…")
            notified = True
        time.sleep(0.6)


def _normalize_attempt_spec(attempt_spec):
    if isinstance(attempt_spec, dict):
        return {
            "dir": str(attempt_spec["dir"]),
            "blocks": int(attempt_spec["blocks"]),
            "blocks_to_swap": int(attempt_spec.get("blocks_to_swap", 0)),
            "optimizer": str(attempt_spec.get("optimizer", "AdamW")),
            "split_attn": bool(attempt_spec.get("split_attn", False)),
        }
    blocks = int(attempt_spec)
    return {
        "dir": f"blocks_{blocks}",
        "blocks": blocks,
        "blocks_to_swap": 0,
        "optimizer": "AdamW",
        "split_attn": False,
    }


def run_attempt(config, job_dir, name, steps, interval, attempt_spec, report, *, learning_rate=0.0001,
                parent_weights=None, parent_info=None):
    spec = _normalize_attempt_spec(attempt_spec)
    blocks = spec["blocks"]
    blocks_to_swap = spec["blocks_to_swap"]
    optimizer_type = spec["optimizer"]
    split_attn = spec["split_attn"]
    attempt = job_dir / spec["dir"]
    weights_dir = attempt / "weights"
    weights_dir.mkdir(parents=True, exist_ok=False)
    log_path = attempt / "training.log"
    command = training_command(
        config, weights_dir, name, steps, interval, blocks,
        learning_rate=learning_rate, parent_weights=parent_weights, parent_info=parent_info,
        blocks_to_swap=blocks_to_swap, optimizer_type=optimizer_type, split_attn=split_attn,
    )
    write_json(attempt / "command.json", command)
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.update({"HF_HOME": str(TRAINING_ROOT / "cache" / "huggingface"),
                "TEMP": str(TRAINING_ROOT / "scratch"), "TMP": str(TRAINING_ROOT / "scratch"),
                "PYTHONUTF8": "1", "TOKENIZERS_PARALLELISM": "false"})
    started, completed, peak = time.monotonic(), 0, None
    oom, nonfinite = False, False
    lines, carry = deque(maxlen=35), ""
    swap_note = f" · 交换 {blocks_to_swap} 块" if blocks_to_swap > 0 else ""
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, cwd=TRAINER_DIR, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            with log_path.open("rb") as reader:
                while True:
                    chunk = reader.read(512 * 1024)
                    if chunk:
                        # Keep a small carry for split progress lines; never reread an unbounded log.
                        text = carry + chunk.decode("utf-8", errors="replace")
                        oom = oom or bool(OOM_PATTERN.search(text))
                        nonfinite = nonfinite or bool(BAD_LOSS.search(text))
                        for match in STEP_PROGRESS.finditer(text):
                            completed = max(completed, int(match.group(1)))
                        new_lines = re.split(r"[\r\n]+", ANSI.sub("", text))
                        lines.extend(line[-450:] for line in new_lines[:-1] if line.strip())
                        carry = new_lines[-1][-8192:]
                        if process.poll() is None:
                            # Drain large bursts before reporting, while bounding each memory allocation.
                            continue
                    exited = process.poll() is not None
                    if exited and chunk:
                        continue
                    used = None if exited else gpu_used_mib()
                    if used is not None:
                        peak = max(used, peak or 0)
                    report(progress=min(94, 5 + int(89 * completed / steps)),
                           message=f"训练 {completed}/{steps} 步 · 保留 {blocks} 块{swap_note}" +
                                   (f" · 显存 {used / 1024:.1f} GB" if used is not None else ""),
                           log_tail=list(lines) + ([carry[-450:]] if carry.strip() else []),
                           completed_steps=completed, trainer_pid=process.pid, retained_blocks=blocks,
                           blocks_to_swap=blocks_to_swap, optimizer_type=optimizer_type,
                           observed_peak_mib=peak, log=str(log_path),
                           elapsed_seconds=round(time.monotonic() - started))
                    if exited:
                        break
                    time.sleep(2)
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    result = {"attempt_dir": spec["dir"], "blocks": blocks, "blocks_to_swap": blocks_to_swap,
              "optimizer": optimizer_type, "split_attn": split_attn,
              "completed_steps": completed, "exit_code": process.returncode,
              "duration_seconds": round(time.monotonic() - started), "oom": oom,
              "nonfinite_loss": nonfinite, "log": str(log_path), "observed_peak_mib": peak}
    write_json(attempt / "result.json", result)
    return result, weights_dir


def make_workflow(filename, trigger, name):
    graph = json.loads(WORKFLOW_TEMPLATE.read_text(encoding="utf-8-sig"))
    nodes, links = graph["nodes"], graph["links"]
    node_map = {node["id"]: node for node in nodes}
    sampler = next(node for node in nodes if node["type"] == "KSampler")
    model_input = next(item for item in sampler["inputs"] if item["name"] == "model")
    model_link = next(link for link in links if link[0] == model_input["link"])
    source, source_slot = node_map[model_link[1]], model_link[2]
    if source["type"] != "UNETLoader":
        raise ValueError("工作流模板的采样模型入口已更改，请恢复 Anima-Turbo.json 模板。")
    source["widgets_values"][0] = "anima-base-v1.0.safetensors"
    node_id = max(node_map) + 1
    link_id = max(link[0] for link in links) + 1
    output_links = source["outputs"][source_slot].setdefault("links", [])
    output_links.remove(model_link[0])
    output_links.append(link_id)
    model_link[1], model_link[2] = node_id, 0
    links.append([link_id, source["id"], source_slot, node_id, 0, "MODEL"])
    nodes.append({"id": node_id, "type": "LoraLoaderModelOnly", "pos": [345, 175], "size": [285, 84],
                  "flags": {}, "order": source.get("order", 0) + 1, "mode": 0,
                  "inputs": [{"name": "model", "type": "MODEL", "link": link_id}],
                  "outputs": [{"name": "MODEL", "type": "MODEL", "links": [model_link[0]]}],
                  "properties": {"Node name for S&R": "LoraLoaderModelOnly"},
                  "widgets_values": [filename, 0.8]})
    sampler["widgets_values"] = [42, "randomize", 30, 4, "euler", "simple", 1]
    positive_input = next(item for item in sampler["inputs"] if item["name"] == "positive")
    positive_link = next(link for link in links if link[0] == positive_input["link"])
    positive = node_map[positive_link[1]]
    if positive["type"] != "CLIPTextEncode":
        raise ValueError("工作流模板的正向提示词入口已更改。")
    positive["widgets_values"] = [trigger + ", masterpiece, best quality, 1girl, solo, long silver hair, "
                                   "blue eyes, white dress, standing in a flower garden, sunlight, "
                                   "detailed background, anime illustration"]
    link_source = {link[0]: node_map.get(link[1]) for link in links}

    def _is_upscaled_save(save_node):
        cur = save_node
        for _ in range(6):
            img_in = next((item for item in cur.get("inputs", []) if item.get("link") is not None), None)
            if not img_in:
                return False
            upstream = link_source.get(img_in["link"])
            if not upstream:
                return False
            if upstream.get("type") in {"ImageUpscaleWithModel", "ImageScaleBy", "ImageScale", "LatentUpscale"}:
                return True
            cur = upstream
        return False

    save_nodes = [node for node in nodes if node["type"] == "SaveImage"]
    hd_flags = [_is_upscaled_save(node) for node in save_nodes]
    for index, node in enumerate(save_nodes):
        is_hd = hd_flags[index] if any(hd_flags) else bool(index)
        node["widgets_values"] = [name + ("-HD" if is_hd else "")]
    graph.update(id=str(uuid.uuid4()), revision=0, last_node_id=node_id, last_link_id=link_id)
    return graph


def validate_checkpoint(path):
    from safetensors.torch import load_file
    import torch
    tensors = load_file(str(path), device="cpu")
    if not tensors or any(not torch.isfinite(tensor).all().item() for tensor in tensors.values()):
        raise ValueError(f"模型为空或包含无效数值，未导入 ComfyUI：{path.name}")


def install_result(weights_dir, name, graph, job_dir, lineage=None, workflow_name=None):
    # Only a successfully completed final model enters ComfyUI. Step snapshots stay in the run folder.
    source = weights_dir / (name + ".safetensors")
    if not source.is_file():
        raise FileNotFoundError(f"训练没有生成最终模型：{source}")
    validate_checkpoint(source)
    if workflow_name is None:
        request_file = Path(job_dir) / "request.json"
        request = json.loads(request_file.read_text(encoding="utf-8-sig"))
        workflow_name = build_workflow_identity(request, trained_at=(lineage or {}).get("created_at"))["workflow_name"]
    if (not isinstance(workflow_name, str) or Path(workflow_name).name != workflow_name or
            not workflow_name.endswith(".json") or re.search(r'[<>:"/\\|?*\x00-\x1f]', workflow_name)):
        raise ValueError("工作流导出文件名无效。")
    # Keep trainer checkpoints internal; ComfyUI lists the installed filename.
    # Deriving both outputs from one stem guarantees matching model/workflow names.
    target = LORA_DIR / (Path(workflow_name).stem + ".safetensors")
    workflow = WORKFLOW_DIR / workflow_name
    sidecar = target.with_suffix(".training.json")
    if target.exists() or workflow.exists() or sidecar.exists():
        raise FileExistsError("本次输出名称已存在；未覆盖任何已安装文件。")
    LORA_DIR.mkdir(parents=True, exist_ok=True)
    WORKFLOW_DIR.mkdir(parents=True, exist_ok=True)
    staged_model = LORA_DIR / (".model-" + uuid.uuid4().hex + ".installing")
    staged_workflow = WORKFLOW_DIR / (".workflow-" + uuid.uuid4().hex + ".installing")
    staged_sidecar = LORA_DIR / (".lineage-" + uuid.uuid4().hex + ".installing")
    installed = []
    try:
        shutil.copy2(source, staged_model)
        output_hash = sha256(source)
        if output_hash != sha256(staged_model):
            raise ValueError("模型复制校验失败，未安装。")
        atomic_bytes(staged_workflow, json.dumps(graph, ensure_ascii=False, indent=2).encode("utf-8"))
        if lineage is not None:
            file_stat = staged_model.stat()
            provenance = {**lineage, "output_name": target.stem, "internal_output_name": name,
                          "model_name": target.name, "workflow_name": workflow_name, "output_sha256": output_hash,
                          "model_size": file_stat.st_size, "model_mtime_ns": file_stat.st_mtime_ns}
            write_json(staged_sidecar, provenance)
        # A cancellation can leave a complete validated model here, but never a partial checkpoint.
        staged_model.rename(target)
        installed.append(target)
        staged_workflow.rename(workflow)
        installed.append(workflow)
        if lineage is not None:
            staged_sidecar.rename(sidecar)
            installed.append(sidecar)
    except BaseException:
        for path in installed:
            path.unlink(missing_ok=True)
        raise
    finally:
        staged_model.unlink(missing_ok=True)
        staged_workflow.unlink(missing_ok=True)
        staged_sidecar.unlink(missing_ok=True)
    write_json(job_dir / "installed.json", {"output": str(target), "workflow": str(workflow),
                                           "workflow_name": workflow_name})
    # Auto-refresh Studio starter workflows so Lora1/Lora2 slots unlock immediately upon first trained LoRA!
    try:
        import importlib.util
        dist_py = TRAINING_ROOT.parent / "scripts" / "workflow_distributor.py"
        if dist_py.is_file():
            spec = importlib.util.spec_from_file_location("anima_workflow_distributor", str(dist_py))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                mod.sync_comfy_workflows(TRAINING_ROOT.parent, quiet=True)
    except Exception:
        pass
    result = {"output": str(target), "workflow": str(workflow), "workflow_name": workflow_name}
    if lineage is not None:
        result["provenance"] = str(sidecar)
    return result


def continuation_settings(request):
    mode = request.get("training_mode", "new")
    if mode not in {"new", "continue"}:
        raise ValueError("请选择从底模新训或从已有 LoRA 续训。")
    value = request.get("learning_rate", 0.00005 if mode == "continue" else 0.0001)
    if isinstance(value, bool):
        raise ValueError("学习率必须是有效数字。")
    try:
        learning_rate = float(value)
    except (ValueError, TypeError):
        raise ValueError("学习率必须是有效数字。")
    if not math.isfinite(learning_rate) or not 0.0000001 <= learning_rate <= 0.001:
        raise ValueError("学习率须在 0.0000001–0.001 之间。")
    return mode, learning_rate


def snapshot_parent_lora(request, job_dir):
    source = resolve_lora(request.get("resume_lora", ""), LORA_DIR)
    provided_path = request.get("source_lora_path")
    if provided_path and Path(provided_path).resolve(strict=True) != source:
        raise ValueError("续训来源与所选 LoRA 不一致。")
    details = inspect_lora(source, MODEL_DIR / "diffusion_models" / "anima-base-v1.0.safetensors")
    source_hash = sha256(source)
    if details.get("lineage_sha256") and details["lineage_sha256"] != source_hash:
        raise ValueError("来源 LoRA 与其训练记录不一致，请检查文件后重试。")
    destination = Path(job_dir) / "parent_lora.safetensors"
    if destination.exists():
        raise FileExistsError("本次任务已有来源模型快照，未覆盖。")
    temporary = destination.with_name(destination.name + "." + uuid.uuid4().hex + ".copying")
    try:
        shutil.copy2(source, temporary)
        if sha256(temporary) != source_hash:
            raise ValueError("续训来源在复制时发生变化，已停止且未修改原模型。")
        temporary.rename(destination)
    finally:
        temporary.unlink(missing_ok=True)
    # Reinspect the exact frozen copy, then validate finite tensors on CPU before
    # any GPU process starts. Neither source weights nor old image datasets are loaded for training.
    frozen = inspect_lora(destination, MODEL_DIR / "diffusion_models" / "anima-base-v1.0.safetensors")
    validate_checkpoint(destination)
    if sha256(destination) != source_hash or frozen["modules"] != details["modules"]:
        raise ValueError("来源模型快照校验失败。")
    parent = {key: details.get(key) for key in ("name", "path", "rank", "ranks", "alpha", "alphas", "modules",
                                               "trigger", "base_model", "trained_steps", "cumulative_steps")}
    parent.update(name=request["resume_lora"], sha256=source_hash, snapshot=str(destination))
    write_json(Path(job_dir) / "parent_lora.json", parent)
    return destination, parent


def prune_completed_job_cache(job_dir, superseded_job_id=None):
    """Remove duplicate source images, .npz caches, and internal step checkpoints after final LoRA installation, keeping .txt snapshots and JSON logs intact."""
    targets = [Path(job_dir)]
    if superseded_job_id and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", str(superseded_job_id)):
        sup_dir = Path(job_dir).parent / str(superseded_job_id)
        if sup_dir.is_dir() and not sup_dir.is_symlink():
            targets.append(sup_dir)
    removable_exts = IMAGE_EXTENSIONS | {".npz"}
    for target_dir in targets:
        ds_dir = target_dir / "dataset"
        if ds_dir.is_dir():
            for item in ds_dir.iterdir():
                if item.is_file() and not item.is_symlink() and item.suffix.lower() in removable_exts:
                    item.unlink(missing_ok=True)
        (target_dir / "parent_lora.safetensors").unlink(missing_ok=True)
        for ckpt in target_dir.glob("blocks_*/weights/*.safetensors"):
            if ckpt.is_file() and not ckpt.is_symlink():
                ckpt.unlink(missing_ok=True)


def _execute_training_loop(config, job_dir, name, steps, interval, attempts_to_try, report, *,
                           learning_rate, parent_weights, parent, training_mode,
                           cumulative, pairs_count, graph, lineage, workflow_name,
                           memory_mode="fast"):
    (TRAINING_ROOT / "scratch").mkdir(parents=True, exist_ok=True)
    prepare_training_gpu(report, mode=memory_mode)
    for index, attempt_spec in enumerate(attempts_to_try):
        spec = _normalize_attempt_spec(attempt_spec)
        blocks = spec["blocks"]
        swap = spec["blocks_to_swap"]
        swap_note = f" · 交换 {swap} 块" if swap > 0 else ""
        report(progress=5, message=("从已有 LoRA 权重继续学习" if parent else "从底模新训") +
               f" · 本次 {steps} 步 · 保留 {blocks} 块{swap_note} · 正在准备缓存…", training_mode=training_mode,
               parent_lora=parent["name"] if parent else "", added_steps=steps, cumulative_steps=cumulative,
               retained_blocks=blocks, blocks_to_swap=swap, optimizer_type=spec["optimizer"])
        result, weights_dir = run_attempt(config, job_dir, name, steps, interval, spec, report,
                                         learning_rate=learning_rate, parent_weights=parent_weights, parent_info=parent)
        if result["exit_code"] == 0 and result["completed_steps"] >= steps and not result["nonfinite_loss"]:
            report(progress=96, message="训练完成，检查模型数值并导入 ComfyUI…")
            outputs = install_result(weights_dir, name, graph, job_dir, lineage=lineage, workflow_name=workflow_name)
            try:
                prune_completed_job_cache(job_dir, (lineage or {}).get("recovery_source_job"))
            except OSError:
                pass
            report(status="completed", progress=100,
                   message="续训完成，已另存新 LoRA 并导入 ComfyUI，原成果保留。" if parent else "训练完成，模型与专属工作流已导入 ComfyUI。",
                   processed=pairs_count, completed_steps=steps, training_mode=training_mode,
                   parent_lora=parent["name"] if parent else "", added_steps=steps, cumulative_steps=cumulative, **outputs)
            return
        if result["oom"] and index + 1 < len(attempts_to_try):
            report(progress=5, message="显存不足，自动切换更省显存的分块交换档位并从头重试…")
            continue
        reason = "显存不足" if result["oom"] else "损失出现 NaN/Inf" if result["nonfinite_loss"] else "训练进程未正常完成"
        raise RuntimeError(f"{reason}，模型未导入。详细日志：{result['log']}")


def find_job_checkpoints(job_dir):
    """Return sorted header-inspected checkpoints created by a training job."""
    job_dir = Path(job_dir)
    base_model = MODEL_DIR / "diffusion_models" / "anima-base-v1.0.safetensors"
    candidates = []
    for path in job_dir.glob("blocks_*/weights/*.safetensors"):
        if not path.is_file() or path.name.startswith("."):
            continue
        blocks = None
        blocks_to_swap = 0
        match = re.fullmatch(r"blocks_(\d+)(?:_swap(\d+))?", path.parent.parent.name)
        if match:
            blocks = int(match.group(1))
            blocks_to_swap = int(match.group(2) or 0)
        step_match = re.search(r"-step(\d+)$", path.stem)
        filename_steps = int(step_match.group(1)) if step_match else None
        try:
            stat = path.stat()
            info = inspect_lora(path, base_model)
            steps = info.get("trained_steps") if info.get("trained_steps") is not None else filename_steps
            candidates.append({
                "name": path.name, "path": str(path), "blocks": blocks,
                "blocks_to_swap": blocks_to_swap,
                "steps": steps, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                "compatible": bool(info.get("compatible")), "error": info.get("error", ""),
                "rank": info.get("rank"), "alpha": info.get("alpha"),
            })
        except (OSError, ValueError) as exc:
            stat = path.stat() if path.exists() else None
            candidates.append({
                "name": path.name, "path": str(path), "blocks": blocks,
                "blocks_to_swap": blocks_to_swap,
                "steps": filename_steps, "size": stat.st_size if stat else 0,
                "mtime_ns": stat.st_mtime_ns if stat else 0,
                "compatible": False, "error": str(exc), "rank": None, "alpha": None,
            })
    candidates.sort(key=lambda item: (item["compatible"], item["steps"] or 0, item["mtime_ns"]), reverse=True)
    return candidates


def resolve_job_checkpoint(job_dir, checkpoint_name):
    job_root = Path(job_dir).resolve(strict=True)
    if not isinstance(checkpoint_name, str) or not checkpoint_name.strip() or Path(checkpoint_name).name != checkpoint_name:
        raise ValueError("检查点文件名无效。")
    for item in find_job_checkpoints(job_root):
        if item["name"] == checkpoint_name:
            target = Path(item["path"]).resolve(strict=True)
            target.relative_to(job_root)
            return target, item
    raise FileNotFoundError(f"在任务中未找到检查点：{checkpoint_name}")


def _write_recovery_dataset_toml(dataset_dir, job_dir):
    config = Path(job_dir) / "dataset.toml"
    text = (
        "[general]\ncaption_extension = '.txt'\nshuffle_caption = false\nkeep_tokens = 1\n"
        "enable_bucket = true\nmin_bucket_reso = 256\nmax_bucket_reso = 1024\nbucket_reso_steps = 64\n"
        "\n[[datasets]]\nresolution = 1024\nbatch_size = 1\n\n[[datasets.subsets]]\n"
        f"image_dir = {json.dumps(Path(dataset_dir).as_posix(), ensure_ascii=False)}\nnum_repeats = 1\n"
    )
    atomic_bytes(config, text.encode("utf-8"))
    return config


def install_recovery_checkpoint(job_dir, checkpoint_name):
    """Validate and install an intermediate checkpoint from an interrupted job."""
    job_dir = Path(job_dir).resolve(strict=True)
    checkpoint_path, item = resolve_job_checkpoint(job_dir, checkpoint_name)
    base_model = MODEL_DIR / "diffusion_models" / "anima-base-v1.0.safetensors"
    details = inspect_lora(checkpoint_path, base_model)
    validate_checkpoint(checkpoint_path)
    request_file = job_dir / "request.json"
    training_file = job_dir / "training.json"
    request = json.loads(request_file.read_text(encoding="utf-8-sig")) if request_file.is_file() else {}
    prior_training = json.loads(training_file.read_text(encoding="utf-8-sig")) if training_file.is_file() else {}
    now = datetime.now(timezone(timedelta(hours=8)))
    identity = build_workflow_identity(
        {"dataset": request.get("dataset", ""), "trigger": request.get("trigger") or details.get("trigger") or "mystyle",
         "job_id": job_dir.name, "job_dir": str(job_dir)},
        trained_at=now,
    )
    step_num = item.get("steps") or 0
    base_stem = f"{Path(identity['model_name']).stem}-step{step_num}" if step_num else f"{Path(identity['model_name']).stem}-ckpt"
    stem = base_stem
    counter = 1
    while any((path.exists()) for path in (
        LORA_DIR / f"{stem}.safetensors",
        LORA_DIR / f"{stem}.training.json",
        WORKFLOW_DIR / f"{stem}.json",
    )):
        counter += 1
        stem = f"{base_stem}-{counter}"
    model_name = f"{stem}.safetensors"
    workflow_name = f"{stem}.json"
    trigger = request.get("trigger") or details.get("trigger") or "mystyle"
    graph = make_workflow(model_name, trigger, stem)
    prior_parent = prior_training.get("parent") if isinstance(prior_training.get("parent"), dict) else None
    parent_cum = prior_parent.get("cumulative_steps") if prior_parent and isinstance(prior_parent.get("cumulative_steps"), int) else 0
    cumulative = (parent_cum + step_num) if step_num else prior_training.get("cumulative_steps")
    lineage = {
        "format_version": 1, "training_mode": prior_training.get("training_mode", "new"),
        "parent": prior_parent, "added_steps": step_num or prior_training.get("added_steps"),
        "cumulative_steps": cumulative, "learning_rate": prior_training.get("learning_rate", request.get("learning_rate")),
        "trigger": trigger, "base_model": "anima-base-v1.0.safetensors",
        "recovered_from_job": job_dir.name, "recovered_checkpoint": checkpoint_path.name,
        "images": prior_training.get("images", len(request.get("images", []))),
        "created_at": now.isoformat(), "workflow_name": workflow_name, "model_name": model_name,
        "material_author": identity["author"], "workflow_training_time": identity["training_time"],
        "workflow_author_source": identity["author_source"],
    }
    LORA_DIR.mkdir(parents=True, exist_ok=True)
    WORKFLOW_DIR.mkdir(parents=True, exist_ok=True)
    target = LORA_DIR / model_name
    workflow = WORKFLOW_DIR / workflow_name
    sidecar = target.with_suffix(".training.json")
    staged_model = LORA_DIR / (".model-" + uuid.uuid4().hex + ".installing")
    staged_workflow = WORKFLOW_DIR / (".workflow-" + uuid.uuid4().hex + ".installing")
    staged_sidecar = LORA_DIR / (".lineage-" + uuid.uuid4().hex + ".installing")
    installed = []
    try:
        shutil.copy2(checkpoint_path, staged_model)
        output_hash = sha256(checkpoint_path)
        if output_hash != sha256(staged_model):
            raise ValueError("检查点复制校验失败，未导出。")
        atomic_bytes(staged_workflow, json.dumps(graph, ensure_ascii=False, indent=2).encode("utf-8"))
        file_stat = staged_model.stat()
        provenance = {**lineage, "output_name": stem, "internal_output_name": checkpoint_path.stem,
                      "model_name": model_name, "workflow_name": workflow_name, "output_sha256": output_hash,
                      "model_size": file_stat.st_size, "model_mtime_ns": file_stat.st_mtime_ns}
        write_json(staged_sidecar, provenance)
        staged_model.rename(target); installed.append(target)
        staged_workflow.rename(workflow); installed.append(workflow)
        staged_sidecar.rename(sidecar); installed.append(sidecar)
    except BaseException:
        for path in installed:
            path.unlink(missing_ok=True)
        raise
    finally:
        staged_model.unlink(missing_ok=True)
        staged_workflow.unlink(missing_ok=True)
        staged_sidecar.unlink(missing_ok=True)
    return {"output": str(target), "workflow": str(workflow), "workflow_name": workflow_name,
            "provenance": str(sidecar), "steps": step_num}


def resume_job(request, report):
    """Continue or retry an interrupted job reusing its cached snapshot and optional checkpoint."""
    steps = request.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 1_000_000:
        raise ValueError("训练步数必须是 1 到 1000000 的整数。")
    mode = request.get("memory_mode", "fast")
    if mode not in MEMORY_MODES:
        raise ValueError("未知的显存配置。")
    source_job_id = request.get("recovery_source_job", "")
    if not isinstance(source_job_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", source_job_id):
        raise ValueError("原中断任务标识无效。")
    jobs_root = (TRAINING_ROOT / "training-ui" / "jobs").resolve(strict=True)
    source_job_dir = (jobs_root / source_job_id).resolve(strict=True)
    source_job_dir.relative_to(jobs_root)
    job_dir = Path(request["job_dir"])
    required = [PYTHON, TRAINER_DIR / "anima_train_network.py", WORKFLOW_TEMPLATE,
                MODEL_DIR / "diffusion_models" / "anima-base-v1.0.safetensors",
                MODEL_DIR / "text_encoders" / "qwen_3_06b_base.safetensors",
                MODEL_DIR / "vae" / "qwen_image_vae.safetensors"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"缺少训练组件：{path}")
    learning_rate = float(request.get("learning_rate", 0.0001))
    if not math.isfinite(learning_rate) or not 0.0000001 <= learning_rate <= 0.001:
        raise ValueError("学习率须在 0.0000001–0.001 之间。")
    workflow_identity = build_workflow_identity(request)
    target = LORA_DIR / workflow_identity["model_name"]
    if any(path.exists() for path in (target, target.with_suffix(".training.json"),
                                     WORKFLOW_DIR / workflow_identity["workflow_name"])):
        raise FileExistsError("本次输出名称已存在；未开始训练或覆盖任何已安装文件。")
    suffix = re.sub(r"[^a-zA-Z0-9]", "", str(request.get("job_id", "")).rsplit("_", 1)[-1])[:8] or uuid.uuid4().hex[:8]
    name = "ui_" + datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S") + "_" + suffix

    checkpoint_name = request.get("recovery_checkpoint") or ""
    parent_weights, parent, training_mode = None, None, "new"
    prior_training_file = source_job_dir / "training.json"
    prior_training = json.loads(prior_training_file.read_text(encoding="utf-8-sig")) if prior_training_file.is_file() else {}
    if checkpoint_name:
        report(progress=0, message="校验中断检查点，建立来源快照…")
        ckpt_path, ckpt_meta = resolve_job_checkpoint(source_job_dir, checkpoint_name)
        details = inspect_lora(ckpt_path, MODEL_DIR / "diffusion_models" / "anima-base-v1.0.safetensors")
        validate_checkpoint(ckpt_path)
        parent_copy = job_dir / "parent_lora.safetensors"
        shutil.copy2(ckpt_path, parent_copy)
        parent_hash = sha256(parent_copy)
        prior_parent = prior_training.get("parent") if isinstance(prior_training.get("parent"), dict) else {}
        prior_parent_steps = prior_parent.get("cumulative_steps") if isinstance(prior_parent.get("cumulative_steps"), int) else 0
        ckpt_steps = ckpt_meta.get("steps") or details.get("trained_steps") or 0
        parent_cumulative = prior_parent_steps + ckpt_steps if ckpt_steps else None
        parent = {key: details.get(key) for key in ("name", "path", "rank", "ranks", "alpha", "alphas", "modules",
                                                   "trigger", "base_model", "trained_steps")}
        parent.update(name=ckpt_path.name, sha256=parent_hash, snapshot=str(parent_copy),
                      cumulative_steps=parent_cumulative, interrupted_job=source_job_dir.name)
        write_json(job_dir / "parent_lora.json", parent)
        parent_weights = parent_copy
        training_mode = "continue"
    elif prior_training.get("training_mode") == "continue" and (source_job_dir / "parent_lora.safetensors").is_file():
        old_parent_copy = source_job_dir / "parent_lora.safetensors"
        details = inspect_lora(old_parent_copy, MODEL_DIR / "diffusion_models" / "anima-base-v1.0.safetensors")
        validate_checkpoint(old_parent_copy)
        parent_copy = job_dir / "parent_lora.safetensors"
        shutil.copy2(old_parent_copy, parent_copy)
        old_parent_meta = json.loads((source_job_dir / "parent_lora.json").read_text(encoding="utf-8-sig")) if (source_job_dir / "parent_lora.json").is_file() else {}
        parent = {**old_parent_meta, "snapshot": str(parent_copy), "sha256": sha256(parent_copy), "interrupted_job": source_job_dir.name}
        write_json(job_dir / "parent_lora.json", parent)
        parent_weights = parent_copy
        training_mode = "continue"

    graph = make_workflow(workflow_identity["model_name"], request["trigger"],
                          Path(workflow_identity["model_name"]).stem)
    report(progress=2, message="准备训练快照与缓存…", training_mode=training_mode)
    frozen_dataset = source_job_dir / "dataset"
    frozen_snapshot = source_job_dir / "snapshot.json"
    if frozen_dataset.is_dir() and frozen_snapshot.is_file():
        shutil.copy2(frozen_snapshot, job_dir / "snapshot.json")
        shutil.copytree(frozen_dataset, job_dir / "dataset")
        config = _write_recovery_dataset_toml(job_dir / "dataset", job_dir)
        pairs_count = len(json.loads(frozen_snapshot.read_text(encoding="utf-8-sig")))
    else:
        pairs = dataset_pairs(request["images"], require_guard=True)
        previous = request.get("old_triggers", []) + [request.get("old_trigger", "")]
        if parent and parent.get("trigger"):
            previous.append(parent["trigger"])
        config = create_snapshot(pairs, job_dir, request["trigger"], previous, approved_items=request["images"])
        pairs_count = len(pairs)

    interval = max(100, ((steps + 999) // 1000) * 100)
    attempts_to_try = attempts_for_memory_mode(mode)
    blocks_to_try = [a["blocks"] for a in attempts_to_try]
    parent_steps = parent.get("cumulative_steps") if parent else 0
    cumulative = parent_steps + steps if parent_steps is not None else None
    lineage = {"format_version": 1, "training_mode": training_mode, "parent": parent,
               "added_steps": steps, "cumulative_steps": cumulative, "learning_rate": learning_rate,
               "trigger": request["trigger"], "base_model": "anima-base-v1.0.safetensors",
               "optimizer_state_restored": False, "dataset_scope": "current_request_only",
               "recovery_source_job": source_job_dir.name,
               "images": pairs_count, "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat()}
    lineage.update(workflow_name=workflow_identity["workflow_name"],
                   model_name=workflow_identity["model_name"],
                   material_author=workflow_identity["author"],
                   workflow_training_time=workflow_identity["training_time"],
                   workflow_author_source=workflow_identity["author_source"])
    write_json(job_dir / "training.json", {"name": name, "steps": steps, "images": pairs_count,
                                          "memory_mode": mode, "blocks_to_try": blocks_to_try,
                                          "attempts_to_try": attempts_to_try,
                                          "save_every": interval, **lineage})
    _execute_training_loop(config, job_dir, name, steps, interval, attempts_to_try, report,
                           learning_rate=learning_rate, parent_weights=parent_weights, parent=parent,
                           training_mode=training_mode, cumulative=cumulative, pairs_count=pairs_count,
                           graph=graph, lineage=lineage, workflow_name=workflow_identity["workflow_name"],
                           memory_mode=mode)


def train(request, report):
    steps = request.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 1_000_000:
        raise ValueError("训练步数必须是 1 到 1000000 的整数。")
    mode = request.get("memory_mode", "fast")
    if mode not in MEMORY_MODES:
        raise ValueError("未知的显存配置。")
    training_mode, learning_rate = continuation_settings(request)
    job_dir = Path(request["job_dir"])
    # This check is mandatory even when a forged worker request turns off the
    # optional UI review checkbox. It runs before model copying or GPU work.
    pairs = dataset_pairs(request["images"], require_guard=True)
    workflow_identity = build_workflow_identity(request)
    # Detect naming collisions before a potentially long GPU run, then check again
    # during installation so existing completed models are never overwritten.
    target = LORA_DIR / workflow_identity["model_name"]
    if any(path.exists() for path in (target, target.with_suffix(".training.json"),
                                     WORKFLOW_DIR / workflow_identity["workflow_name"])):
        raise FileExistsError("本次输出名称已存在；未开始训练或覆盖任何已安装文件。")
    suffix = re.sub(r"[^a-zA-Z0-9]", "", str(request.get("job_id", "")).rsplit("_", 1)[-1])[:8] or uuid.uuid4().hex[:8]
    name = "ui_" + datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S") + "_" + suffix
    # Fail early if a dependency is missing, before preparing data or starting the GPU.
    required = [PYTHON, TRAINER_DIR / "anima_train_network.py", WORKFLOW_TEMPLATE,
                MODEL_DIR / "diffusion_models" / "anima-base-v1.0.safetensors",
                MODEL_DIR / "text_encoders" / "qwen_3_06b_base.safetensors",
                MODEL_DIR / "vae" / "qwen_image_vae.safetensors"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"缺少训练组件：{path}")
    parent_weights, parent = None, None
    if training_mode == "continue":
        report(progress=0, message="检查已有 LoRA，建立独立来源快照…", training_mode=training_mode)
        parent_weights, parent = snapshot_parent_lora(request, job_dir)
    graph = make_workflow(workflow_identity["model_name"], request["trigger"],
                          Path(workflow_identity["model_name"]).stem)
    report(progress=1, message="检查图片与描述，建立独立训练快照…")
    previous = request.get("old_triggers", []) + [request.get("old_trigger", "")]
    if parent and parent.get("trigger"):
        previous.append(parent["trigger"])
    config = create_snapshot(pairs, job_dir, request["trigger"], previous,
                             approved_items=request["images"])
    interval = max(100, ((steps + 999) // 1000) * 100)
    attempts_to_try = attempts_for_memory_mode(mode)
    blocks_to_try = [a["blocks"] for a in attempts_to_try]
    parent_steps = parent.get("cumulative_steps") if parent else 0
    cumulative = parent_steps + steps if parent_steps is not None else None
    lineage = {"format_version": 1, "training_mode": training_mode, "parent": parent,
               "added_steps": steps, "cumulative_steps": cumulative, "learning_rate": learning_rate,
               "trigger": request["trigger"], "base_model": "anima-base-v1.0.safetensors",
               "optimizer_state_restored": False, "dataset_scope": "current_request_only",
               "images": len(pairs), "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat()}
    lineage.update(workflow_name=workflow_identity["workflow_name"],
                   model_name=workflow_identity["model_name"],
                   material_author=workflow_identity["author"],
                   workflow_training_time=workflow_identity["training_time"],
                   workflow_author_source=workflow_identity["author_source"])
    write_json(job_dir / "training.json", {"name": name, "steps": steps, "images": len(pairs),
                                          "memory_mode": mode, "blocks_to_try": blocks_to_try,
                                          "attempts_to_try": attempts_to_try,
                                          "save_every": interval, **lineage})
    _execute_training_loop(config, job_dir, name, steps, interval, attempts_to_try, report,
                           learning_rate=learning_rate, parent_weights=parent_weights, parent=parent,
                           training_mode=training_mode, cumulative=cumulative, pairs_count=len(pairs),
                           graph=graph, lineage=lineage, workflow_name=workflow_identity["workflow_name"],
                           memory_mode=mode)
