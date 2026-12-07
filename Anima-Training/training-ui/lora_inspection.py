"""Read-only Anima LoRA compatibility inspection without importing Torch."""
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import struct

_APP_DIR = Path(__file__).resolve().parent
COMFY_ROOT = _APP_DIR.parent.parent / "ComfyUI-Local" / "ComfyUI_windows_portable" / "ComfyUI"
LORA_DIR = COMFY_ROOT / "models" / "loras"
BASE_MODEL_PATH = COMFY_ROOT / "models" / "diffusion_models" / "anima-base-v1.0.safetensors"
JOBS_DIR = _APP_DIR / "jobs"
MAX_HEADER_BYTES = 16 * 1024 * 1024
_DTYPE_BYTES = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4,
                "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
_FLOAT_DTYPES = {"F16", "BF16", "F32", "F64"}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("模型头部存在重复字段。")
        result[key] = value
    return result


def read_header(path):
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("不是完整的 safetensors 文件。")
        length = struct.unpack("<Q", prefix)[0]
        if not 2 <= length <= MAX_HEADER_BYTES or length + 8 > size:
            raise ValueError("safetensors 头部长度无效。")
        try:
            header = json.loads(handle.read(length), object_pairs_hook=_unique_object)
        except (UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("无法读取 safetensors 头部。") from error
    if not isinstance(header, dict):
        raise ValueError("safetensors 头部格式无效。")
    metadata = header.get("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(key, str) or not isinstance(value, str) for key, value in metadata.items()):
        raise ValueError("模型元数据格式无效。")
    tensors = {key: value for key, value in header.items() if key != "__metadata__"}
    if not tensors:
        raise ValueError("模型文件没有权重。")
    payload_size = size - length - 8
    intervals = []
    for name, spec in tensors.items():
        if not isinstance(spec, dict) or spec.get("dtype") not in _DTYPE_BYTES:
            raise ValueError(f"不支持的权重类型：{name}")
        shape, offsets = spec.get("shape"), spec.get("data_offsets")
        if (not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape) or
                not isinstance(offsets, list) or len(offsets) != 2 or any(type(v) is not int for v in offsets)):
            raise ValueError(f"权重结构无效：{name}")
        start, end = offsets
        expected = math.prod(shape) * _DTYPE_BYTES[spec["dtype"]]
        if not 0 <= start <= end <= payload_size or end - start != expected:
            raise ValueError(f"权重长度无效或文件不完整：{name}")
        intervals.append((start, end))
    previous_end = 0
    for start, end in sorted(intervals):
        if start != previous_end:
            raise ValueError("模型权重数据区重叠或不连续。")
        previous_end = end
    if previous_end != payload_size:
        raise ValueError("模型数据区长度与权重不一致。")
    return metadata, tensors, length + 8


@lru_cache(maxsize=4)
def _base_layers_cached(path, size, modified):
    _, tensors, _ = read_header(Path(path))
    layers = {}
    for name, spec in tensors.items():
        if not name.endswith(".weight") or len(spec["shape"]) != 2:
            continue
        bare = name[:-len(".weight")]
        for prefix in ("model.diffusion_model.", "diffusion_model.", "net."):
            if bare.startswith(prefix):
                bare = bare[len(prefix):]
                break
        layers["lora_unet_" + bare.replace(".", "_")] = tuple(spec["shape"])
    if not layers:
        raise ValueError("无法识别本机 Anima Base 的权重结构。")
    return layers


def _base_layers(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return _base_layers_cached(str(path), stat.st_size, stat.st_mtime_ns)


def _scalar(path, offset, spec):
    if math.prod(spec["shape"]) != 1 or spec["dtype"] not in _FLOAT_DTYPES:
        raise ValueError("LoRA alpha 必须是浮点标量。")
    start, end = spec["data_offsets"]
    with Path(path).open("rb") as handle:
        handle.seek(offset + start)
        data = handle.read(end - start)
    if len(data) != end - start:
        raise ValueError("LoRA alpha 数据不完整。")
    if spec["dtype"] == "BF16":
        value = struct.unpack("<f", struct.pack("<I", struct.unpack("<H", data)[0] << 16))[0]
    else:
        value = struct.unpack({"F16": "<e", "F32": "<f", "F64": "<d"}[spec["dtype"]], data)[0]
    if not math.isfinite(value) or value < 0:
        raise ValueError("LoRA alpha 不是有效的非负数。")
    return value


def _read_json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _integer(value):
    if isinstance(value, bool):
        return None
    try:
        parsed = int(value)
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError):
        return None


def _hints(path, metadata):
    sidecar = _read_json(path.with_suffix(".training.json"))
    stat = path.stat()
    if sidecar and (not isinstance(sidecar.get("output_sha256"), str) or
                    not re.fullmatch(r"[0-9a-f]{64}", sidecar["output_sha256"]) or
                    sidecar.get("model_size") != stat.st_size or sidecar.get("model_mtime_ns") != stat.st_mtime_ns):
        sidecar = {}
    checkpoint_step = None
    match = re.fullmatch(r"ui_(\d{8}_\d{6}_[a-zA-Z0-9]+)(?:-step(\d+))?", path.stem)
    prior_job = {}
    if match:
        prior_job = _read_json(JOBS_DIR / match.group(1) / "training.json")
        checkpoint_step = _integer(match.group(2))
    trigger = ""
    for value in (sidecar.get("trigger"), prior_job.get("trigger"), metadata.get("modelspec.trigger_phrase"), metadata.get("ss_trigger")):
        if isinstance(value, str) and value.strip() and len(value.strip()) <= 80 and not any(ord(char) < 32 or char == "," for char in value):
            trigger = value.strip()
            break
    if not trigger:
        try:
            groups = json.loads(metadata.get("ss_tag_frequency", "{}"))
            first_tags = {next(iter(tags)) for tags in groups.values() if isinstance(tags, dict) and tags} if isinstance(groups, dict) else set()
            if len(first_tags) == 1:
                candidate = next(iter(first_tags))
                if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{2,79}", candidate) and candidate.casefold().endswith("style"):
                    trigger = candidate
        except (TypeError, ValueError):
            pass
    trained_steps = _integer(metadata.get("ss_steps"))
    if trained_steps is None:
        trained_steps = checkpoint_step
    cumulative = _integer(sidecar.get("cumulative_steps"))
    if cumulative is None:
        parent = prior_job.get("parent") if isinstance(prior_job.get("parent"), dict) else {}
        parent_steps = _integer(parent.get("cumulative_steps"))
        if parent_steps is not None and trained_steps is not None:
            cumulative = parent_steps + trained_steps
        elif prior_job and prior_job.get("training_mode", "new") == "new":
            cumulative = trained_steps
    sidecar_parent = sidecar.get("parent") if isinstance(sidecar.get("parent"), dict) else {}
    digest = sidecar.get("output_sha256", "")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        digest = ""
    return {"trigger": trigger, "trained_steps": trained_steps, "cumulative_steps": cumulative,
            "lineage_sha256": digest,
            "parent_name": sidecar_parent.get("name", "") if isinstance(sidecar_parent.get("name", ""), str) else ""}


def inspect_lora(path, base_model_path=None):
    """Return compatibility details or raise ValueError; no full tensor/GPU loading."""
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path.suffix.casefold() != ".safetensors":
        raise ValueError("请选择 safetensors 格式的 LoRA。")
    metadata, tensors, offset = read_header(path)
    module = metadata.get("ss_network_module", "")
    if module and module != "networks.lora_anima":
        raise ValueError("该 LoRA 不是 networks.lora_anima 格式，不能用于此 Anima 续训器。")
    architecture = metadata.get("ss_base_model_version", "")
    if architecture and "anima" not in str(architecture).casefold():
        raise ValueError("该 LoRA 的底模架构不是 Anima。")
    base = Path(base_model_path) if base_model_path is not None else BASE_MODEL_PATH
    trained_base = str(metadata.get("ss_sd_model_name", "")).strip()
    if trained_base and Path(trained_base).name.casefold() not in {base.name.casefold(), base.stem.casefold()}:
        raise ValueError("该 LoRA 的训练底模与本机 Anima Base v1.0 不同。")
    layers = _base_layers(base)
    modules = {}
    for name, spec in tensors.items():
        if "." not in name:
            raise ValueError(f"不支持的 LoRA 权重：{name}")
        prefix, suffix = name.split(".", 1)
        if not prefix.startswith("lora_unet_"):
            raise ValueError("续训器仅支持主模型 LoRA，不支持附带文本编码器或其他网络的权重。")
        if suffix not in {"lora_down.weight", "lora_up.weight", "alpha"}:
            raise ValueError(f"不支持的 LoRA 模块权重：{name}")
        if spec["dtype"] not in _FLOAT_DTYPES:
            raise ValueError("续训需要浮点 LoRA 权重。")
        modules.setdefault(prefix, {})[suffix] = spec
    ranks, alphas = set(), set()
    for prefix, parts in modules.items():
        if set(parts) != {"lora_down.weight", "lora_up.weight", "alpha"}:
            raise ValueError(f"LoRA 模块缺少 down/up/alpha：{prefix}")
        if prefix not in layers:
            raise ValueError(f"LoRA 模块与 Anima Base 不匹配：{prefix}")
        down, up = parts["lora_down.weight"]["shape"], parts["lora_up.weight"]["shape"]
        if len(down) != 2 or len(up) != 2 or not 1 <= down[0] <= 2048 or up[1] != down[0]:
            raise ValueError(f"LoRA 秩或矩阵尺寸无效：{prefix}")
        if (up[0], down[1]) != layers[prefix]:
            raise ValueError(f"LoRA 矩阵与底模尺寸不匹配：{prefix}")
        alpha = _scalar(path, offset, parts["alpha"])
        ranks.add(down[0])
        alphas.add(alpha if alpha else float(down[0]))
    if not modules:
        raise ValueError("没有可用于续训的 LoRA 模块。")
    stat = path.stat()
    result = {"compatible": True, "name": path.name, "path": str(path), "rank": next(iter(ranks)) if len(ranks) == 1 else None,
              "ranks": sorted(ranks), "alpha": next(iter(alphas)) if len(alphas) == 1 else None,
              "alphas": sorted(alphas), "modules": len(modules), "base_model": BASE_MODEL_PATH.name,
              "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "error": ""}
    result.update(_hints(path, metadata))
    return result


def resolve_lora(name, directory=None):
    root = Path(directory) if directory is not None else LORA_DIR
    root = root.resolve(strict=True)
    if not isinstance(name, str) or not name.strip() or "\x00" in name:
        raise ValueError("请选择续训来源 LoRA。")
    relative = Path(name)
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise ValueError("LoRA 必须来自本机模型列表。")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or path.suffix.casefold() != ".safetensors":
        raise ValueError("LoRA 路径无效或超出模型目录。")
    return path


def list_loras(directory=None):
    root = Path(directory) if directory is not None else LORA_DIR
    if not root.is_dir():
        return []
    root = root.resolve()
    results = []
    for path in root.rglob("*.safetensors"):
        name = path.relative_to(root).as_posix()
        try:
            resolved = resolve_lora(name, root)
            result = inspect_lora(resolved)
            result["name"] = name
        except (OSError, ValueError, RuntimeError) as error:
            result = {"name": name, "path": str(path), "compatible": False, "error": str(error)}
        results.append(result)
    return sorted(results, key=lambda item: item["name"].casefold())
