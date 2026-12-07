"""Shared, filesystem-safe names for training-workbench workflow exports."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import unicodedata


CST = timezone(timedelta(hours=8))
SOURCE_ROOT = Path(__file__).resolve().parent.parent / "source"
MAX_METADATA_BYTES = 64 * 1024
MAX_COMPONENT_UNITS = 60
_JOB_TIME = re.compile(r"^([0-9]{8}_[0-9]{6})(?:_|$)")
_INVALID = set('<>:"/\\|?*')


def _path(value):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        return None
    try:
        return Path(value).resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def _valid_author(value):
    return isinstance(value, str) and bool(value.strip())


def _metadata_author(directory):
    path = directory / "_metadata" / "artist.json"
    try:
        if not path.resolve().is_relative_to(directory.resolve()):
            return None
        with path.open("rb") as handle:
            raw = handle.read(MAX_METADATA_BYTES + 1)
        if len(raw) > MAX_METADATA_BYTES:
            return None
        value = json.loads(raw.decode("utf-8-sig"))
        name = value.get("name") if isinstance(value, dict) else None
        return name if _valid_author(name) else None
    except (OSError, UnicodeError, ValueError, RuntimeError):
        return None


def resolve_dataset_author(dataset, author_overrides=None):
    """Return (raw author name, source); never inspect images or caption files.

    Explicit, verified mappings take precedence. Downloaded source directories
    have a bounded ancestor search; other datasets inspect at most two parents.
    """
    directory = _path(dataset)
    if directory is None:
        return "未知作者", "unknown"
    if isinstance(author_overrides, Mapping):
        matches = []
        for source, name in author_overrides.items():
            if not isinstance(source, (str, Path)) or not Path(source).is_absolute() or not _valid_author(name):
                continue
            prefix = _path(source)
            if prefix is not None and directory.is_relative_to(prefix):
                matches.append((len(prefix.parts), name))
        if matches:
            return max(matches, key=lambda item: item[0])[1], "override"
    source_root = SOURCE_ROOT.resolve()
    in_sources = directory.is_relative_to(source_root)
    candidate = directory
    for _ in range(6 if in_sources else 3):
        # A shared source root (or filesystem root) is not an artist directory.
        if candidate == candidate.parent or (in_sources and candidate == source_root):
            break
        name = _metadata_author(candidate)
        if name is not None:
            return name, "metadata"
        candidate = candidate.parent
    if in_sources and directory != source_root:
        rel_parts = directory.relative_to(source_root).parts
        if rel_parts:
            return rel_parts[0], "folder"
    return directory.name or "未知作者", "folder"


def _utf16_units(value):
    return len(value.encode("utf-16-le")) // 2


def _prefix_units(value, limit):
    result, units = [], 0
    for char in value:
        size = 2 if ord(char) > 0xFFFF else 1
        if units + size > limit:
            break
        result.append(char)
        units += size
    return "".join(result)


def filename_component(value, fallback="未知", max_units=MAX_COMPONENT_UNITS):
    """Preserve normal Chinese/Unicode names; truncate with an identity hash."""
    value = str(value)
    cleaned = "".join("_" if char in _INVALID or unicodedata.category(char) in {"Cc", "Cf", "Cs"}
                      else char for char in unicodedata.normalize("NFC", value))
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .") or fallback
    if re.fullmatch(r"(?:CON|PRN|AUX|NUL|CLOCK\$|COM[1-9¹²³]|LPT[1-9¹²³])(?:\..*)?", cleaned, flags=re.I):
        cleaned = "_" + cleaned
    if _utf16_units(cleaned) > max_units:
        suffix = "~" + hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:8]
        cleaned = _prefix_units(cleaned, max_units - len(suffix)).rstrip(" .") + suffix
    return cleaned


def _training_time(request, trained_at):
    candidates = [request.get("job_id")]
    if isinstance(request.get("job_dir"), (str, Path)):
        candidates.append(Path(request["job_dir"]).name)
    for value in candidates:
        match = _JOB_TIME.match(value) if isinstance(value, str) else None
        if match:
            try:
                datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")
                return match.group(1)
            except ValueError:
                pass
    if trained_at is None:
        instant = datetime.now(CST)
    else:
        try:
            instant = trained_at if isinstance(trained_at, datetime) else datetime.fromisoformat(trained_at)
            instant = instant.replace(tzinfo=CST) if instant.tzinfo is None else instant.astimezone(CST)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("训练时间格式无效。") from error
    return f"{instant.year:04d}{instant.month:02d}{instant.day:02d}_{instant.hour:02d}{instant.minute:02d}{instant.second:02d}"


def build_workflow_identity(request, *, trained_at=None, author_overrides=None):
    if not isinstance(request, Mapping):
        raise ValueError("训练命名信息必须为对象。")
    trigger = request.get("trigger")
    if not isinstance(trigger, str) or not trigger.strip():
        raise ValueError("工作流命名缺少触发词。")
    author, source = resolve_dataset_author(request.get("dataset"), author_overrides)
    training_time = _training_time(request, trained_at)
    author_component = filename_component(author, "未知作者")
    trigger_component = filename_component(trigger, "触发词")
    stem = f"{training_time}-{author_component}-{trigger_component}"
    return {"training_time": training_time, "author": author, "trigger": trigger,
            "workflow_name": stem + ".json", "model_name": stem + ".safetensors",
            "author_source": source}
