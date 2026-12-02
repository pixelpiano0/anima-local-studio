"""Unicode-safe, deterministic filenames for Pixiv downloads and historical migration."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import hashlib
from pathlib import Path
import re
import unicodedata

NAMING_VERSION = "pixiv-date-author-tags-v2"
AUTHOR_TAG_SEPARATOR = "__"
TAG_ID_SEPARATOR = "__"
CST = timezone(timedelta(hours=8))
MAX_PATH_UNITS = 240  # Leaves room for the downloader's .<12-char-job-id>.part suffix.
_INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')


def utf16_units(value):
    return len(str(value).encode("utf-16-le", errors="replace")) // 2


def _prefix_units(value, limit):
    output, used = [], 0
    for char in value:
        size = 2 if ord(char) > 0xFFFF else 1
        if used + size > limit:
            break
        output.append(char)
        used += size
    return "".join(output)


def filename_component(value, fallback="未知", max_units=60):
    original = str(value or "")
    value = unicodedata.normalize("NFC", original)
    value = "".join("_" if unicodedata.category(char) in {"Cc", "Cf", "Cs"} else char for char in value)
    value = _INVALID.sub("_", value)
    value = re.sub(r"\s+", " ", value).strip(" ._") or fallback
    if re.fullmatch(r"(?:CON|PRN|AUX|NUL|CLOCK\$|COM[1-9¹²³]|LPT[1-9¹²³])(?:\..*)?", value, re.I):
        value = "_" + value
    if utf16_units(value) > max_units:
        if max_units < 10:
            raise ValueError("文件夹路径过长，无法保留可辨认的图片名称。")
        suffix = "~" + hashlib.sha256(original.encode("utf-8", errors="replace")).hexdigest()[:8]
        value = _prefix_units(value, max_units - len(suffix)).rstrip(" ._") + suffix
    return value


def _serialized_component(value, fallback, max_units):
    # Double underscores belong only to field boundaries. Full original author
    # and webpage tags remain in metadata; a display component uses single '_'.
    return re.sub(r"_{2,}", "_", filename_component(value, fallback, max_units))


def _instant(value):
    if isinstance(value, datetime):
        instant = value
    elif isinstance(value, date):
        return value
    elif isinstance(value, str) and value.strip():
        value = value.strip()
        if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            return date.fromisoformat(value)
        instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
    elif value is None or value == "":
        return None
    else:
        raise ValueError("图片日期格式无效。")
    return instant.replace(tzinfo=CST) if instant.tzinfo is None else instant.astimezone(CST)


def normalize_tags(tags):
    """Preserve the webpage's raw tag order and spelling, with exact duplicates removed."""
    if tags is None:
        return []
    if isinstance(tags, str):
        tags = [tags]
    if not isinstance(tags, (list, tuple)):
        raise ValueError("图片词条必须为列表。")
    result, seen = [], set()
    for tag in tags:
        if not isinstance(tag, str) or not tag.strip():
            continue
        tag = tag.strip()
        if tag not in seen:
            seen.add(tag)
            result.append(tag)
    return result


def build_image_filename(downloaded_at, published_at, author, tags, work_id, page_index,
                         extension, folder=None):
    """Return date-hour / publication-date / author / tags + stable work/page identity.

    Dates use Asia/Shanghai. Missing historical dates are explicit, never invented.
    Full original tags belong in metadata; the filename may abbreviate them with a hash.
    """
    work_id = str(work_id)
    if not re.fullmatch(r"[1-9][0-9]{0,14}", work_id):
        raise ValueError("Pixiv 作品编号无效。")
    if type(page_index) is not int or not 0 <= page_index <= 999999:
        raise ValueError("Pixiv 图片页码无效。")
    if not isinstance(extension, str) or extension.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif"}:
        raise ValueError("图片扩展名无效。")
    extension = extension.lower()
    downloaded, published = _instant(downloaded_at), _instant(published_at)
    if isinstance(downloaded, datetime):
        download_part = downloaded.strftime("%Y%m%d_%H时")
    elif isinstance(downloaded, date):
        download_part = downloaded.strftime("%Y%m%d_未知时")
    else:
        download_part = "爬取时间未知"
    published_part = published.strftime("%Y%m%d") if published is not None else "发布日期未知"
    fixed_start = download_part + "-" + published_part + "-"
    suffix = TAG_ID_SEPARATOR + "pixiv_" + work_id + "_p" + str(page_index) + extension
    available = 240
    if folder is not None:
        available = min(available, MAX_PATH_UNITS - utf16_units(str(Path(folder).resolve())) - 1)
    fixed_units = utf16_units(fixed_start + AUTHOR_TAG_SEPARATOR + suffix)
    author_budget = min(40, available - fixed_units - 12)
    if author_budget < 10:
        raise ValueError("文件夹路径过长，无法安全保存带日期和作品编号的名称。")
    author_part = _serialized_component(author, "未知作者", author_budget)
    tag_budget = available - fixed_units - utf16_units(author_part)
    tag_part = _serialized_component("_".join(normalize_tags(tags)), "无词条", tag_budget)
    filename = fixed_start + author_part + AUTHOR_TAG_SEPARATOR + tag_part + suffix
    if utf16_units(filename) > available:
        raise ValueError("图片名称超出 Windows 路径长度预算。")
    return filename
