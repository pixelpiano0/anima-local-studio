"""Read filename/Pixiv tag hints without changing sources.

Hints are untrusted candidates for visual verification, never a caption on their own.
The filename serializer is lossy; matching metadata is authoritative when present.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import unicodedata


VERSION = "filename-tags-v1"
MAX_METADATA_BYTES = 512 * 1024
MAX_ANCESTORS = 8
MAX_TAGS = 32
MAX_TAG_LENGTH = 120
MAX_TOTAL_TAG_CHARACTERS = 2048
PIXIV_SOURCE_ROOT = Path(__file__).resolve().parent.parent / "source"
MAX_SOURCE_DIRECTORIES = 8192
MAX_SOURCE_ENTRIES = 200000
_SOURCE_DIRECTORY_CACHE = {}
_IDENTITY = re.compile(r"(?:^|-|__)pixiv_([1-9][0-9]{0,14})_p([0-9]{1,6})$", re.I)
_RAW_IDENTITY = re.compile(r"^([1-9][0-9]{0,14})_p([0-9]{1,6})$", re.I)
_PREFIX = re.compile(r"^(?:[0-9]{8}_(?:[0-9]{2}|未知)时|爬取时间未知)-(?:[0-9]{8}|发布日期未知)-(.+)$")
_TRUNCATED = re.compile(r"~[0-9a-f]{8}$", re.I)
_NOISE = {
    "r18", "r-18", "r18g", "r-18g", "r 18", "r 18g", "18+", "adult only",
    "ai", "ai generated", "ai-generated", "aigenerated", "ai art", "aiart",
    "ai生成", "ai 生成", "ai生成作品", "ai绘画", "ai繪畫", "aiイラスト", "ai絵",
    "pixiv", "pixiv illustration", "pixivision", "无词条", "無詞條", "暂无标签",
}
_INSTRUCTION = re.compile(
    r"ignore\s+(?:(?:all|any|the)\s+)?(?:previous|prior|above|system)|"
    r"(?:system|developer|assistant)\s*(?:prompt|instructions?|message|:)|"
    r"(?:follow|obey|override)\s+(?:these|the|my|all)\s+instructions?|"
    r"(?:忽略|无视|無視|覆盖|覆蓋).{0,10}(?:指令|提示|规则|規則)|"
    r"(?:系统|系統|开发者|開發者)\s*(?:提示词|提示詞|指令|消息)|"
    r"<\|(?:im_|system|assistant)|\[/?(?:INST|SYS)\]|###\s*(?:instruction|system)",
    re.I,
)

# Small, explicit translations only. Unknown names/languages remain raw VLM hints.
_ALIASES = {
    # Hair & eyes
    "长发": "long hair", "長髮": "long hair", "長髪": "long hair", "ロングヘア": "long hair", "ロングヘアー": "long hair",
    "短发": "short hair", "短髮": "short hair", "短髪": "short hair", "ショートヘア": "short hair", "ショートカット": "short hair",
    "黑发": "black hair", "黑髮": "black hair", "黒髪": "black hair",
    "白发": "white hair", "白髮": "white hair", "白髪": "white hair",
    "银发": "silver hair", "銀髮": "silver hair", "銀髪": "silver hair",
    "金发": "blonde hair", "金髮": "blonde hair", "金髪": "blonde hair",
    "茶发": "brown hair", "棕发": "brown hair", "茶髪": "brown hair",
    "蓝发": "blue hair", "藍髮": "blue hair", "青髪": "blue hair",
    "红发": "red hair", "紅髮": "red hair", "赤髪": "red hair",
    "粉发": "pink hair", "ピンク髪": "pink hair",
    "紫发": "purple hair", "紫髪": "purple hair",
    "绿发": "green hair", "緑髪": "green hair",
    "马尾": "ponytail", "馬尾": "ponytail", "ポニーテール": "ponytail", "ポニテ": "ponytail",
    "双马尾": "twintails", "雙馬尾": "twintails", "ツインテール": "twintails", "ツインテ": "twintails",
    "侧马尾": "side ponytail", "サイドテール": "side ponytail",
    "呆毛": "ahoge", "アホ毛": "ahoge",
    "麻花辫": "braid", "三つ編み": "braid", "おさげ": "braided hair",
    "丸子头": "hair bun", "お団子": "hair bun", "お団子ヘア": "hair bun",
    "姬发式": "hime cut", "姫カット": "hime cut",
    "齐刘海": "blunt bangs", "ぱっつん": "blunt bangs", "パッツン": "blunt bangs",
    "蓝眼": "blue eyes", "蓝瞳": "blue eyes", "藍瞳": "blue eyes", "青い瞳": "blue eyes", "青眼": "blue eyes", "青目": "blue eyes",
    "红眼": "red eyes", "红瞳": "red eyes", "紅瞳": "red eyes", "赤い瞳": "red eyes", "赤眼": "red eyes", "赤目": "red eyes",
    "金瞳": "yellow eyes", "金色瞳": "yellow eyes", "金目": "yellow eyes",
    "紫瞳": "purple eyes", "紫目": "purple eyes",
    "绿瞳": "green eyes", "緑瞳": "green eyes", "緑目": "green eyes",
    "异色瞳": "heterochromia", "オッドアイ": "heterochromia",
    "半睁眼": "half-closed eyes", "ジト目": "half-closed eyes",
    # Expressions & anatomy
    "微笑": "smile", "笑顔": "smile", "笑容": "smile", "微笑み": "smile",
    "脸红": "blush", "红晕": "blush", "紅暈": "blush", "赤面": "blush",
    "羞耻": "embarrassed", "羞恥": "embarrassed",
    "眼泪": "tears", "哭泣": "tears", "涙": "tears", "泣き顔": "crying",
    "睡颜": "sleeping", "寝顔": "sleeping", "うたた寝": "sleeping",
    "眨眼": "wink", "ウィンク": "wink",
    "吐舌": "tongue out", "ベロ出し": "tongue out", "舌出し": "tongue out",
    "阿黑颜": "ahegao", "アヘ顔": "ahegao",
    "虎牙": "fang", "八重歯": "fang",
    "汗": "sweat", "流汗": "sweat",
    "巨乳": "large breasts", "爆乳": "huge breasts", "おっぱい": "large breasts", "でかぱい": "large breasts", "大胸": "large breasts",
    "贫乳": "small breasts", "貧乳": "small breasts", "ちっぱい": "small breasts", "平胸": "flat chest",
    "乳沟": "cleavage", "谷間": "cleavage",
    "侧乳": "sideboob", "横乳": "sideboob",
    "南半球": "underboob", "下乳": "underboob",
    "腋": "armpits", "腋下": "armpits", "脇": "armpits",
    "肚脐": "navel", "臍": "navel", "へそ": "navel",
    "大腿": "thighs", "太もも": "thighs",
    "裸足": "barefoot", "生足": "barefoot", "赤脚": "barefoot", "光脚": "barefoot",
    # Ears, tails, wings & accessories
    "猫耳": "cat ears", "ネコ耳": "cat ears", "猫耳娘": "cat ears",
    "兽耳": "animal ears", "獣耳": "animal ears", "ケモミミ": "animal ears",
    "兔耳": "rabbit ears", "ウサ耳": "rabbit ears", "うさ耳": "rabbit ears",
    "狐耳": "fox ears", "きつね耳": "fox ears", "キツネ耳": "fox ears",
    "狗耳": "dog ears", "いぬ耳": "dog ears", "犬耳": "dog ears",
    "尾巴": "tail", "尻尾": "tail",
    "翅膀": "wings", "翼": "wings",
    "光环": "halo", "天使の輪": "halo", "ヘイロー": "halo",
    "眼镜": "glasses", "眼鏡": "glasses", "メガネ": "glasses",
    "项圈": "choker", "チョーカー": "choker",
    "蝴蝶结": "bow", "リボン": "ribbon", "帽子": "hat",
    # Clothing, swimwear, lingerie & legwear
    "泳装": "swimsuit", "泳衣": "swimsuit", "水着": "swimsuit",
    "死库水": "school swimsuit", "スク水": "school swimsuit",
    "比基尼": "bikini", "ビキニ": "bikini",
    "校服": "school uniform", "制服": "school uniform",
    "水手服": "sailor uniform", "セーラー服": "sailor uniform",
    "女仆": "maid", "女仆装": "maid", "メイド": "maid", "メイド服": "maid",
    "兔女郎": "bunny girl", "バニー": "bunny girl", "バニーガール": "bunny girl",
    "和服": "kimono", "着物": "kimono", "浴衣": "yukata",
    "内衣": "underwear", "下着": "underwear", "ランジェリー": "lingerie",
    "内裤": "panties", "パンツ": "panties", "パンティ": "panties",
    "胸罩": "bra", "ブラ": "bra", "ブラジャー": "bra",
    "黑丝": "black stockings", "黒スト": "black stockings", "黒タイツ": "black tights",
    "白丝": "white stockings", "白スト": "white stockings", "白タイツ": "white tights",
    "过膝袜": "thighhighs", "ニーソ": "thighhighs", "ニーハイ": "thighhighs",
    "丝袜": "pantyhose", "タイツ": "tights", "ストッキング": "stockings",
    "吊带袜": "garter belt", "ガーターベルト": "garter belt",
    "卫衣": "hoodie", "パーカー": "hoodie", "兜帽": "hood", "フード": "hood",
    "连衣裙": "dress", "ドレス": "dress", "ワンピース": "dress",
    "裙子": "skirt", "スカート": "skirt", "超短裙": "miniskirt", "ミニスカ": "miniskirt", "ミニスカート": "miniskirt",
    "手套": "gloves", "手袋": "gloves",
    # Viewpoint, pose & setting
    "侧脸": "profile", "側臉": "profile", "横顔": "profile", "侧颜": "side view",
    "背面": "from behind", "背影": "from behind", "后视": "from behind", "後ろ姿": "from behind",
    "回眸": "looking back", "回头": "looking back", "見返り": "looking back",
    "俯视": "from above", "俯瞰": "from above",
    "仰视": "low angle", "ローアングル": "low angle", "煽り": "from below",
    "自拍": "selfie", "自撮り": "selfie",
    "逆光": "backlighting",
    "站姿": "standing", "立ち絵": "standing",
    "坐姿": "sitting", "座り": "sitting",
    "蹲姿": "crouching", "しゃがみ": "crouching",
    "室内": "indoors", "室內": "indoors", "屋内": "indoors",
    "室外": "outdoors", "户外": "outdoors", "戶外": "outdoors", "屋外": "outdoors",
    "蓝天": "blue sky", "青空": "blue sky",
    "雨": "rain", "雪": "snow",
    "樱花": "cherry blossoms", "桜": "cherry blossoms",
    "夜景": "night", "夕阳": "sunset", "黄昏": "sunset", "夕焼け": "sunset",
    "海滩": "beach", "沙滩": "beach", "海辺": "beach",
    "床": "bed", "ベッド": "bed",
}

_TAGGER_SYNONYMS = {
    "black stockings": ("black thighhighs", "black pantyhose"),
    "black tights": ("black pantyhose", "black thighhighs"),
    "white stockings": ("white thighhighs", "white pantyhose"),
    "white tights": ("white pantyhose", "white thighhighs"),
    "stockings": ("thighhighs", "pantyhose"),
    "tights": ("pantyhose", "thighhighs"),
    "small breasts": ("flat chest",),
    "flat chest": ("small breasts",),
    "huge breasts": ("large breasts",),
    "sleeping": ("closed eyes",),
    "bunny girl": ("rabbit ears",),
    "sailor uniform": ("sailor collar", "school uniform"),
    "low angle": ("from below",),
    "side view": ("profile",),
    "profile": ("side view",),
}


def normalize_tag_key(value):
    value = unicodedata.normalize("NFKC", str(value or "")).casefold().strip()
    return " ".join(value.replace("_", " ").split())


def dedupe_tags(values):
    result, seen = [], set()
    for value in values:
        if not isinstance(value, str):
            continue
        key = normalize_tag_key(value)
        if key and key not in seen:
            seen.add(key)
            result.append(value.strip())
    return result


def _safe_tags(values, author=""):
    if not isinstance(values, (list, tuple)):
        return []
    result = []
    author_key = normalize_tag_key(author)
    for value in values[:MAX_TAGS * 3]:
        if not isinstance(value, str):
            continue
        if any(unicodedata.category(char) in {"Cc", "Cf", "Cs"} for char in value):
            continue
        value = value.strip().lstrip("#＃").strip()
        key = normalize_tag_key(value)
        if not value or len(value) > MAX_TAG_LENGTH or len(value.split()) > 24:
            continue
        if key in _NOISE or (author_key and key == author_key):
            continue
        if _INSTRUCTION.search(value) or "\x00" in value:
            continue
        if re.fullmatch(r"(?:pixiv[ _-]?)?[0-9]+(?:[ _-]?p[0-9]+)?", key, re.I):
            continue
        if re.fullmatch(r"[0-9]{4}[-/.][0-9]{1,2}[-/.][0-9]{1,2}", key):
            continue
        if re.fullmatch(r"[0-9]+\s*(?:users入り|users|ブックマーク|收藏|收藏数|收藏數|赞|讚)", key, re.I):
            continue
        if _TRUNCATED.search(value):
            continue
        result.append(value)
    limited, used = [], 0
    for value in dedupe_tags(result):
        if len(limited) >= MAX_TAGS or used + len(value) > MAX_TOTAL_TAG_CHARACTERS:
            break
        limited.append(value)
        used += len(value)
    return limited


def lookup_known_visual_tag(value):
    key = normalize_tag_key(value)
    return _ALIASES.get(key)


def candidate_tagger_keys(candidates):
    """WD-compatible comparison keys, still requiring a visual probability gate."""
    keys = set()
    for value in _safe_tags(list(candidates or [])):
        key = normalize_tag_key(value)
        key = _ALIASES.get(key, key)
        if key.isascii():
            keys.add(key)
            for alt in _TAGGER_SYNONYMS.get(key, ()):
                keys.add(alt)
    return keys


def merge_verified_tags(visual_tags, candidates):
    """Return de-duplicated visual tags; hints alone never create visual evidence."""
    # Caller may separately lower its visual score threshold for matching keys.
    # This helper deliberately cannot infer an absent tag from a filename.
    return dedupe_tags(visual_tags)


@lru_cache(maxsize=512)
def _read_metadata_cached(path, mtime_ns, size):
    del mtime_ns, size  # They are part of the cache key, not trusted content.
    with Path(path).open("rb") as stream:
        data = stream.read(MAX_METADATA_BYTES + 1)
    if len(data) > MAX_METADATA_BYTES:
        raise ValueError("metadata exceeds size limit")
    value = json.loads(data.decode("utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("metadata must be an object")
    return value, hashlib.sha256(data).hexdigest()


def _matches_metadata(metadata, ancestor, image, work_id, page_index):
    if str(metadata.get("work_id", "")) != work_id:
        return False
    if str(metadata.get("page_index", "")) != str(page_index):
        return False
    file_name = metadata.get("file")
    if not isinstance(file_name, str) or not file_name:
        return False
    windows = PureWindowsPath(file_name)
    if windows.is_absolute() or windows.drive or Path(file_name).is_absolute():
        return False
    target = (ancestor / Path(file_name.replace("\\", os.sep))).resolve()
    try:
        target.relative_to(ancestor.resolve())
    except ValueError:
        return False
    return target == image


def _is_link(path):
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def _source_metadata_directories(root):
    """Cache directory discovery, invalidated when any visited directory changes.

    Only sidecars with the requested work/page are opened later. New artists or
    nested folders change a tracked parent stamp, so misses are not time cached.
    """
    if any(_is_link(path) for path in (root, *root.parents)):
        raise ValueError("source root link is not followed")
    root = root.resolve()
    key = str(root)
    cached = _SOURCE_DIRECTORY_CACHE.get(key)
    if cached:
        try:
            if all(Path(path).stat().st_mtime_ns == stamp for path, stamp in cached[0]):
                return cached[1]
        except OSError:
            pass
    if not root.is_dir():
        return []
    stamps, directories, entries = [], [], 0
    for current, children, files in os.walk(root, followlinks=False):
        directory = Path(current)
        entries += len(children) + len(files)
        if len(stamps) >= MAX_SOURCE_DIRECTORIES or entries > MAX_SOURCE_ENTRIES:
            raise ValueError("source metadata scan exceeds size limit")
        directory.resolve().relative_to(root)
        stamps.append((str(directory), directory.stat().st_mtime_ns))
        children[:] = sorted(child for child in children if not _is_link(directory / child))
        if directory.name == "_metadata":
            directories.append(directory)
            children[:] = []
    _SOURCE_DIRECTORY_CACHE.clear()
    _SOURCE_DIRECTORY_CACHE[key] = (stamps, directories)
    return directories


def _verified_copy_metadata(image, work_id, page_index):
    """Recover copied-image provenance only from a full byte-for-byte match.

    A numeric filename is merely a lookup key, never evidence of provenance.
    No image decode, network request, or source write is performed.
    """
    candidates, warnings = [], []
    try:
        if not image.is_file():
            return None, warnings
        stat = image.stat()
        root = PIXIV_SOURCE_ROOT.resolve()
        for directory in _source_metadata_directories(PIXIV_SOURCE_ROOT):
            if _is_link(directory):
                continue
            path = directory / f"pixiv_{work_id}_p{page_index}.json"
            if _is_link(path) or not path.is_file():
                continue
            path.resolve().relative_to(root)
            meta_stat = path.stat()
            if meta_stat.st_size > MAX_METADATA_BYTES:
                continue
            metadata, digest = _read_metadata_cached(str(path), meta_stat.st_mtime_ns, meta_stat.st_size)
            # Validate the recorded relative path as well as the identity/hash.
            relative = metadata.get("file")
            if not isinstance(relative, str) or not relative:
                continue
            target = (directory.parent / Path(relative.replace("\\", os.sep))).resolve()
            if not _matches_metadata(metadata, directory.parent, target, work_id, page_index):
                continue
            if not isinstance(metadata.get("bytes"), int) or metadata["bytes"] != stat.st_size:
                continue
            expected = metadata.get("sha256", "")
            if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
                continue
            if not isinstance(metadata.get("tags"), list):
                continue
            candidates.append((path, metadata, digest, expected.lower()))
        if not candidates:
            return None, warnings
        with image.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        after = image.stat()
        if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            return None, ["复制图片在来源校验期间发生变化，已跳过来源关联"]
        matched = [row for row in candidates if row[3] == actual]
        if not matched:
            return None, ["发现同编号来源记录，但图片 SHA256 不同，未借用其词条"]
        signatures = {json.dumps([row[1].get("artist_id"), row[1].get("artist_name"), row[1]["tags"]],
                                 ensure_ascii=False, sort_keys=True) for row in matched}
        if len(signatures) != 1:
            return None, ["相同图片存在不同作者或词条记录，已跳过不明确的来源关联"]
        path, metadata, digest, _expected = sorted(matched, key=lambda row: str(row[0]))[0]
        tags = _safe_tags(metadata["tags"], metadata.get("artist_name", ""))
        return (tags, path, digest, actual), warnings
    except (OSError, ValueError, TypeError, UnicodeError) as exc:
        return None, ["复制图片来源校验不可用：" + str(exc)]


def _filename_fallback(stem):
    identity = _IDENTITY.search(stem)
    if not identity:
        # An explicit list is permitted for manually named images; plain names
        # such as holiday_photo are not interpreted as tags.
        explicit = re.search(r"(?:^|\s)(?:tags|标签|標籤)\s*[=:：]\s*\[([^\[\]]+)\]$", stem, re.I)
        if explicit:
            return re.split(r"[,，;；|]+", explicit.group(1)), []
        return [], []
    body = stem[:identity.start()]
    prefix = _PREFIX.fullmatch(body)
    if not prefix:
        return [], []
    middle = prefix.group(1)
    if "__" in middle:
        # v2 reserves exactly one double underscore for the author/tag boundary.
        # '-' inside an author or a webpage tag is now harmless.
        if middle.count("__") != 1 or re.search(r"_{3,}", middle):
            return [], ["文件名作者与标签边界不明确，已跳过文件名候选"]
        author, blob = middle.split("__", 1)
    else:
        # Keep old v1 filenames readable when their single-hyphen boundary is
        # unambiguous. Metadata remains authoritative for all naming versions.
        if middle.count("-") != 1:
            return [], ["文件名作者与标签边界不明确，已跳过文件名候选"]
        author, blob = middle.split("-", 1)
    if not author.strip():
        return [], ["文件名缺少作者字段，已跳过文件名候选"]
    warnings = []
    if _TRUNCATED.search(blob):
        blob = _TRUNCATED.sub("", blob)
        blob = blob.rsplit("_", 1)[0] if "_" in blob else ""
        warnings.append("文件名标签曾截断，已跳过最后一个不完整片段")
    tags = re.split(r"[_，,;；|]+", blob)
    return _safe_tags(tags, author), warnings


def extract_filename_tags(path):
    image = Path(path).resolve()
    warnings = []
    identity = _IDENTITY.search(image.stem)
    if identity:
        work_id, page = identity.group(1), int(identity.group(2))
        ancestor = image.parent
        for _index in range(MAX_ANCESTORS):
            metadata_directory = ancestor / "_metadata"
            metadata_path = metadata_directory / f"pixiv_{work_id}_p{page}.json"
            try:
                if metadata_directory.is_symlink() or metadata_path.is_symlink():
                    raise ValueError("metadata link is not followed")
                if metadata_path.is_file():
                    stat = metadata_path.stat()
                    if stat.st_size > MAX_METADATA_BYTES:
                        raise ValueError("metadata exceeds size limit")
                    metadata, digest = _read_metadata_cached(str(metadata_path), stat.st_mtime_ns, stat.st_size)
                    if _matches_metadata(metadata, ancestor, image, work_id, page):
                        if not isinstance(metadata.get("tags"), list):
                            raise ValueError("metadata tags must be a list")
                        tags = _safe_tags(metadata["tags"], metadata.get("artist_name", ""))
                        return _result(tags, "pixiv_metadata", str(metadata_path), image.name, warnings, digest)
                    warnings.append("同编号元数据与当前图片路径不匹配，已忽略")
            except (OSError, ValueError, TypeError, UnicodeError) as exc:
                warnings.append("图片标签元数据不可用：" + str(exc))
            if ancestor.parent == ancestor:
                break
            ancestor = ancestor.parent
    copy_identity = identity or _RAW_IDENTITY.fullmatch(image.stem)
    if copy_identity:
        copied, extra = _verified_copy_metadata(image, copy_identity.group(1), int(copy_identity.group(2)))
        warnings.extend(extra)
        if copied:
            tags, metadata_path, digest, actual = copied
            return _result(tags, "pixiv_metadata", str(metadata_path), image.name, warnings, digest,
                           image_sha256=actual)
    tags, extra = _filename_fallback(image.stem)
    warnings.extend(extra)
    tags = _safe_tags(tags)
    return _result(tags, "filename" if tags else "none", str(image) if tags else "", image.name, warnings)


def build_filename_tag_context(path, enabled=True):
    """Capture bounded candidates once; disabled mode never touches the path."""
    if enabled is not True:
        return {"enabled": False, "tags": [], "source": "disabled", "source_path": "",
                "fingerprint": "filename-tags-disabled-v1", "version": VERSION, "warnings": []}
    result = extract_filename_tags(path)
    result["enabled"] = True
    return result


def _result(tags, source, source_path, filename, warnings, metadata_digest="", image_sha256=""):
    payload = {"version": VERSION, "filename": filename, "source": source,
               "source_path": source_path, "tags": tags, "metadata_sha256": metadata_digest}
    if image_sha256:
        payload["image_sha256"] = image_sha256
    fingerprint = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    result = {"tags": tags, "source": source, "source_path": source_path,
              "fingerprint": fingerprint, "version": VERSION, "warnings": list(dict.fromkeys(warnings))[:8]}
    if image_sha256:
        result.update(verified_copy=True, image_sha256=image_sha256)
    return result
