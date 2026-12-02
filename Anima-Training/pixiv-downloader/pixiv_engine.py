"""Pixiv originals downloader with optional explicitly connected web session."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import re
import shutil
import threading
import time
import uuid
import urllib.request
from html.parser import HTMLParser
from datetime import datetime, timezone, timedelta
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit

import requests
from PIL import Image
from pixiv_naming import NAMING_VERSION, build_image_filename


class PixivError(RuntimeError):
    pass


class RateLimited(PixivError):
    pass


class Cancelled(PixivError):
    pass


class AuthenticationRequired(PixivError):
    expired = True


class _LoginPageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.capturing = False
        self.fragments = []
        self.legacy = None

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "script" and values.get("id") == "__NEXT_DATA__":
            self.capturing = True
        if tag == "meta" and values.get("name") == "global-data":
            self.legacy = values.get("content")

    def handle_data(self, data):
        if self.capturing:
            self.fragments.append(data)

    def handle_endtag(self, tag):
        if tag == "script":
            self.capturing = False


def login_identity(html):
    """Return an authenticated identity, None for explicit logout; reject unknown layouts."""
    parser = _LoginPageParser()
    parser.feed(html)
    try:
        if parser.fragments:
            props = json.loads("".join(parser.fragments))["props"]["pageProps"]
            flag = props.get("isLoggedIn")
            if flag is False:
                return None
            state = props.get("serverSerializedPreloadedState")
            state = json.loads(state) if isinstance(state, str) else state
            profile = (state.get("userData") or {}).get("self") if isinstance(state, dict) else None
            if flag is not True or not isinstance(profile, dict):
                raise ValueError("Unrecognized authenticated page")
            identifier = profile.get("userId") or profile.get("id") or (props.get("gaUserData") or {}).get("userId")
        elif parser.legacy:
            data = json.loads(parser.legacy)
            profile = data.get("userData")
            if profile is None:
                return None
            identifier = profile.get("id") or profile.get("userId")
        else:
            raise ValueError("Missing login state")
        if not re.fullmatch(r"[1-9][0-9]{0,14}", str(identifier)):
            raise ValueError("Missing account identifier")
        return {"id": str(identifier), "name": str(profile.get("name") or profile.get("userName") or "")}
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise PixivError("暂时无法确认 Pixiv 登录状态，请稍后重新检查授权。") from exc


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def batch_timestamp():
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")


def artist_id(value):
    value = str(value or "").strip()
    if re.fullmatch(r"[1-9][0-9]{0,14}", value):
        return value
    p = urlsplit(value)
    if p.scheme != "https" or p.hostname not in {"pixiv.net", "www.pixiv.net"}:
        raise ValueError("请输入 https://www.pixiv.net/users/数字ID 形式的艺术家主页，或直接输入用户ID。")
    if p.username or p.password or p.port not in (None, 443):
        raise ValueError("Pixiv 主页地址格式不正确。")
    match = re.fullmatch(r"/(?:[a-z]{2}/)?users/([1-9][0-9]{0,14})(?:/(?:artworks|illustrations|manga))?/?", p.path)
    if not match:
        raise ValueError("需要艺术家主页地址，不能使用单幅作品地址。")
    return match.group(1)


def safe_name(name):
    result = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]', "_", str(name)).strip().rstrip(". ")[:95].rstrip(". ")
    if not result or result in {".", ".."}:
        result = "Pixiv艺术家"
    if result.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{x}" for x in range(1, 10)), *(f"LPT{x}" for x in range(1, 10))}:
        result = "_" + result
    return result


def image_url(url, image_size=None):
    p = urlsplit(str(url))
    original = p.path.startswith("/img-original/")
    # Only the bounded thumbnail transformation returned by Pixiv's pages API is
    # accepted. Other CDN paths (avatars, arbitrary transformations) stay blocked.
    small = bool(re.match(r"^/c/540x540_70/img-master/img/", p.path))
    supported = original if image_size == "original" else small if image_size == "small" else original or small
    if (p.scheme != "https" or p.hostname not in {"i.pximg.net", "i-f.pximg.net"}
            or p.username or p.password or p.port not in (None, 443)
            or not supported or p.fragment or (p.query and not original)):
        raise PixivError("Pixiv 返回了不受支持的图片地址，已停止该文件下载。")
    extension = Path(p.path).suffix.lower()
    if extension not in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif"}:
        raise PixivError("暂不支持此图片格式：" + extension)
    return extension


def read_json(path, fallback=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return fallback


def atomic_json(path, data):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def ensure_child(path, root):
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()) or resolved == root.resolve():
        raise PixivError("保存路径超出了素材目录。")
    return path


class PixivClient:
    def __init__(self, cancel=None, interval=1.0, auth_cookie=None, auth_invalidate=None):
        self.cancel = cancel or threading.Event()
        self.interval = interval
        self.last_request = 0.0
        self.session = requests.Session()
        self.authenticated = bool(auth_cookie)
        self.auth_invalidate = auth_invalidate
        self.account = None
        self._auth_checked = False
        self._validating_auth = False
        if auth_cookie:
            if not isinstance(auth_cookie, str) or not re.fullmatch(r"[A-Za-z0-9_-]{10,4096}", auth_cookie):
                raise ValueError("登录会话格式无效，请重新连接 Pixiv。")
            self.session.cookies.set("PHPSESSID", auth_cookie, domain="www.pixiv.net", path="/", secure=True)
        # requests does not always pick up the Windows Internet Settings proxy;
        # urllib's discovery does. Keep this process-local and never print its values.
        self.session.proxies.update({key: value for key, value in urllib.request.getproxies().items()
                                     if key in {"http", "https"} and isinstance(value, str)})
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
            "Referer": "https://www.pixiv.net/",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.7",
        })

    def close(self):
        self.session.close()

    def check(self):
        if self.cancel.is_set():
            raise Cancelled("已停止；再次下载时会跳过已完成图片。")

    def pause(self, seconds):
        if self.cancel.wait(max(0, seconds)):
            self.check()

    def request(self, url, *, stream=False, method="GET"):
        p = urlsplit(url)
        allowed = {"www.pixiv.net"} if not stream else {"i.pximg.net", "i-f.pximg.net"}
        if p.scheme != "https" or p.hostname not in allowed or p.username or p.password or p.port not in (None, 443):
            raise PixivError("拒绝了不属于 Pixiv 的请求地址。")
        last_error = None
        for attempt in range(3):
            self.check()
            self.pause(self.interval - (time.monotonic() - self.last_request))
            self.last_request = time.monotonic()
            try:
                response = self.session.request(method, url, timeout=(10, 20), stream=stream, allow_redirects=False)
                if response.status_code == 429:
                    response.close()
                    raise RateLimited("Pixiv 暂时限制了请求频率（429）。本次任务已停止，请稍后重新下载。")
                if response.status_code in {401, 403}:
                    response.close()
                    if self.authenticated and not self._validating_auth and p.hostname == "www.pixiv.net" and p.path != "/":
                        self.validate_session()
                    raise PixivError("该内容当前无法访问，请检查账号权限或 Pixiv 的验证提示。")
                if 300 <= response.status_code < 400:
                    response.close()
                    if self.authenticated and not self._validating_auth and p.hostname == "www.pixiv.net" and p.path != "/":
                        self.validate_session()
                    raise PixivError("请求被重定向，可能需要登录；未继续跳转。")
                if method == "HEAD" and response.status_code in {405, 501}:
                    return response
                if response.status_code >= 500:
                    response.close()
                    raise requests.HTTPError("Pixiv 服务器暂时不可用")
                if response.status_code != 200:
                    code = response.status_code
                    response.close()
                    raise PixivError(f"Pixiv 返回 HTTP {code}。")
                return response
            except (requests.RequestException, OSError) as exc:
                last_error = exc
                if attempt < 2:
                    self.pause(2 ** (attempt + 1))
        # Do not put proxy URLs, tokens or environment values in visible errors.
        raise PixivError("网络请求失败，请检查网络或当前代理，再重新下载。") from last_error

    def json(self, path):
        response = self.request("https://www.pixiv.net/ajax/" + path)
        try:
            payload = response.json()
        except ValueError as exc:
            raise PixivError("Pixiv 返回了无法读取的数据，可能暂时要求登录。") from exc
        finally:
            response.close()
        if payload.get("error"):
            if self.authenticated and not self._validating_auth:
                self.validate_session()
            raise PixivError("Pixiv：" + str(payload.get("message") or "该内容不可公开访问。")[:220])
        if "body" not in payload:
            raise PixivError("Pixiv 返回的数据格式发生变化。")
        return payload["body"]

    def validate_session(self):
        if not self.authenticated:
            raise AuthenticationRequired("尚未连接 Pixiv 账号，请先完成登录授权。")
        self._validating_auth = True
        try:
            response = self.request("https://www.pixiv.net/")
            try:
                account = login_identity(response.text)
            finally:
                response.close()
            if account is None:
                self._auth_checked = False
                self.account = None
                if self.auth_invalidate:
                    self.auth_invalidate()
                raise AuthenticationRequired("Pixiv 登录授权已失效，请重新登录并连接，或退出授权后使用访客模式。")
            if not account["name"]:
                profile = self.json(f"user/{account['id']}?full=1&lang=zh")
                if not isinstance(profile, dict) or str(profile.get("userId")) != account["id"]:
                    raise PixivError("无法确认当前 Pixiv 账号，请重新检查授权。")
                account["name"] = str(profile.get("name") or "Pixiv 用户")
            self._auth_checked = True
            self.account = account
            return account
        finally:
            self._validating_auth = False

    def inspect(self, value):
        if self.authenticated and not self._auth_checked:
            self.validate_session()
        uid = artist_id(value)
        profile = self.json(f"user/{uid}?full=1&lang=zh")
        works = self.json(f"user/{uid}/profile/all?lang=zh")
        if not isinstance(profile, dict) or not profile.get("name") or str(profile.get("userId")) != uid:
            raise PixivError("无法确认此艺术家的公开资料。")
        def ids(key):
            items = works.get(key) or {}
            return sorted({str(x) for x in items if re.fullmatch(r"[1-9][0-9]{0,14}", str(x))}, key=int, reverse=True)
        illusts, manga = ids("illusts"), ids("manga")
        return {"artist": {"id": uid, "name": str(profile["name"]), "url": f"https://www.pixiv.net/users/{uid}"},
                "authenticated": self.authenticated,
                "total": len(set(illusts + manga)), "illust_ids": illusts, "manga_ids": manga}

    def detail(self, work_id):
        return self.json(f"illust/{work_id}?lang=zh")

    def pages(self, work_id):
        return self.json(f"illust/{work_id}/pages?lang=zh")

    def size(self, url):
        """Read headers only. Never retrieve image bodies to calculate a preview."""
        image_url(url)
        try:
            response = self.request(url, stream=True, method="HEAD")
        except (Cancelled, RateLimited, AuthenticationRequired):
            raise
        except PixivError:
            return None
        try:
            if response.status_code != 200:
                return None
            content_type = response.headers.get("Content-Type", "").split(";")[0].lower()
            if content_type and not content_type.startswith("image/") and content_type != "application/octet-stream":
                return None
            if response.headers.get("Content-Encoding", "identity").lower() not in {"", "identity"}:
                return None
            value = response.headers.get("Content-Length", "")
            return int(value) if value.isdigit() and int(value) > 0 else None
        finally:
            response.close()

    def download(self, url, target):
        image_url(url)
        response = self.request(url, stream=True)
        size = 0
        digest = hashlib.sha256()
        try:
            declared = int(response.headers.get("Content-Length", 0))
            if declared > 256 * 1024 * 1024:
                raise PixivError("单张原图超过 256 MB，已跳过。")
            content_type = response.headers.get("Content-Type", "").split(";")[0].lower()
            if content_type and not content_type.startswith("image/") and content_type != "application/octet-stream":
                raise PixivError("原图服务器返回的不是图片。")
            with target.open("xb") as handle:
                for chunk in response.iter_content(256 * 1024):
                    self.check()
                    if chunk:
                        size += len(chunk)
                        if size > 256 * 1024 * 1024:
                            raise PixivError("单张原图超过 256 MB，已跳过。")
                        digest.update(chunk)
                        handle.write(chunk)
            if not size or (declared and size != declared):
                raise PixivError("图片未完整下载，请重新运行任务。")
            with Image.open(target) as picture:
                width, height = picture.size
                if width * height > 100_000_000:
                    raise PixivError("原图像素过大，已跳过。")
                picture.verify()
            return {"bytes": size, "sha256": digest.hexdigest(), "width": width, "height": height}
        finally:
            response.close()


class DownloadManager:
    def __init__(self, base_path=Path(__file__).resolve().parent.parent / "source", client_factory=PixivClient, auth_fingerprint=None):
        self.base = Path(base_path)
        self.client_factory = client_factory
        self.auth_fingerprint = auth_fingerprint or (lambda: None)
        self.lock = threading.RLock()
        self.job = None
        self.cancel_event = threading.Event()
        self.thread = None

    def inspect(self, value):
        artist_id(value)
        client = self.client_factory()
        try:
            return client.inspect(value)
        finally:
            client.close()

    def snapshot(self):
        with self.lock:
            return {"job": copy.deepcopy(self.job)}

    def _settings(self, options):
        if not isinstance(options, dict):
            raise ValueError("任务参数必须为对象。")
        uid = artist_id(options.get("url"))
        limit = options.get("limit", 0)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= 10000:
            raise ValueError("作品数量必须为 0 到 10000 的整数；0 表示全部。")
        order = options.get("order", "newest")
        if order not in {"newest", "oldest", "random"}:
            raise ValueError("不支持的作品排序。")
        image_size = options.get("image_size", "original")
        if not isinstance(image_size, str) or image_size not in {"original", "small"}:
            raise ValueError("图片尺寸必须选择原图或小尺寸预览图。")
        for key in ("all_pages", "include_ai", "include_r18"):
            if key in options and not isinstance(options[key], bool):
                raise ValueError("选项格式不正确：" + key)
        settings = {"url": uid, "limit": limit, "order": order,
                    "all_pages": options.get("all_pages", True), "include_ai": options.get("include_ai", True),
                    "include_r18": options.get("include_r18", False), "image_size": image_size}
        return settings

    def start(self, options):
        return self._start(options, "download")

    def preview(self, options):
        return self._start(options, "preview")

    def _start(self, options, kind):
        settings = self._settings(options)
        with self.lock:
            if self.job and self.job["state"] == "running":
                raise ValueError("已有下载或预览任务正在进行，请先停止或等待完成。")
            auth_context = self.auth_fingerprint()
            selected_ids = None
            if kind == "download" and "preview_id" in options:
                previous = self.job
                if (not isinstance(options["preview_id"], str) or not previous
                        or previous.get("id") != options["preview_id"] or previous.get("kind") != "preview"
                        or previous.get("state") != "completed" or previous.get("options") != settings
                        or previous.get("auth_context") != auth_context
                        or previous.get("failed", 0) != 0 or previous.get("preview", {}).get("conflicts", 0) != 0
                        or not previous.get("preview", {}).get("complete")):
                    raise ValueError("预览已失效或下载设置已更改，请重新预览后再下载。")
                selected_ids = list(previous["selected_ids"])
            started_at = now()
            self.cancel_event = threading.Event()
            self.job = {"id": uuid.uuid4().hex[:12], "kind": kind, "state": "running", "artist": None, "folder": "",
                        "auth_context": auth_context,
                        "total": 0, "processed": 0, "downloaded": 0, "skipped": 0, "skipped_works": 0,
                        "failed": 0, "current": "", "message": "正在读取艺术家资料…", "logs": [],
                        "started_at": started_at,
                        "ended_at": None, "options": settings}
            if kind == "preview":
                self.job["preview"] = {"matched_works": 0, "images": 0, "existing": 0, "new_images": 0,
                                       "total_bytes_known": 0, "new_bytes_known": 0, "unknown_size": 0,
                                       "new_unknown_size": 0, "conflicts": 0, "complete": False}
            runner = self._run_preview if kind == "preview" else self._run
            self.thread = threading.Thread(target=runner, args=(settings, self.cancel_event, selected_ids), daemon=True)
            self.thread.start()
            return self.snapshot()

    def cancel(self):
        with self.lock:
            if self.job and self.job["state"] == "running":
                self.cancel_event.set()
                self.job["message"] = "正在停止预览…" if self.job.get("kind") == "preview" else "正在停止，已完成的图片会保留…"
            return self.snapshot()

    def update(self, **values):
        with self.lock:
            self.job.update(values)

    def log(self, text):
        with self.lock:
            self.job["logs"].append(f"{now()[11:19]}  {text}")
            self.job["logs"] = self.job["logs"][-160:]

    def count(self, key, amount=1):
        with self.lock:
            self.job[key] += amount

    def _folder(self, artist, create=True):
        if create:
            self.base.mkdir(parents=True, exist_ok=True)
        # Artist IDs make a folder stable if the display name changes, and prevent namesakes mixing.
        for item in self.base.iterdir() if self.base.exists() else []:
            if not item.is_dir() or item.is_symlink():
                continue
            ensure_child(item, self.base)
            meta = item / "_metadata"
            ensure_child(meta, item)
            record = read_json(meta / "artist.json", {})
            if isinstance(record, dict) and str(record.get("id")) == artist["id"]:
                if create:
                    atomic_json(meta / "artist.json", {**record, **artist, "updated_at": now()})
                return item
        candidate = ensure_child(self.base / safe_name(artist["name"]), self.base)
        if candidate.exists():
            candidate = ensure_child(self.base / (safe_name(artist["name"]) + "__pixiv_" + artist["id"]), self.base)
        if candidate.exists():
            raise PixivError("同名目录已经存在，但无法确认归属。请先检查或重命名该目录：" + candidate.name)
        if create:
            candidate.mkdir()
            metadata = candidate / "_metadata"
            metadata.mkdir()
            atomic_json(metadata / "artist.json", {**artist, "created_at": now()})
        return candidate

    def _work_ids(self, profile, options, selected_ids=None):
        if selected_ids is not None:
            return list(selected_ids)
        work_ids = list(set(profile["illust_ids"] + profile["manga_ids"]))
        work_ids.sort(key=int, reverse=options["order"] != "oldest")
        if options["order"] == "random":
            random.SystemRandom().shuffle(work_ids)
        return work_ids[:options["limit"]] if options["limit"] else work_ids

    def _filter(self, detail, options, work_id, artist_id):
        if not isinstance(detail, dict) or str(detail.get("userId")) != artist_id:
            raise PixivError("作品归属与艺术家不一致，已拒绝下载。")
        restriction = detail.get("xRestrict")
        if isinstance(restriction, str) and restriction in {"0", "1", "2"}:
            restriction = int(restriction)
        if not options["include_r18"] and (type(restriction) is not int or restriction != 0):
            known_adult = type(restriction) is int and restriction in (1, 2)
            label = {1: "R18", 2: "R18G"}.get(restriction, "限制标记无法确认") if type(restriction) is int else "限制标记无法确认"
            return ("skipped_r18" if known_adult else "skipped_unknown_restriction",
                    f"按筛选跳过作品 {work_id}（{label}，未开启成人作品下载）")
        if detail.get("illustType") == 2:
            return "skipped_ugoira", f"跳过动图 {work_id}（此工具保存静态原图）"
        if not options["include_ai"] and detail.get("aiType") == 2:
            return "skipped_ai", f"按筛选跳过 AI 标记作品 {work_id}"
        return None, None

    def _download_folder(self, author_folder, options, create=False):
        if options["image_size"] == "original":
            return author_folder
        folder = ensure_child(author_folder / "预览图", author_folder)
        metadata = ensure_child(folder / "_metadata", folder)
        if create:
            folder.mkdir(exist_ok=True)
            metadata.mkdir(exist_ok=True)
        return folder

    @staticmethod
    def _valid_relative_filename(value):
        if not isinstance(value, str) or not value:
            return None
        relative = PureWindowsPath(value)
        if (relative.is_absolute() or relative.drive or relative.root or not relative.parts or
                any(part == ".." or part.endswith((".", " ")) or
                    re.search(r'[<>:"|?*\x00-\x1f]', part) for part in relative.parts) or
                relative.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif"}):
            return None
        return relative.as_posix()

    def _existing_records(self, author_folder, image_size):
        """Index existing downloads across artist root and per-batch subfolders."""
        records = {}
        if not author_folder or not author_folder.is_dir():
            return records
        containers = [author_folder]
        for child in sorted(author_folder.iterdir(), key=lambda p: p.name.casefold()):
            try:
                if child.is_dir() and not child.is_symlink() and not child.name.startswith(".") and child.name != "_metadata":
                    ensure_child(child, author_folder)
                    containers.append(child)
            except (OSError, PixivError):
                continue
        for container in containers:
            meta_dir = container / "_metadata"
            if not meta_dir.is_dir() or meta_dir.is_symlink():
                continue
            for meta_path in meta_dir.glob("pixiv_*_p*.json"):
                if meta_path.is_symlink() or not meta_path.is_file():
                    continue
                prior = read_json(meta_path, {})
                if not isinstance(prior, dict):
                    continue
                prior_size = prior.get("image_size") or ("small" if container.name == "预览图" or container.name.endswith("-预览图") else "original")
                if prior_size != image_size:
                    continue
                work_id = str(prior.get("work_id") or "")
                page_index = prior.get("page_index")
                if not work_id or type(page_index) is not int:
                    continue
                rel = self._valid_relative_filename(prior.get("file"))
                if not rel:
                    continue
                try:
                    target = ensure_child(container / rel, author_folder)
                except PixivError:
                    continue
                if target.exists() and (work_id, page_index) not in records:
                    records[(work_id, page_index)] = (rel, target, meta_path)
        return records

    def _image_paths(self, folder, artist, work_id, index, page, options, detail=None, existing_records=None):
        urls = page.get("urls") or {}
        original_url = str(urls.get("original") or "")
        image_size = options["image_size"]
        if image_size == "small":
            url = str(urls.get("small") or "")
            if not url:
                raise PixivError("此作品未提供小尺寸预览图；不会改为下载原图。")
            if original_url:
                image_url(original_url, "original")
        else:
            url = original_url
        extension = image_url(url, image_size)
        expected = {"artist_id": artist["id"], "work_id": work_id, "page_index": index,
                    "original_url": original_url, "download_url": url, "image_size": image_size}
        if existing_records and (str(work_id), int(index)) in existing_records:
            rel, target, meta_path = existing_records[(str(work_id), int(index))]
            return url, rel, target, meta_path, expected
        metadata = ensure_child(folder / "_metadata" / f"pixiv_{work_id}_p{index}.json", folder)
        # The metadata key stays tied to work/page identity. A later crawl hour,
        # changed tag or artist display name must not create a second download.
        prior = read_json(metadata, {})
        prior_filename = prior.get("file") if isinstance(prior, dict) else None
        candidates = []
        if prior_filename is not None:
            rel = self._valid_relative_filename(prior_filename)
            if not rel:
                raise PixivError("已有下载记录中的图片文件名无效，未覆盖。")
            candidates.append(rel)
        candidates.append(f"pixiv_{work_id}_p{index}{extension}")
        filename = None
        for candidate in candidates:
            path = ensure_child(folder / candidate, folder)
            if path.exists():
                filename = candidate
                break
        if filename is None:
            # This is a preview/provisional name only. A new download is named
            # again using its actual body-completion time before being committed.
            filename = self._new_image_filename(folder, artist, work_id, index, extension, detail, now())
        target = ensure_child(folder / filename, folder)
        return url, filename, target, metadata, expected

    def _new_image_filename(self, folder, artist, work_id, index, extension, detail, downloaded_at):
        detail = detail or {}
        tags = [item.get("tag") for item in (detail.get("tags") or {}).get("tags", []) if isinstance(item, dict)]
        return build_image_filename(downloaded_at, detail.get("createDate"), artist["name"], tags,
                                    work_id, index, extension, folder=folder)

    def _existing(self, target, metadata, expected):
        if not target.exists():
            return False
        ensure_child(target, self.base)
        prior = read_json(metadata, {})
        if isinstance(prior, dict) and expected.get("image_size") == "original" and "image_size" not in prior:
            prior = {**prior, "image_size": "original", "download_url": prior.get("original_url")}
        if not isinstance(prior, dict) or any(prior.get(k) != v for k, v in expected.items()):
            raise PixivError("文件已存在但没有匹配的下载记录，为保护已有文件未覆盖：" + target.name)
        if target.stat().st_size != prior.get("bytes"):
            raise PixivError("已有文件大小与记录不符，未覆盖：" + target.name)
        try:
            with Image.open(target) as picture:
                picture.verify()
        except (OSError, ValueError) as exc:
            raise PixivError("已有图片校验失败，未覆盖：" + target.name) from exc
        return True

    def _preview_count(self, **values):
        with self.lock:
            for key, amount in values.items():
                self.job["preview"][key] += amount

    def _run_preview(self, options, cancelled, selected_ids=None):
        client = None
        try:
            client = self.client_factory(cancel=cancelled)
            profile = client.inspect(options["url"])
            client.check()
            artist = profile["artist"]
            author_folder = self._folder(artist, create=False)
            folder = self._download_folder(author_folder, options, create=False)
            existing_records = self._existing_records(author_folder, options["image_size"])
            work_ids = self._work_ids(profile, options)
            self.update(artist=artist, folder=str(folder), total=len(work_ids), selected_ids=work_ids,
                        available_total=profile["total"], message="正在预览图片数量和文件大小，不下载图片…")
            self.log(f"预览 {artist['name']} · 本次 {len(work_ids)} 件作品 · 不写入素材文件")
            for work_id in work_ids:
                client.check()
                self.update(current=work_id, message=f"正在预览作品 {work_id}…")
                try:
                    detail = client.detail(work_id)
                    filtered, filter_message = self._filter(detail, options, work_id, artist["id"])
                    if filtered:
                        self.count("skipped_works")
                        self.log(filter_message)
                        continue
                    pages = client.pages(work_id)
                    if not isinstance(pages, list) or not pages:
                        raise PixivError("未取得公开原图列表。")
                    pages = pages if options["all_pages"] else pages[:1]
                    self._preview_count(matched_works=1)
                    for index, page in enumerate(pages):
                        client.check()
                        url, filename, target, meta_path, expected = self._image_paths(
                            folder, artist, work_id, index, page, options, detail, existing_records=existing_records)
                        self.update(current=filename)
                        existing = False
                        conflict = False
                        try:
                            existing = self._existing(target, meta_path, expected)
                        except PixivError as exc:
                            conflict = True
                            self.log(str(exc))
                        size = read_json(meta_path, {}).get("bytes") if existing else client.size(url)
                        client.check()
                        known = type(size) is int and size > 0
                        self._preview_count(images=1, existing=int(existing), new_images=int(not existing),
                                            total_bytes_known=size if known else 0,
                                            new_bytes_known=size if known and not existing else 0,
                                            unknown_size=int(not known), new_unknown_size=int(not known and not existing),
                                            conflicts=int(conflict))
                    self.log(f"已预览作品 {work_id}（{len(pages)} 张图片）")
                except (Cancelled, RateLimited, AuthenticationRequired):
                    raise
                except Exception as exc:
                    self.count("failed")
                    message = str(exc)[:320] if isinstance(exc, (PixivError, ValueError)) else f"读取预览失败（{type(exc).__name__}）"
                    self.log(f"作品 {work_id}：{message}")
                finally:
                    self.count("processed")
            with self.lock:
                self.job["preview"]["complete"] = True
            failures = self.snapshot()["job"]["failed"]
            self.update(state="completed", message="预览完成，未下载图片。" if not failures else f"预览完成，{failures} 件作品未能完整统计。",
                        current="", ended_at=now())
        except Cancelled:
            self.log("预览已停止，未下载或写入图片。")
            self.update(state="cancelled", message="预览已停止，未下载或写入图片。", ended_at=now())
        except Exception as exc:
            message = str(exc)[:350] if isinstance(exc, (PixivError, ValueError, OSError)) else f"预览失败（{type(exc).__name__}）"
            self.log(message)
            self.update(state="failed", message=message, ended_at=now())
        finally:
            if client is not None:
                client.close()

    def _finalize_batch_folder(self, author_folder, batch_folder, stamp, size_suffix, manifest, manifest_path):
        if not batch_folder or not batch_folder.exists():
            return author_folder
        saved_count = self.snapshot()["job"]["downloaded"]
        if saved_count <= 0:
            has_images = any(p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif"}
                             for p in batch_folder.iterdir())
            if not has_images:
                shutil.rmtree(batch_folder, ignore_errors=True)
                self.update(folder=str(author_folder))
                return author_folder
        final_base = f"{stamp}-{saved_count}张{size_suffix}"
        final_folder = ensure_child(author_folder / final_base, author_folder)
        suffix_num = 2
        while final_folder.exists():
            final_folder = ensure_child(author_folder / f"{final_base}_{suffix_num}", author_folder)
            suffix_num += 1
        if isinstance(manifest, dict) and manifest_path is not None:
            manifest["batch_folder"] = final_folder.name
            manifest["downloaded_count"] = saved_count
            manifest["updated_at"] = now()
            atomic_json(manifest_path, manifest)
        batch_folder.rename(final_folder)
        self.update(folder=str(final_folder))
        self.log(f"本批次已整理至：{final_folder.name}")
        return final_folder

    def _run(self, options, cancelled, selected_ids=None):
        client = None
        manifest = None
        manifest_path = None
        author_folder = None
        folder = None
        finalized = False
        batch_stamp = batch_timestamp()
        size_suffix = "-预览图" if options["image_size"] == "small" else ""

        def finish_folder():
            nonlocal finalized
            if finalized or author_folder is None or folder is None:
                return
            finalized = True
            try:
                self._finalize_batch_folder(author_folder, folder, batch_stamp, size_suffix, manifest, manifest_path)
            except Exception as exc:
                self.log(f"整理批次文件夹名失败，文件保留在 {folder.name}：{exc}")

        try:
            client = self.client_factory(cancel=cancelled)
            profile = client.inspect(options["url"])
            client.check()
            artist = profile["artist"]
            author_folder = self._folder(artist)
            existing_records = self._existing_records(author_folder, options["image_size"])
            provisional = f"{batch_stamp}-下载中99999张{size_suffix}"
            folder = ensure_child(author_folder / provisional, author_folder)
            suffix_num = 2
            while folder.exists():
                folder = ensure_child(author_folder / f"{batch_stamp}-下载中99999张_{suffix_num}{size_suffix}", author_folder)
                suffix_num += 1
            folder.mkdir()
            metadata = ensure_child(folder / "_metadata", folder)
            metadata.mkdir()
            atomic_json(metadata / "artist.json", {**artist, "batch_stamp": batch_stamp, "created_at": now()})
            work_ids = self._work_ids(profile, options, selected_ids)
            size_label = "小尺寸预览图" if options["image_size"] == "small" else "原图"
            self.update(artist=artist, folder=str(folder), total=len(work_ids), message=f"开始下载当前可读取的{size_label}…")
            self.log(f"{artist['name']} · 本次 {len(work_ids)} 件作品 · {folder}")
            manifest_path = ensure_child(metadata / "manifest.json", folder)
            manifest = {"version": 1, "artist_id": artist["id"], "artist": artist,
                        "image_size": options["image_size"], "batch_stamp": batch_stamp,
                        "batch_folder": folder.name, "works": {}, "updated_at": now()}
            atomic_json(manifest_path, manifest)
            for work_id in work_ids:
                client.check()
                self.update(current=work_id, message=f"正在处理作品 {work_id}…")
                record = {"id": work_id, "url": f"https://www.pixiv.net/artworks/{work_id}", "updated_at": now(), "images": []}
                try:
                    detail = client.detail(work_id)
                    filtered, filter_message = self._filter(detail, options, work_id, artist["id"])
                    record.update({"title": detail.get("title"), "create_date": detail.get("createDate"),
                                   "upload_date": detail.get("uploadDate"), "page_count": detail.get("pageCount"),
                                   "x_restrict": detail.get("xRestrict"), "ai_type": detail.get("aiType"),
                                   "tags": [x.get("tag") for x in (detail.get("tags") or {}).get("tags", []) if isinstance(x, dict)]})
                    if filtered:
                        record["status"] = filtered
                        self.count("skipped_works")
                        self.log(filter_message)
                    else:
                        pages = client.pages(work_id)
                        if not isinstance(pages, list) or not pages:
                            raise PixivError("未取得公开原图列表。")
                        pages = pages if options["all_pages"] else pages[:1]
                        for index, page in enumerate(pages):
                            client.check()
                            url, filename, target, meta_path, expected = self._image_paths(
                                folder, artist, work_id, index, page, options, detail, existing_records=existing_records)
                            if self._existing(target, meta_path, expected):
                                self.count("skipped")
                                record["images"].append({"file": filename, "status": "existing", "path": str(target)})
                                self.log("已存在，跳过 " + filename)
                                continue
                            if target.parent != folder:
                                raise PixivError("已记录的子文件夹图片已变化，未向该目录写入；请先检查原文件。")
                            self.update(current=filename)
                            temporary = ensure_child(target.parent / (".pixiv-" + self.job["id"] + "-" + work_id + "-p" + str(index) + ".part"), folder)
                            if temporary.exists():
                                raise PixivError("下载临时文件已存在，未覆盖：" + temporary.name)
                            try:
                                properties = client.download(url, temporary)
                                completed_at = now()
                                client.check()
                                # A preview, long queue or slow download may cross
                                # a date/hour boundary. Use this image's actual
                                # completion time for both its name and metadata.
                                filename = self._new_image_filename(folder, artist, work_id, index,
                                                                    image_url(url, options["image_size"]), detail, completed_at)
                                target = ensure_child(folder / filename, folder)
                                if target.exists():
                                    raise PixivError("保存过程中出现同名文件，未覆盖：" + filename)
                                # Windows rename fails rather than overwriting an existing destination.
                                if os.name == "nt":
                                    temporary.rename(target)
                                else:
                                    os.link(temporary, target)
                                    temporary.unlink()
                                atomic_json(meta_path, {**expected, **properties, "file": filename, "artist_name": artist["name"],
                                                       "artwork_url": record["url"], "title": record["title"], "tags": record["tags"],
                                                       "create_date": record["create_date"], "x_restrict": record["x_restrict"],
                                                       "upload_date": record["upload_date"],
                                                       "naming_version": NAMING_VERSION,
                                                       "naming_downloaded_at": completed_at,
                                                       "downloaded_at": completed_at})
                                existing_records[(str(work_id), int(index))] = (filename, target, meta_path)
                                self.count("downloaded")
                                record["images"].append({"file": filename, "status": "downloaded"})
                                self.log("已保存 " + filename)
                            finally:
                                temporary.unlink(missing_ok=True)
                        record["status"] = "completed"
                except (Cancelled, RateLimited, AuthenticationRequired):
                    record["status"] = "interrupted"
                    manifest["works"][work_id] = record
                    atomic_json(manifest_path, manifest)
                    raise
                except Exception as exc:
                    self.count("failed")
                    record["status"] = "failed"
                    record["error"] = str(exc)[:320] if isinstance(exc, (PixivError, ValueError)) else f"处理图片失败（{type(exc).__name__}），可重新下载。"
                    self.log(f"作品 {work_id}：{record['error']}")
                finally:
                    self.count("processed")
                manifest["works"][work_id] = record
                manifest["updated_at"] = now()
                atomic_json(manifest_path, manifest)
            finish_folder()
            failures = self.snapshot()["job"]["failed"]
            message = "下载完成。" if not failures else f"任务完成，{failures} 件作品未完成；重新下载可重试。"
            self.update(state="completed", message=message, current="", ended_at=now())
        except Cancelled as exc:
            finish_folder()
            self.log("任务已停止，已完成文件已保留。")
            self.update(state="cancelled", message=str(exc), ended_at=now())
        except Exception as exc:
            finish_folder()
            message = str(exc)[:350] if isinstance(exc, (PixivError, ValueError, OSError)) else f"下载任务失败（{type(exc).__name__}），请重新尝试。"
            self.log(message)
            self.update(state="failed", message=message, ended_at=now())
        finally:
            finish_folder()
            if client is not None:
                client.close()

