"""Local Pixiv session authorization using an app-owned, isolated browser profile."""
from __future__ import annotations

import asyncio
import base64
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import urllib.request
from urllib.parse import urlsplit
import uuid
from datetime import datetime, timedelta, timezone

import aiohttp
import psutil


LOGIN_URL = "https://accounts.pixiv.net/login?return_to=https%3A%2F%2Fwww.pixiv.net%2F"
EDGE_CANDIDATES = (
    Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / r"Microsoft\Edge\Application\msedge.exe",
    Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / r"Microsoft\Edge\Application\msedge.exe",
)


def _find_edge_path():
    for candidate in EDGE_CANDIDATES:
        if candidate.is_file():
            return candidate
    return EDGE_CANDIDATES[0]
LOGIN_SECONDS = 15 * 60
_ENTROPY = b"AnimaPixivSession.v1"


class AuthError(RuntimeError):
    """A deliberately sanitized error that can be displayed in the local UI."""


def _now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


class _Blob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _blob(data):
    buffer = ctypes.create_string_buffer(data)
    return _Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte))), buffer


def _dpapi(data, decrypt=False):
    if os.name != "nt":
        raise AuthError("登录状态只能保存在当前 Windows 用户下。")
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    source, source_buffer = _blob(data)
    entropy, entropy_buffer = _blob(_ENTROPY)
    result = _Blob()
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    if decrypt:
        operation = crypt.CryptUnprotectData
        operation.argtypes = [ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.POINTER(_Blob),
                              ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_Blob)]
        args = (ctypes.byref(source), None, ctypes.byref(entropy), None, None, 1, ctypes.byref(result))
    else:
        operation = crypt.CryptProtectData
        operation.argtypes = [ctypes.POINTER(_Blob), wintypes.LPCWSTR, ctypes.POINTER(_Blob),
                              ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_Blob)]
        args = (ctypes.byref(source), "Anima Pixiv login", ctypes.byref(entropy), None, None, 1, ctypes.byref(result))
    operation.restype = wintypes.BOOL
    if not operation(*args):
        raise AuthError("无法使用 Windows 加密登录状态，请使用当前用户重新登录。")
    try:
        return ctypes.string_at(result.pbData, result.cbData)
    finally:
        kernel.LocalFree(ctypes.cast(result.pbData, ctypes.c_void_p))


def _normalize_cookie(value):
    if not isinstance(value, str):
        raise AuthError("请输入本次 Pixiv 登录会话的 PHPSESSID 值。")
    value = value.strip()
    if value.startswith("PHPSESSID="):
        value = value[len("PHPSESSID="):]
    if not re.fullmatch(r"[A-Za-z0-9_-]{20,512}", value):
        raise AuthError("PHPSESSID 格式不正确，请仅输入该项的值，不要输入密码或完整 Cookie。")
    return value


def _public_account(account):
    if not isinstance(account, dict) or not re.fullmatch(r"[1-9][0-9]{0,19}", str(account.get("id", ""))):
        raise AuthError("无法确认登录账号，请完成 Pixiv 登录后再连接。")
    return {"id": str(account["id"]), "name": str(account.get("name") or "Pixiv 用户")[:160]}


def _read_json(path):
    try:
        if path.stat().st_size > 64 * 1024:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _atomic_json(path, value):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class AuthManager:
    def __init__(self, app_path, validator):
        self.app = Path(app_path).resolve()
        self.auth_dir = self.app / "auth"
        self.profile = self.auth_dir / "browser-profile"
        self.session_file = self.auth_dir / "session.json"
        self.browser_file = self.auth_dir / "browser-state.json"
        self.validator = validator
        self._lock = threading.RLock()
        self._operation = threading.RLock()
        self._cookie = None
        self._account = None
        self._verified_at = None
        self._revision = None
        self._expired = False
        self._message = "未授权；当前仅使用未登录时可读取的作品列表。"
        self._browser = None
        self._timer = None
        self._load_session()
        record = _read_json(self.browser_file)
        if (isinstance(record, dict) and type(record.get("deadline")) in (int, float)
                and 0 < record["deadline"] <= time.time() + LOGIN_SECONDS + 120 and self._owned_process(record)):
            self._browser = record
            self._schedule_expiry(record)

    def _ensure_dirs(self, browser=False):
        for path in (self.auth_dir, self.profile) if browser else (self.auth_dir,):
            if not path.resolve().is_relative_to(self.app) or path.is_symlink():
                raise AuthError("登录目录位置异常，请检查工具目录。")
            path.mkdir(parents=True, exist_ok=True)

    def _load_session(self):
        record = _read_json(self.session_file)
        if not isinstance(record, dict):
            return
        try:
            self._account = _public_account(record.get("account"))
            self._verified_at = record.get("verified_at")
            if record.get("expired"):
                self._expired = True
                self._message = "Pixiv 登录已失效，请重新登录后继续读取作品。"
                return
            cookie = _normalize_cookie(_dpapi(base64.b64decode(record["encrypted_session"], validate=True), decrypt=True).decode("ascii"))
            revision = record.get("revision")
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{32}", revision):
                raise ValueError()
            self._cookie, self._revision = cookie, revision
            self._message = "已恢复本机加密保存的登录状态；可点击检查授权确认是否仍有效。"
        except Exception:
            self._cookie = None
            self._expired = True
            self._message = "无法恢复登录状态，请使用当前 Windows 用户重新登录。"

    def status(self):
        with self._lock:
            pending = bool(self._browser and time.time() < self._browser.get("deadline", 0))
            return {"authenticated": bool(self._cookie) and not self._expired,
                    "account": dict(self._account) if self._account else None,
                    "expired": self._expired, "login_pending": pending,
                    "message": self._message, "verified_at": self._verified_at}

    def session(self):
        with self._lock:
            if self._expired:
                raise AuthError("Pixiv 登录已失效，请重新登录或主动退出授权后继续。")
            return self._cookie

    def fingerprint(self):
        with self._lock:
            return f"{self._account['id']}:{self._revision}" if self._cookie and not self._expired else None

    def _owned_process(self, record):
        try:
            pid = record.get("pid")
            if type(pid) is not int or pid <= 0:
                return False
            process = psutil.Process(pid)
            if abs(process.create_time() - float(record["created"])) > 1:
                return False
            valid_exes = {c.resolve() for c in EDGE_CANDIDATES if c.is_file()}
            if not valid_exes or Path(process.exe()).resolve() not in valid_exes:
                return False
            arguments = process.cmdline()
            expected = "--user-data-dir=" + str(self.profile)
            return any(arg.casefold() == expected.casefold() for arg in arguments) and "--remote-debugging-port=0" in arguments
        except (psutil.Error, OSError, ValueError, KeyError, TypeError):
            return False

    def _schedule_expiry(self, record):
        if self._timer:
            self._timer.cancel()
        self._timer = threading.Timer(max(0, float(record.get("deadline", 0)) - time.time()), self._expire_browser, args=(record["pid"],))
        self._timer.daemon = True
        self._timer.start()

    def _expire_browser(self, pid):
        with self._operation:
            if not self._browser or self._browser.get("pid") != pid:
                return
            self._close_browser()
            with self._lock:
                self._message = "登录窗口已超时关闭，请重新打开后完成登录。"

    def open_login(self):
        with self._operation:
            if self._browser and time.time() < self._browser.get("deadline", 0) and self._owned_process(self._browser):
                with self._lock:
                    self._message = "专用 Pixiv 登录窗口已打开；请在该窗口完成登录，再点击“完成登录并连接”。"
                return self.status()
            self._close_browser()
            edge_path = _find_edge_path()
            if not edge_path.is_file():
                raise AuthError("未找到 Microsoft Edge，可使用本机 PHPSESSID 方式连接登录状态。")
            self._ensure_dirs(browser=True)
            port_file = self.profile / "DevToolsActivePort"
            port_file.unlink(missing_ok=True)
            try:
                process = subprocess.Popen([str(edge_path), "--user-data-dir=" + str(self.profile),
                    "--remote-debugging-address=127.0.0.1", "--remote-debugging-port=0",
                    "--no-first-run", "--no-default-browser-check", "--inprivate", LOGIN_URL],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                record = {"pid": process.pid, "created": psutil.Process(process.pid).create_time(),
                          "deadline": time.time() + LOGIN_SECONDS}
                if not self._owned_process(record):
                    raise AuthError("无法确认专用登录窗口，请关闭该窗口后重新打开。")
                _atomic_json(self.browser_file, record)
                with self._lock:
                    self._browser = record
                    self._message = "已打开专用 Pixiv 登录窗口。请手动完成登录、验证码或二次验证，再点击“完成登录并连接”。"
                self._schedule_expiry(record)
                return self.status()
            except AuthError:
                raise
            except Exception:
                raise AuthError("无法打开专用登录窗口，请重试或使用本机 PHPSESSID 方式。") from None

    def _debug_endpoint(self):
        if not self._browser or not self._owned_process(self._browser):
            raise AuthError("专用登录窗口已关闭，请重新打开后登录。")
        try:
            port_file = self.profile / "DevToolsActivePort"
            if not port_file.resolve().is_relative_to(self.profile.resolve()) or port_file.stat().st_size > 2048:
                raise ValueError()
            lines = port_file.read_text(encoding="ascii").splitlines()
            port = int(lines[0])
            if not 1024 <= port <= 65535 or not re.fullmatch(r"/devtools/browser/[A-Za-z0-9-]{1,128}", lines[1]):
                raise ValueError()
            return port, "ws://127.0.0.1:" + str(port) + lines[1]
        except (OSError, ValueError, IndexError, UnicodeError):
            raise AuthError("专用登录窗口正在启动，请稍后再点击连接。") from None

    def _targets(self, port):
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"http://127.0.0.1:{port}/json/list", timeout=8) as response:
                raw = response.read(2 * 1024 * 1024 + 1)
            if len(raw) > 2 * 1024 * 1024:
                raise ValueError()
            targets = json.loads(raw)
            if not isinstance(targets, list):
                raise ValueError()
            result = []
            for target in targets:
                if not isinstance(target, dict) or target.get("type") != "page":
                    continue
                page = urlsplit(target.get("url", ""))
                if page.scheme != "https" or page.hostname not in {"www.pixiv.net", "pixiv.net", "accounts.pixiv.net"}:
                    continue
                ws = urlsplit(target.get("webSocketDebuggerUrl", ""))
                if (ws.scheme != "ws" or ws.hostname != "127.0.0.1" or ws.port != port or ws.username or ws.password
                        or not re.fullmatch(r"/devtools/page/[A-Za-z0-9-]{1,128}", ws.path) or ws.query or ws.fragment):
                    continue
                result.append(target["webSocketDebuggerUrl"])
            return result
        except Exception:
            raise AuthError("无法连接专用登录窗口，请保持该窗口打开后重试。") from None

    async def _command(self, endpoint, method, params=None):
        try:
            async with asyncio.timeout(12):
                async with aiohttp.ClientSession(trust_env=False, timeout=aiohttp.ClientTimeout(total=10)) as session:
                    async with session.ws_connect(endpoint, max_msg_size=2 * 1024 * 1024) as websocket:
                        await websocket.send_json({"id": 1, "method": method, "params": params or {}})
                        async for message in websocket:
                            if message.type != aiohttp.WSMsgType.TEXT:
                                continue
                            result = json.loads(message.data)
                            if result.get("id") == 1:
                                if result.get("error"):
                                    raise ValueError()
                                return result.get("result", {})
            raise ValueError()
        except Exception:
            raise AuthError("无法读取本次专用登录会话，请保持登录窗口打开后重试。") from None

    def _read_browser_cookie(self):
        port, _ = self._debug_endpoint()
        targets = self._targets(port)
        for endpoint in targets[:4]:
            result = asyncio.run(self._command(endpoint, "Network.getCookies", {"urls": ["https://www.pixiv.net/"]}))
            for cookie in result.get("cookies", []):
                if (cookie.get("name") == "PHPSESSID" and cookie.get("domain", "").lstrip(".") in {"pixiv.net", "www.pixiv.net"}
                        and (cookie.get("expires", -1) <= 0 or cookie["expires"] > time.time())):
                    return _normalize_cookie(cookie.get("value"))
        raise AuthError("尚未检测到已登录的 Pixiv 会话。请在专用窗口登录成功后再点击连接。")

    def _validate_and_save(self, value):
        cookie = _normalize_cookie(value)
        try:
            account = _public_account(self.validator(cookie))
        except Exception:
            raise AuthError("未能验证 Pixiv 登录。请确认登录已完成、会话仍有效，并检查当前网络。") from None
        encrypted = base64.b64encode(_dpapi(cookie.encode("ascii"))).decode("ascii")
        record = {"version": 1, "account": account, "verified_at": _now(), "revision": uuid.uuid4().hex,
                  "encrypted_session": encrypted, "expired": False}
        self._ensure_dirs()
        try:
            _atomic_json(self.session_file, record)
        except OSError:
            raise AuthError("无法保存加密登录状态，请检查工具目录的写入权限。") from None
        with self._lock:
            self._cookie, self._account, self._revision = cookie, account, record["revision"]
            self._verified_at, self._expired = record["verified_at"], False
            self._message = "已连接 Pixiv 账号，作品读取、预览和下载将使用该账号的访问权限。"
        self._close_browser()
        return self.status()

    def connect(self):
        with self._operation:
            if not self._browser or time.time() >= self._browser.get("deadline", 0):
                raise AuthError("请先打开专用 Pixiv 登录窗口，完成登录后再连接。")
            return self._validate_and_save(self._read_browser_cookie())

    def connect_cookie(self, value):
        with self._operation:
            return self._validate_and_save(value)

    def check(self):
        with self._operation:
            with self._lock:
                cookie = self._cookie
            if not cookie:
                raise AuthError("尚未连接 Pixiv 账号，请先完成登录授权。")
            try:
                account = _public_account(self.validator(cookie))
            except Exception as error:
                if getattr(error, "expired", False):
                    self.mark_expired()
                    raise AuthError("Pixiv 登录已失效，请重新登录授权。") from None
                with self._lock:
                    self._message = "暂时无法检查登录状态；已保留原授权，请检查网络后重试。"
                raise AuthError("暂时无法验证登录，请检查网络后重试；原授权已保留。") from None
            with self._lock:
                self._account, self._verified_at = account, _now()
                self._message = "登录授权有效，已确认当前 Pixiv 账号。"
                record = {"version": 1, "account": account, "verified_at": self._verified_at, "revision": self._revision,
                          "encrypted_session": base64.b64encode(_dpapi(cookie.encode("ascii"))).decode("ascii"), "expired": False}
            _atomic_json(self.session_file, record)
            return self.status()

    def mark_expired(self):
        with self._operation:
            with self._lock:
                self._cookie, self._revision = None, None
                self._expired = True
                self._message = "Pixiv 登录已失效，请重新登录后继续读取作品。"
                account = dict(self._account) if self._account else None
                record = {"version": 1, "account": account, "verified_at": self._verified_at, "expired": True}
            if account:
                try:
                    self._ensure_dirs()
                    _atomic_json(self.session_file, record)
                except OSError:
                    try:
                        self.session_file.unlink(missing_ok=True)
                    except OSError:
                        pass

    def logout(self):
        with self._operation:
            self._close_browser()
            self.session_file.unlink(missing_ok=True)
            with self._lock:
                self._cookie, self._account, self._revision, self._verified_at = None, None, None, None
                self._expired = False
                self._message = "已退出本工具的 Pixiv 授权，后续将按未登录状态读取。"
            return self.status()

    def _close_browser(self):
        record = self._browser
        if self._timer:
            self._timer.cancel()
            self._timer = None
        if record and self._owned_process(record):
            try:
                _, endpoint = self._debug_endpoint()
                asyncio.run(self._command(endpoint, "Browser.close"))
            except Exception:
                # Terminate only the recorded app-owned process, never a normal Edge profile.
                try:
                    if self._owned_process(record):
                        psutil.Process(record["pid"]).terminate()
                except psutil.Error:
                    pass
        with self._lock:
            self._browser = None
        for path in (self.browser_file, self.profile / "DevToolsActivePort"):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
