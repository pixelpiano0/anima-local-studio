"""Local-only Pixiv source downloader UI. Uses the existing Anima Python runtime."""
from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))
from pixiv_engine import DownloadManager, PixivClient, AuthenticationRequired
from pixiv_auth import AuthManager, AuthError

BASE = APP.parent / "source"
TOKEN = secrets.token_urlsafe(32)
MANAGER = None
AUTH = None
ACCESS_LOCK = threading.RLock()


def validate_cookie(cookie):
    client = PixivClient(auth_cookie=cookie)
    try:
        return client.validate_session()
    finally:
        client.close()


def authenticated_client(**options):
    try:
        cookie = AUTH.session()
    except AuthError as exc:
        raise AuthenticationRequired("Pixiv 授权需要重新连接，请检查账号授权状态。") from exc
    return PixivClient(auth_cookie=cookie, auth_invalidate=AUTH.mark_expired, **options)


def state():
    return {**MANAGER.snapshot(), "source_root": str(BASE), "auth": AUTH.status()}


def require_idle():
    job = MANAGER.snapshot().get("job")
    if job and job.get("state") == "running":
        raise RuntimeError("请先等待当前下载或预览结束，或停止任务后再更改账号授权。")


def invalidate_preview():
    with MANAGER.lock:
        job = MANAGER.job
        if job and job.get("kind") == "preview" and job.get("state") != "running":
            job["preview"]["complete"] = False
            job["message"] = "账号授权状态已更新，请重新预览下载量。"


class Handler(BaseHTTPRequestHandler):
    server_version = "AnimaPixivDownloader/1.2"

    def log_message(self, fmt, *args):
        msg = str(args)
        if "/api/state" not in msg and "/api/health" not in msg:
            super().log_message(fmt, *args)

    def allowed_host(self):
        return self.headers.get("Host", "") in {
            f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"
        }

    def send(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'self' http://127.0.0.1:8180 http://localhost:8180")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json(self, value, status=200):
        self.send(json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def do_GET(self):
        if not self.allowed_host():
            return self.json({"error": "仅允许本机访问。"}, 403)
        route = urlparse(self.path).path
        if route == "/":
            page = (APP / "index.html").read_text(encoding="utf-8").replace("__API_TOKEN__", TOKEN)
            return self.send(page.encode("utf-8"), "text/html; charset=utf-8")
        if route == "/api/health":
            return self.json({"product": "anima-pixiv-downloader", "version": "1.2", "pid": os.getpid(), "source_root": str(BASE), "capabilities": {"small_images": True, "standardized_filenames": True}})
        if route == "/api/state":
            return self.json(state())
        if route == "/api/auth/status":
            return self.json(AUTH.status())
        if route == "/favicon.ico":
            return self.send(b"", "image/x-icon", 204)
        self.json({"error": "页面不存在。"}, 404)

    def do_POST(self):
        provided = self.headers.get("X-API-Token", "")
        if not self.allowed_host() or not hmac.compare_digest(provided.encode("utf-8"), TOKEN.encode("ascii")):
            return self.json({"error": "请求验证失败，请刷新界面。"}, 403)
        allowed_origins = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
        if self.headers.get("Origin") and self.headers["Origin"] not in allowed_origins:
            return self.json({"error": "不允许跨站请求。"}, 403)
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip() != "application/json":
            return self.json({"error": "请求必须使用 JSON。"}, 415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 16384:
                return self.json({"error": "请求内容过大。"}, 413)
            data = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("无效请求。")
            route = urlparse(self.path).path
            if route in {"/api/auth/open-login", "/api/auth/connect", "/api/auth/check", "/api/auth/logout"}:
                with ACCESS_LOCK:
                    require_idle()
                    action = {"/api/auth/open-login": AUTH.open_login, "/api/auth/connect": AUTH.connect,
                              "/api/auth/check": AUTH.check, "/api/auth/logout": AUTH.logout}[route]
                    result = action()
                    if route != "/api/auth/open-login":
                        invalidate_preview()
                    return self.json(result)
            if route in {"/api/inspect", "/api/start", "/api/preview"}:
                with ACCESS_LOCK:
                    if route == "/api/inspect":
                        return self.json(MANAGER.inspect(data.get("url", "")))
                    if route == "/api/start":
                        return self.json(MANAGER.start(data))
                    return self.json(MANAGER.preview(data))
            if route == "/api/cancel":
                return self.json(MANAGER.cancel())
            if route == "/api/open-folder":
                job = MANAGER.snapshot().get("job") or {}
                folder = job.get("folder")
                if not folder or data.get("path") != folder:
                    raise ValueError("请先开始一个下载任务。")
                path = Path(folder).resolve(strict=True)
                path.relative_to(BASE.resolve(strict=True))
                if not path.is_dir() or path == BASE.resolve():
                    raise ValueError("素材文件夹不存在。")
                os.startfile(str(path))
                return self.json({"ok": True})
            self.json({"error": "接口不存在。"}, 404)
        except RuntimeError as exc:
            self.json({"error": str(exc)}, 409)
        except (ValueError, OSError) as exc:
            self.json({"error": str(exc)}, 400)
        except Exception as exc:
            self.json({"error": "操作失败：" + str(exc)}, 500)


def main():
    global MANAGER, AUTH
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8190)
    args = parser.parse_args()
    AUTH = AuthManager(app_path=APP, validator=validate_cookie)
    MANAGER = DownloadManager(base_path=BASE, client_factory=authenticated_client, auth_fingerprint=AUTH.fingerprint)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    print(f"Pixiv 素材下载: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        MANAGER.cancel()
        server.server_close()


if __name__ == "__main__":
    main()
