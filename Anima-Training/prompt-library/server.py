"""Loopback-only prompt history UI; training jobs are strictly read-only inputs."""
from __future__ import annotations

import argparse
import csv
import io
import json
import secrets
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))
from library import Library
from translator import TranslatorManager

PRODUCT = "anima-prompt-library"
VERSION = "1.0.0"


class Application:
    def __init__(self, directory: Path, jobs_root: Path, interval: int):
        self.directory = directory
        self.interval = interval
        self.library = Library(directory / "data" / "prompt-library.sqlite3", jobs_root)
        self.translator = TranslatorManager(self.library)
        self.token = secrets.token_urlsafe(32)
        self.wakeup = threading.Event()
        self.stop = threading.Event()
        self.syncing = False
        self.sync_error = None
        self.backup_error = None
        self.last_result = None
        self.thread = threading.Thread(target=self._sync_loop, name="prompt-sync", daemon=True)

    def _sync_loop(self):
        while not self.stop.is_set():
            self.wakeup.clear()
            self.syncing = True
            try:
                self.last_result = self.library.sync()
                self.sync_error = None
                self._daily_backup()
            except Exception as exc:
                self.sync_error = f"{type(exc).__name__}: {exc}"
            finally:
                self.syncing = False
            self.wakeup.wait(self.interval)

    def _daily_backup(self):
        try:
            backups_dir = self.directory / "backups"
            target = backups_dir / f"daily-{datetime.now():%Y%m%d}.sqlite3"
            if not target.exists():
                backups_dir.mkdir(parents=True, exist_ok=True)
                self.library.backup(target)
                daily_files = sorted(backups_dir.glob("daily-*.sqlite3"))
                for old_backup in daily_files[:-14]:
                    old_backup.unlink(missing_ok=True)
            self.backup_error = None
        except Exception as exc:
            self.backup_error = f"{type(exc).__name__}: {exc}"

    def summary(self, params=None):
        result = self.library.summary(params or {})
        result.update(sync_interval=self.interval, syncing=self.syncing,
                      sync_error=self.sync_error, backup_error=self.backup_error,
                      translation_job=self.translator.status(), version=VERSION)
        return result


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class Handler(BaseHTTPRequestHandler):
    server_version = "PromptLibrary/1.0"

    @property
    def app(self):
        return self.server.app

    def _valid_host(self):
        port = self.server.server_address[1]
        return self.headers.get("Host", "").lower() in {
            f"127.0.0.1:{port}", f"localhost:{port}"
        }

    def _valid_origin(self):
        origin = self.headers.get("Origin")
        port = self.server.server_address[1]
        return not origin or origin in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    def _send(self, code, body, content_type="application/json; charset=utf-8", headers=None):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'self' http://127.0.0.1:8180 http://localhost:8180; base-uri 'none'")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _route(self):
        if not self._valid_host() or not self._valid_origin():
            self._send(403, {"error": "仅允许本机页面访问。"})
            return None
        parsed = urlsplit(self.path)
        params = {k: values[-1] for k, values in parse_qs(parsed.query, keep_blank_values=True).items()}
        if len(parsed.query) > 8192 or len(params.get("q", "")) > 1000:
            self._send(400, {"error": "查询内容过长。"})
            return None
        return parsed.path, params

    def do_GET(self):
        route = self._route()
        if route is None:
            return
        path, params = route
        try:
            if path == "/":
                page = (self.app.directory / "index.html").read_text(encoding="utf-8")
                self._send(200, page.replace("__API_TOKEN__", self.app.token).encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/health":
                self._send(200, {"product": PRODUCT, "version": VERSION, "syncing": self.app.syncing,
                                 "translating": bool(self.app.translator.status().get("running")),
                                 "jobs_read_only": True, "sync_interval": self.app.interval})
            elif path == "/api/summary":
                self._send(200, self.app.summary(params))
            elif path == "/api/terms":
                self._send(200, self.app.library.terms(params))
            elif path.startswith("/api/terms/") and path.endswith("/sources"):
                identifier = path[len("/api/terms/"):-len("/sources")]
                if not identifier.isdigit():
                    self._send(400, {"error": "词条编号无效。"})
                else:
                    self._send(200, self.app.library.sources(int(identifier), params))
            elif path == "/api/jobs":
                self._send(200, self.app.library.jobs(params))
            elif path.startswith("/api/images/") and path.endswith("/history"):
                identifier = path[len("/api/images/"):-len("/history")]
                self._send(200, self.app.library.history(identifier, params))
            elif path == "/api/export.csv":
                self._export(params)
            elif path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            else:
                self._send(404, {"error": "页面不存在。"})
        except (ValueError, KeyError) as exc:
            self._send(400, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self._send(500, {"error": f"读取失败：{type(exc).__name__}: {exc}"})

    @staticmethod
    def _cell(value):
        text = "" if value is None else str(value)
        return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) or text.startswith(("\t", "\r")) else text

    def _export(self, params):
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(["提示词", "中文释义", "类型", "独立图片数", "训练批次数", "训练引用次数", "图片覆盖率", "首次使用", "最近使用"])
        # One import lock covers every page, so background synchronization cannot
        # reorder the result halfway through an export.
        for row in self.app.library.export_rows(params):
            writer.writerow([self._cell(row.get("text", row.get("term", ""))),
                             self._cell(row.get("zh_hint", "")),
                             "描述片段" if row["kind"] == "fragment" else "标签",
                             row["image_count"], row["job_count"], row["mention_count"],
                             f"{row['coverage']:.4%}", row["first_used"], row["last_used"]])
        self._send(200, output.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8",
                   {"Content-Disposition": 'attachment; filename="prompt-library.csv"'})

    def do_POST(self):
        route = self._route()
        if route is None:
            return
        if not secrets.compare_digest(self.headers.get("X-API-Token", ""), self.app.token):
            self._send(403, {"error": "页面凭据已过期，请刷新后重试。"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size < 0 or size > 4096:
                raise ValueError("请求过大。")
            if size:
                self.rfile.read(size)
            path, _params = route
            if path == "/api/sync":
                self.app.wakeup.set()
                self._send(202, {"queued": True, "syncing": self.app.syncing})
            elif path == "/api/translate":
                result = self.app.translator.start()
                self._send(202 if result.get("started") else 200, result)
            elif path == "/api/translate/stop":
                result = self.app.translator.stop(wait=False)
                self._send(200, {"stopped": True, "status": result})
            elif path == "/api/backup":
                backups = self.app.directory / "backups"
                backups.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                result = self.app.library.backup(backups / f"prompt-library-{stamp}.sqlite3")
                self._send(200, result)
            else:
                self._send(404, {"error": "接口不存在。"})
        except ValueError as exc:
            self._send(400, {"error": str(exc)})
        except Exception as exc:
            self._send(500, {"error": f"操作失败：{type(exc).__name__}: {exc}"})

    def log_message(self, fmt, *args):
        # Do not log queries or training captions.
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    parser.add_argument("--port", default=8191, type=int)
    parser.add_argument("--jobs-root", type=Path, default=APP.parent / "training-ui" / "jobs")
    parser.add_argument("--directory", type=Path, default=APP)
    parser.add_argument("--sync-interval", type=int, default=30)
    args = parser.parse_args()
    if args.sync_interval < 10:
        parser.error("sync interval must be at least 10 seconds")
    # Bind before opening the database, so a duplicate launcher cannot start a second writer.
    server = Server((args.host, args.port), Handler)
    app = Application(args.directory.resolve(), args.jobs_root.resolve(), args.sync_interval)
    server.app = app
    app.thread.start()
    print(f"Prompt library: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        app.stop.set()
        app.wakeup.set()
        app.translator.stop(wait=True)
        server.server_close()
        app.thread.join(timeout=5)


if __name__ == "__main__":
    main()
