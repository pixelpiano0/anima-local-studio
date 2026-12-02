from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request


CONSOLE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CONSOLE_DIR.parent
TRAINING_DIR = PROJECT_DIR / "Anima-Training"
COMFY_DIR = PROJECT_DIR / "ComfyUI-Local"
INDEX_PATH = CONSOLE_DIR / "index.html"
SERVER_INFO_PATH = CONSOLE_DIR / "server-info.json"
LOGS_DIR = CONSOLE_DIR / "logs"

HOST = "127.0.0.1"
DEFAULT_PORT = 8180
API_TOKEN = secrets.token_urlsafe(24)

ACTIVE_TRAINING_STATUSES = {
    "queued",
    "pending",
    "starting",
    "running",
    "preparing",
    "cancelling",
    "stopping",
}

SERVICES: dict[str, dict[str, Any]] = {
    "training": {
        "id": "training",
        "label": "训练工作台",
        "port": 8189,
        "url": "http://127.0.0.1:8189/",
        "health_url": "http://127.0.0.1:8189/api/health",
        "health_check": ("equals", ("product",), "anima-training-ui"),
        "launch_script": str(TRAINING_DIR / "training-ui" / "launch.ps1"),
        "pid_file": str(TRAINING_DIR / "training-ui" / "server-info.json"),
        "match_hint": "training-ui\\server.py",
        "startup_timeout": 25,
        "note": "模型训练、标图与崩溃恢复",
    },
    "comfyui": {
        "id": "comfyui",
        "label": "图片生成器",
        "port": 8188,
        "url": "http://127.0.0.1:8188/",
        "health_url": "http://127.0.0.1:8188/system_stats",
        "health_check": ("exists", ("system", "comfyui_version"), None),
        "launch_script": str(COMFY_DIR / "Start-ComfyUI.ps1"),
        "pid_file": str(COMFY_DIR / "logs" / "last-startup.json"),
        "match_hint": "ComfyUI\\main.py",
        "startup_timeout": 60,
        "note": "ComfyUI 本地生图（按需启动以节省显存）",
    },
    "pixiv": {
        "id": "pixiv",
        "label": "素材下载器",
        "port": 8190,
        "url": "http://127.0.0.1:8190/",
        "health_url": "http://127.0.0.1:8190/api/health",
        "health_check": ("equals", ("product",), "anima-pixiv-downloader"),
        "launch_script": str(TRAINING_DIR / "pixiv-downloader" / "launch.ps1"),
        "pid_file": "",
        "match_hint": "pixiv-downloader\\server.py",
        "startup_timeout": 25,
        "note": "Pixiv 素材检索与批量下载",
    },
    "prompt": {
        "id": "prompt",
        "label": "提示词库",
        "port": 8191,
        "url": "http://127.0.0.1:8191/",
        "health_url": "http://127.0.0.1:8191/api/health",
        "health_check": ("equals", ("product",), "anima-prompt-library"),
        "launch_script": str(TRAINING_DIR / "prompt-library" / "launch.ps1"),
        "pid_file": "",
        "match_hint": "prompt-library\\server.py",
        "startup_timeout": 25,
        "note": "丹炉词库与风格组合",
    },
}

SERVICE_ORDER = ["training", "comfyui", "pixiv", "prompt"]
SERVICE_LOCKS = {sid: threading.Lock() for sid in SERVICE_ORDER}

_gpu_cache_lock = threading.Lock()
_gpu_cache: dict[str, Any] = {"ts": 0.0, "data": None}


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 0.8,
) -> tuple[bool, Any]:
    data_bytes = None
    headers = {}
    if payload is not None:
        data_bytes = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return True, json.loads(raw) if raw.strip() else {}
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return False, None


def _check_service_health(svc: dict[str, Any]) -> tuple[bool, Any]:
    ok, data = _http_json(svc["health_url"], timeout=0.65)
    if not ok or not isinstance(data, dict):
        return False, None
    kind, path, expected = svc["health_check"]
    cur: Any = data
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return False, data
        cur = cur[key]
    if kind == "equals":
        return cur == expected, data
    return cur is not None, data


def _check_training_busy() -> tuple[bool, str]:
    ok, data = _http_json("http://127.0.0.1:8189/api/state", timeout=0.7)
    if not ok or not isinstance(data, dict):
        return False, ""
    job = data.get("job")
    if isinstance(job, dict):
        status = str(job.get("status", "")).lower()
        if status in ACTIVE_TRAINING_STATUSES:
            return True, f"训练工作台当前有 {status} 状态任务，请先在工作台内停止任务后再关闭服务。"
    return False, ""


def _check_comfy_busy() -> tuple[bool, str]:
    ok, data = _http_json("http://127.0.0.1:8188/queue", timeout=0.65)
    if not ok or not isinstance(data, dict):
        return False, ""
    running = data.get("queue_running")
    pending = data.get("queue_pending")
    if (isinstance(running, list) and running) or (isinstance(pending, list) and pending):
        return True, "图片生成器 (ComfyUI) 当前有正在运行或排队的生图任务，请等待完成后再操作。"
    return False, ""


def _check_pixiv_busy() -> tuple[bool, str]:
    ok, data = _http_json("http://127.0.0.1:8190/api/state", timeout=0.65)
    if not ok or not isinstance(data, dict):
        return False, ""
    job = data.get("job")
    if isinstance(job, dict):
        state = str(job.get("state", "")).lower()
        if state in {"running", "queued", "cancelling"}:
            return True, "素材下载器当前有正在运行的下载或预览任务，请先在下载器内停止任务后再关闭服务。"
    return False, ""


def _check_prompt_busy() -> tuple[bool, str]:
    ok, data = _http_json("http://127.0.0.1:8191/api/health", timeout=0.65)
    if not ok or not isinstance(data, dict):
        return False, ""
    if data.get("translating"):
        return True, "提示词库正在后台运行本地 Qwen 翻译（占用显存），请先在词库内停止翻译或等待完成。"
    return False, ""


def _query_gpu() -> dict[str, Any] | None:
    now = time.monotonic()
    with _gpu_cache_lock:
        if _gpu_cache["data"] is not None and now - float(_gpu_cache["ts"]) < 2.0:
            return _gpu_cache["data"]

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            creationflags=creationflags,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                info = {
                    "name": parts[0],
                    "used_mb": int(float(parts[1])),
                    "total_mb": int(float(parts[2])),
                    "util_pct": int(float(parts[3])),
                }
                with _gpu_cache_lock:
                    _gpu_cache["ts"] = time.monotonic()
                    _gpu_cache["data"] = info
                return info
    except Exception:
        pass
    return None


def _get_service_status(sid: str) -> dict[str, Any]:
    svc = SERVICES[sid]
    online, health_data = _check_service_health(svc)
    busy = False
    busy_reason = ""
    if online:
        if sid == "training":
            busy, busy_reason = _check_training_busy()
        elif sid == "comfyui":
            busy, busy_reason = _check_comfy_busy()
        elif sid == "pixiv":
            busy, busy_reason = _check_pixiv_busy()
        elif sid == "prompt":
            busy, busy_reason = _check_prompt_busy()
    extra: dict[str, Any] = {}
    if sid == "comfyui" and online and isinstance(health_data, dict):
        devices = health_data.get("devices")
        if isinstance(devices, list) and devices:
            dev = devices[0]
            if isinstance(dev, dict):
                extra["vram_total"] = dev.get("vram_total")
                extra["vram_free"] = dev.get("vram_free")
    return {
        "id": sid,
        "label": svc["label"],
        "port": svc["port"],
        "url": svc["url"],
        "online": online,
        "busy": busy,
        "busy_reason": busy_reason,
        "note": svc["note"],
        **extra,
    }


def _collect_all_status() -> dict[str, Any]:
    return {
        "ok": True,
        "services": [_get_service_status(sid) for sid in SERVICE_ORDER],
        "gpu": _query_gpu(),
        "timestamp": int(time.time()),
    }


def start_service(sid: str) -> tuple[int, dict[str, Any]]:
    svc = SERVICES.get(sid)
    if not svc:
        return HTTPStatus.NOT_FOUND, {"ok": False, "error": f"未知服务: {sid}"}
    script = Path(svc["launch_script"])
    if not script.is_file():
        return HTTPStatus.INTERNAL_SERVER_ERROR, {
            "ok": False,
            "error": f"找不到启动脚本: {script}",
        }

    with SERVICE_LOCKS[sid]:
        online, _ = _check_service_health(svc)
        if online:
            return HTTPStatus.OK, {
                "ok": True,
                "already_running": True,
                "service": _get_service_status(sid),
            }

        creationflags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
        cmd = [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-NoBrowser",
        ]
        start_log_path = LOGS_DIR / f"launch-{sid}.log"
        try:
            with start_log_path.open("w", encoding="utf-8", errors="replace") as log_f:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(script.parent),
                    stdin=subprocess.DEVNULL,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    creationflags=creationflags,
                )
        except OSError as exc:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {
                "ok": False,
                "error": f"无法启动 {svc['label']}: {exc}",
            }

        deadline = time.monotonic() + float(svc["startup_timeout"])
        while time.monotonic() < deadline:
            online, _ = _check_service_health(svc)
            if online:
                return HTTPStatus.OK, {
                    "ok": True,
                    "already_running": False,
                    "service": _get_service_status(sid),
                }
            rc = proc.poll()
            if rc not in (None, 0):
                err_tail = ""
                try:
                    lines = start_log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
                    if lines:
                        err_tail = lines[-1]
                except OSError:
                    pass
                return HTTPStatus.INTERNAL_SERVER_ERROR, {
                    "ok": False,
                    "error": f"{svc['label']} 启动脚本失败: {err_tail or f'退出码 {rc}'}",
                }
            time.sleep(0.3)

        return HTTPStatus.GATEWAY_TIMEOUT, {
            "ok": False,
            "error": f"等待 {svc['label']} 就绪超时（>{svc['startup_timeout']} 秒），请稍后刷新状态查看。",
        }


def _find_service_pids(svc: dict[str, Any]) -> list[int]:
    port = int(svc["port"])
    hint = str(svc["match_hint"])
    ps_script = (
        "$pids = @(); "
        f"$conns = Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue; "
        "if ($conns) { $pids += $conns | Select-Object -ExpandProperty OwningProcess }; "
        "$pids = $pids | Sort-Object -Unique; "
        "$matched = @(); "
        "foreach ($p in $pids) { "
        "  if ($p -le 0) { continue }; "
        "  $wp = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $p) -ErrorAction SilentlyContinue; "
        f"  if ($wp -and $wp.CommandLine -and $wp.CommandLine.ToLower().Contains('{hint.lower()}')) {{ $matched += [int]$p }} "
        "}; "
        "$matched | ConvertTo-Json -Compress"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    found: set[int] = set()
    try:
        res = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=5.0,
            creationflags=creationflags,
        )
        if res.returncode == 0 and res.stdout.strip():
            parsed = json.loads(res.stdout.strip())
            if isinstance(parsed, int):
                found.add(parsed)
            elif isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, int) and item > 0:
                        found.add(item)
    except Exception:
        pass

    pid_file = str(svc.get("pid_file") or "")
    if not found and pid_file and Path(pid_file).is_file():
        try:
            meta = json.loads(Path(pid_file).read_text(encoding="utf-8-sig"))
            cand = int(meta.get("pid") or meta.get("Pid") or 0)
            if cand > 0:
                verify = subprocess.run(
                    [
                        "powershell.exe",
                        "-NoProfile",
                        "-Command",
                        f"$wp = Get-CimInstance Win32_Process -Filter 'ProcessId={cand}' -ErrorAction SilentlyContinue; "
                        f"if ($wp -and $wp.CommandLine -and $wp.CommandLine.ToLower().Contains('{hint.lower()}')) {{ 'OK' }}",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                    creationflags=creationflags,
                )
                if "OK" in (verify.stdout or ""):
                    found.add(cand)
        except Exception:
            pass

    return sorted(found)


def stop_service(sid: str) -> tuple[int, dict[str, Any]]:
    svc = SERVICES.get(sid)
    if not svc:
        return HTTPStatus.NOT_FOUND, {"ok": False, "error": f"未知服务: {sid}"}

    with SERVICE_LOCKS[sid]:
        busy_checkers = {
            "training": _check_training_busy,
            "comfyui": _check_comfy_busy,
            "pixiv": _check_pixiv_busy,
            "prompt": _check_prompt_busy,
        }
        checker = busy_checkers.get(sid)
        if checker is not None:
            busy, reason = checker()
            if busy:
                return HTTPStatus.CONFLICT, {"ok": False, "error": reason}

        pids = _find_service_pids(svc)
        online, _ = _check_service_health(svc)
        if not pids and not online:
            return HTTPStatus.OK, {
                "ok": True,
                "already_stopped": True,
                "service": _get_service_status(sid),
            }
        if not pids and online:
            return HTTPStatus.CONFLICT, {
                "ok": False,
                "error": f"检测到 {svc['label']} 正在响应，但未能安全匹配其进程 PID，已跳过强杀。",
            }

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        for pid in pids:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                timeout=8.0,
                creationflags=creationflags,
            )

        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            still_online, _ = _check_service_health(svc)
            if not still_online:
                break
            time.sleep(0.25)

        return HTTPStatus.OK, {
            "ok": True,
            "stopped_pids": pids,
            "service": _get_service_status(sid),
        }


def free_comfy_vram() -> tuple[int, dict[str, Any]]:
    online, _ = _check_service_health(SERVICES["comfyui"])
    if not online:
        return HTTPStatus.CONFLICT, {
            "ok": False,
            "error": "图片生成器 (ComfyUI) 当前未运行，无需释放显存。",
        }
    busy, reason = _check_comfy_busy()
    if busy:
        return HTTPStatus.CONFLICT, {"ok": False, "error": reason}
    ok, _ = _http_json(
        "http://127.0.0.1:8188/free",
        method="POST",
        payload={"unload_models": True, "free_memory": True},
        timeout=6.0,
    )
    if not ok:
        return HTTPStatus.BAD_GATEWAY, {
            "ok": False,
            "error": "调用 ComfyUI 释放显存接口失败，请确认当前没有正在阻塞的生图任务。",
        }
    with _gpu_cache_lock:
        _gpu_cache["ts"] = 0.0
    time.sleep(0.25)
    return HTTPStatus.OK, {
        "ok": True,
        "message": "已通知 ComfyUI 卸载模型并释放显存缓存。",
        "status": _collect_all_status(),
    }


def _make_handler(port: int):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    class ConsoleHandler(BaseHTTPRequestHandler):
        server_version = "AnimaConsole/1.0"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _check_host(self) -> bool:
            host = self.headers.get("Host", "")
            if host not in allowed_hosts:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Invalid Host"})
                return False
            return True

        def _check_mutation_auth(self) -> bool:
            if not self._check_host():
                return False
            origin = self.headers.get("Origin", "")
            if origin not in allowed_origins:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Invalid Origin"})
                return False
            token = self.headers.get("X-API-Token", "")
            if not token or not secrets.compare_digest(token, API_TOKEN):
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Invalid API token"})
                return False
            return True

        def _send_bytes(
            self,
            status: int,
            body: bytes,
            content_type: str,
            *,
            extra_csp: str | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "same-origin")
            if extra_csp:
                self.send_header("Content-Security-Policy", extra_csp)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8")

        def _read_json(self) -> dict[str, Any] | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None
            if length < 0 or length > 64 * 1024:
                return None
            raw = self.rfile.read(length) if length else b"{}"
            try:
                obj = json.loads(raw.decode("utf-8"))
                return obj if isinstance(obj, dict) else None
            except ValueError:
                return None

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_host():
                return
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                if not INDEX_PATH.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Missing index.html"})
                    return
                html = INDEX_PATH.read_text(encoding="utf-8").replace("__API_TOKEN__", API_TOKEN)
                csp = (
                    "default-src 'self'; "
                    "script-src 'self' 'unsafe-inline'; "
                    "style-src 'self' 'unsafe-inline'; "
                    "img-src 'self' data:; "
                    "connect-src 'self'; "
                    "frame-src http://127.0.0.1:8188 http://127.0.0.1:8189 http://127.0.0.1:8190 http://127.0.0.1:8191; "
                    "frame-ancestors 'none'; "
                    "base-uri 'none'; "
                    "object-src 'none'"
                )
                self._send_bytes(HTTPStatus.OK, html.encode("utf-8"), "text/html; charset=utf-8", extra_csp=csp)
                return
            if path == "/favicon.ico":
                svg = (
                    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
                    b'<rect width="32" height="32" rx="8" fill="#2c6e49"/>'
                    b'<rect x="9" y="9" width="14" height="14" rx="4" fill="#ffffff"/>'
                    b'</svg>'
                )
                self._send_bytes(HTTPStatus.OK, svg, "image/svg+xml")
                return
            if path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "product": "anima-console", "port": port},
                )
                return
            if path == "/api/status":
                self._send_json(HTTPStatus.OK, _collect_all_status())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_mutation_auth():
                return
            path = self.path.split("?", 1)[0]
            body = self._read_json()
            if body is None:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body"})
                return
            if path == "/api/service/start":
                sid = str(body.get("service", "")).strip()
                status, payload = start_service(sid)
                self._send_json(status, payload)
                return
            if path == "/api/service/stop":
                sid = str(body.get("service", "")).strip()
                status, payload = stop_service(sid)
                self._send_json(status, payload)
                return
            if path == "/api/comfy/free":
                status, payload = free_comfy_vram()
                self._send_json(status, payload)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

    return ConsoleHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Anima Unified Console Server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((HOST, args.port), _make_handler(args.port))
    info = {
        "product": "anima-console",
        "pid": os.getpid(),
        "port": args.port,
        "url": f"http://{HOST}:{args.port}/",
        "started_at": int(time.time()),
    }
    SERVER_INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[anima-console] listening on http://{HOST}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
