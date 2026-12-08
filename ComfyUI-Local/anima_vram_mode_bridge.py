"""Runtime zero-restart VRAM mode hot-switcher for Anima Local Studio (ComfyUI 0.46+).

Exposes loopback-only GET/POST /anima/vram_mode on ComfyUI's PromptServer so
switching between Standard (fast/safe) and 6.5 GB Economy (eco) mode takes <20ms
with zero ComfyUI process restart and zero canvas/workflow state loss.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import threading

from aiohttp import web
import comfy.model_management as mm
from server import PromptServer

try:
    import comfy_aimdo.control as aimdo_ctrl
except Exception:  # pragma: no cover
    aimdo_ctrl = None

_LOCK = threading.Lock()
_VALID_MODES = ("fast", "safe", "eco")
_GPU_8GB_THRESHOLD_MIB = 8704
# Target ComfyUI own VBAR/model ceiling in Eco Mode (~5000 MiB) so adding
# ~1100-1350 MiB Windows desktop + browser stays around ~6.1-6.45 GiB whole-GPU.
_ECO_COMFY_BUDGET_MIB = 5000
_MIN_ECO_FREE_MIB = 1950

_DEFAULT_DISABLE_SMART = bool(getattr(mm, "DISABLE_SMART_MEMORY", False))
_DEFAULT_EXTRA_RESERVED = int(getattr(mm, "EXTRA_RESERVED_VRAM", 400 * 1024 * 1024))
_DEFAULT_AIMDO_HEADROOM = 0
if aimdo_ctrl is not None:
    try:
        _DEFAULT_AIMDO_HEADROOM = max(0, int(aimdo_ctrl.get_simple_vram_headroom()))
    except Exception:
        _DEFAULT_AIMDO_HEADROOM = 0

_CURRENT_MODE = "fast"


def _total_vram_mib() -> int:
    try:
        total_bytes = int(mm.get_total_memory(mm.get_torch_device()))
        return max(0, total_bytes // (1024 * 1024))
    except Exception:
        return 0


def _find_training_config() -> Path | None:
    here = Path(__file__).resolve()
    # custom_nodes/anima_vram_mode_bridge.py -> ComfyUI -> ComfyUI_windows_portable -> ComfyUI-Local -> repo root
    for parent in here.parents:
        candidate = parent / "Anima-Training" / "training-ui" / "config.json"
        if candidate.is_file():
            return candidate
    return None


def _read_initial_mode() -> str:
    env_mode = str(os.environ.get("ANIMA_MEMORY_MODE") or "").strip().lower()
    if env_mode in _VALID_MODES:
        return env_mode
    cfg_path = _find_training_config()
    if cfg_path is not None:
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                saved = str((raw.get("settings") or {}).get("memory_mode") or "").strip().lower()
                if saved in _VALID_MODES:
                    return saved
        except Exception:
            pass
    total_mib = _total_vram_mib()
    if 0 < total_mib <= _GPU_8GB_THRESHOLD_MIB:
        return "eco"
    return "fast"


def _queue_is_idle() -> bool:
    inst = getattr(PromptServer, "instance", None)
    pq = getattr(inst, "prompt_queue", None)
    if pq is None:
        return True
    try:
        running, pending = pq.get_current_queue()
        return not running and not pending
    except Exception:
        return False


def apply_vram_mode(mode: str, *, unload_if_idle: bool = True) -> dict:
    global _CURRENT_MODE
    clean = str(mode or "").strip().lower()
    if clean not in _VALID_MODES:
        raise ValueError(f"Unsupported memory_mode: {mode}")

    with _LOCK:
        total_mib = _total_vram_mib()
        eco_active = clean == "eco"
        unloaded = False

        if eco_active:
            if total_mib > 0:
                keep_free_mib = max(_MIN_ECO_FREE_MIB, total_mib - _ECO_COMFY_BUDGET_MIB)
            else:
                keep_free_mib = 2200
            keep_free_bytes = int(keep_free_mib * 1024 * 1024)
            mm.DISABLE_SMART_MEMORY = True
            mm.EXTRA_RESERVED_VRAM = keep_free_bytes
            if aimdo_ctrl is not None:
                try:
                    aimdo_ctrl.set_simple_vram_headroom(keep_free_bytes)
                except Exception as exc:
                    logging.warning("[anima-vram-bridge] set_simple_vram_headroom failed: %s", exc)
            if unload_if_idle and _queue_is_idle():
                try:
                    mm.unload_all_models()
                    mm.soft_empty_cache(True)
                    unloaded = True
                except Exception:
                    pass
        else:
            mm.DISABLE_SMART_MEMORY = _DEFAULT_DISABLE_SMART
            mm.EXTRA_RESERVED_VRAM = _DEFAULT_EXTRA_RESERVED
            if aimdo_ctrl is not None:
                try:
                    aimdo_ctrl.set_simple_vram_headroom(_DEFAULT_AIMDO_HEADROOM)
                except Exception as exc:
                    logging.warning("[anima-vram-bridge] reset simple_vram_headroom failed: %s", exc)

        _CURRENT_MODE = clean
        aimdo_headroom_bytes = 0
        if aimdo_ctrl is not None:
            try:
                aimdo_headroom_bytes = int(aimdo_ctrl.get_simple_vram_headroom())
            except Exception:
                aimdo_headroom_bytes = 0

        return {
            "ok": True,
            "memory_mode": _CURRENT_MODE,
            "eco_active": eco_active,
            "total_vram_mib": total_mib,
            "disable_smart_memory": bool(mm.DISABLE_SMART_MEMORY),
            "extra_reserved_mib": round(int(mm.EXTRA_RESERVED_VRAM) / (1024 * 1024), 1),
            "simple_vram_headroom_mib": round(aimdo_headroom_bytes / (1024 * 1024), 1),
            "unloaded_idle_models": unloaded,
            "hot_switched": True,
        }


def _is_loopback(request: web.Request) -> bool:
    peer = str(request.remote or "").strip()
    return peer in {"127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost"}


def _register_routes() -> None:
    inst = getattr(PromptServer, "instance", None)
    if inst is None:
        return

    @inst.routes.get("/anima/vram_mode")
    async def get_anima_vram_mode(request: web.Request) -> web.Response:
        if not _is_loopback(request):
            return web.json_response({"ok": False, "error": "Loopback only"}, status=403)
        aimdo_headroom_bytes = 0
        if aimdo_ctrl is not None:
            try:
                aimdo_headroom_bytes = int(aimdo_ctrl.get_simple_vram_headroom())
            except Exception:
                aimdo_headroom_bytes = 0
        return web.json_response({
            "ok": True,
            "memory_mode": _CURRENT_MODE,
            "eco_active": _CURRENT_MODE == "eco",
            "total_vram_mib": _total_vram_mib(),
            "disable_smart_memory": bool(mm.DISABLE_SMART_MEMORY),
            "extra_reserved_mib": round(int(mm.EXTRA_RESERVED_VRAM) / (1024 * 1024), 1),
            "simple_vram_headroom_mib": round(aimdo_headroom_bytes / (1024 * 1024), 1),
        })

    @inst.routes.post("/anima/vram_mode")
    async def post_anima_vram_mode(request: web.Request) -> web.Response:
        if not _is_loopback(request):
            return web.json_response({"ok": False, "error": "Loopback only"}, status=403)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)
        mode = str((body or {}).get("memory_mode") or "").strip().lower()
        if mode not in _VALID_MODES:
            return web.json_response({"ok": False, "error": "Invalid memory_mode"}, status=400)
        state = apply_vram_mode(mode, unload_if_idle=True)
        logging.info(
            "[anima-vram-bridge] Hot-switched ComfyUI VRAM mode -> %s (eco=%s, headroom=%s MiB, disable_smart=%s)",
            state["memory_mode"],
            state["eco_active"],
            state["simple_vram_headroom_mib"],
            state["disable_smart_memory"],
        )
        return web.json_response(state)


try:
    _register_routes()
    _init_state = apply_vram_mode(_read_initial_mode(), unload_if_idle=False)
    logging.info(
        "[anima-vram-bridge] Initialized ComfyUI VRAM mode=%s (eco=%s, headroom=%s MiB)",
        _init_state["memory_mode"],
        _init_state["eco_active"],
        _init_state["simple_vram_headroom_mib"],
    )
except Exception as _exc:
    logging.warning("[anima-vram-bridge] Initialization skipped: %s", _exc)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

