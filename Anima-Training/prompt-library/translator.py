"""Background local Qwen translator for prompt-library terms."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import threading
import time


ADAPTER_PATH = Path(__file__).resolve().parent.parent / "training-ui" / "caption_model_adapter.py"
BATCH_SIZE = 30

TRANSLATE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "translations": {
            "type": "array",
            "maxItems": 40,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "index": {"type": "integer"},
                    "zh": {"type": "string"},
                },
                "required": ["index", "zh"],
            },
        }
    },
    "required": ["translations"],
}


def _load_adapter():
    if not ADAPTER_PATH.is_file():
        raise FileNotFoundError(f"未找到本地模型适配器：{ADAPTER_PATH}")
    spec = importlib.util.spec_from_file_location("_prompt_library_qwen_adapter", ADAPTER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pick_model(adapter):
    for key in ("qwen35_9b", "qwen3vl8b"):
        cfg = adapter.MODELS.get(key)
        if cfg and Path(cfg["model"]).is_file() and Path(cfg["mmproj"]).is_file():
            return key, cfg.get("name", key)
    raise FileNotFoundError("未找到本地部署的 Qwen 模型文件（qwen35_9b / qwen3vl8b）。")


def _build_prompt(batch):
    items = [{"index": idx, "en": row["text"]} for idx, row in enumerate(batch)]
    return (
        "你是动漫绘图提示词词典。请把下面英文短标签逐条直译为准确、简短的简体中文词组：\n"
        "- 每条译为最精炼的 2~8 字中文词（例如 black thighhighs -> 黑色过膝袜，open mouth -> 张嘴，looking at viewer -> 看向镜头，mosaic censoring -> 马赛克遮挡）；\n"
        "- 不要解释、不要扩写、不要输出多余字段；\n"
        "- 每条必须原样保留 index，zh 必须是非空简短中文。\n"
        "严格返回符合此 JSON Schema 的对象：\n"
        + json.dumps(TRANSLATE_SCHEMA, separators=(",", ":"))
        + "\n待翻译短词条：\n"
        + json.dumps(items, ensure_ascii=False)
    )


def _parse_response(raw_text, batch_len):
    value = str(raw_text or "").strip().lstrip("\ufeff")
    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", value, re.I | re.S)
    if fence:
        value = fence.group(1).strip()
    obj = json.loads(value)
    rows = obj.get("translations") if isinstance(obj, dict) else None
    if not isinstance(rows, list):
        raise ValueError("翻译返回格式缺少 translations 数组")
    mapped = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        idx = row.get("index")
        zh = str(row.get("zh") or "").strip()
        zh = " ".join(zh.split())[:120]
        if type(idx) is int and 0 <= idx < batch_len and zh:
            mapped[idx] = zh
    return mapped


class TranslatorManager:
    def __init__(self, library, session_factory=None, memory_mode=None):
        self.library = library
        self.session_factory = session_factory
        self.memory_mode = memory_mode
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None
        self._active_session = None
        self._state = {
            "running": False,
            "stopping": False,
            "model": "",
            "memory_mode": None,
            "eco_active": False,
            "gpu_layers": None,
            "context": None,
            "done": 0,
            "total": 0,
            "translated_this_run": 0,
            "message": "",
            "error": "",
            "started_at": None,
            "finished_at": None,
        }

    def status(self):
        with self._lock:
            return dict(self._state)

    def start(self):
        with self._lock:
            if self._state["running"]:
                return {"started": False, "already_running": True, "status": dict(self._state)}
            pending = self.library.untranslated_terms()
            if not pending:
                self._state.update(
                    running=False,
                    stopping=False,
                    done=0,
                    total=0,
                    translated_this_run=0,
                    message="所有词条已有中文释义，无需调用模型。",
                    error="",
                )
                return {"started": False, "nothing_to_do": True, "status": dict(self._state)}
            self._stop_event.clear()
            self._state.update(
                running=True,
                stopping=False,
                model="",
                memory_mode=None,
                eco_active=False,
                gpu_layers=None,
                context=None,
                done=0,
                total=len(pending),
                translated_this_run=0,
                message=f"正在启动本地 Qwen 模型（待翻译 {len(pending)} 条）…",
                error="",
                started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                finished_at=None,
            )
            self._thread = threading.Thread(
                target=self._run,
                args=(pending,),
                name="prompt-qwen-translator",
                daemon=True,
            )
            self._thread.start()
            return {"started": True, "status": dict(self._state)}

    def stop(self, wait=False):
        with self._lock:
            running = self._state["running"]
            if running:
                self._state["stopping"] = True
                self._state["message"] = "正在停止本地翻译并释放显存…"
            self._stop_event.set()
            session = self._active_session
            thread = self._thread
        if session is not None:
            try:
                session.close()
            except Exception:
                pass
        if wait and thread is not None:
            thread.join(timeout=8)
        return self.status()

    def _run(self, pending):
        session = None
        model_key = ""
        try:
            if self.session_factory is not None:
                session, model_key = self.session_factory()
                model_label = model_key
            else:
                adapter = _load_adapter()
                model_key, model_label = _pick_model(adapter)
                session = adapter.ModelSession(
                    model_key,
                    port=8193,
                    context=2048,
                    thinking=False,
                    vision_gpu=False,
                    memory_mode=self.memory_mode,
                )
            with self._lock:
                self._active_session = session
                self._state.update(model=model_label, message=f"正在加载 {model_label}…")
            session.start()
            plan = getattr(session, "runtime_plan", None) or {}
            with self._lock:
                self._state.update(
                    memory_mode=plan.get("memory_mode"),
                    eco_active=bool(plan.get("eco_active", False)),
                    gpu_layers=plan.get("gpu_layers"),
                    context=plan.get("context", getattr(session, "context", None)),
                    message=f"已加载 {model_label}，开始批量翻译（0/{len(pending)}）…",
                )

            processed = 0
            saved_total = 0
            for offset in range(0, len(pending), BATCH_SIZE):
                if self._stop_event.is_set():
                    break
                batch = pending[offset : offset + BATCH_SIZE]
                prompt = _build_prompt(batch)
                mapped = {}
                for attempt in (1, 2):
                    if self._stop_event.is_set():
                        break
                    try:
                        resp = session.infer([], prompt, max_tokens=768, json_schema=TRANSLATE_SCHEMA)
                        metrics = resp.get("metrics") if isinstance(resp, dict) else None
                        if isinstance(metrics, dict):
                            with self._lock:
                                if "memory_mode" in metrics:
                                    self._state["memory_mode"] = metrics.get("memory_mode")
                                if "eco_active" in metrics:
                                    self._state["eco_active"] = bool(metrics.get("eco_active"))
                                if "gpu_layers" in metrics:
                                    self._state["gpu_layers"] = metrics.get("gpu_layers")
                                if "context" in metrics:
                                    self._state["context"] = metrics.get("context")
                        mapped = _parse_response(resp.get("text", ""), len(batch))
                        break
                    except Exception as exc:
                        # Yield immediately on GPU contention or stop request
                        if self._stop_event.is_set() or getattr(exc, "code", None) == "gpu_busy":
                            raise
                        if attempt == 2:
                            mapped = {}
                if self._stop_event.is_set():
                    break
                rows_to_save = [
                    {"normalized": batch[idx]["normalized"], "zh_text": zh}
                    for idx, zh in mapped.items()
                ]
                if rows_to_save:
                    self.library.save_translations(rows_to_save, source="qwen", model=model_key)
                    saved_total += len(rows_to_save)
                processed += len(batch)
                with self._lock:
                    self._state.update(
                        done=processed,
                        translated_this_run=saved_total,
                        message=f"{model_label} 翻译中：{processed}/{len(pending)}（已写入 {saved_total} 条）",
                    )

            with self._lock:
                stopped = self._stop_event.is_set()
                self._state.update(
                    running=False,
                    stopping=False,
                    finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    message=(
                        f"已停止翻译，本次已保存 {saved_total} 条并释放显存。"
                        if stopped
                        else f"本地翻译完成：处理 {processed} 条，已保存 {saved_total} 条中文释义并释放显存。"
                    ),
                )
        except Exception as exc:
            msg = str(exc)
            lower_msg = msg.lower()
            if (
                getattr(exc, "code", None) == "gpu_busy"
                or "gpu_busy" in lower_msg
                or "busy" in lower_msg
                or "active task" in lower_msg
                or "2.5 gib" in lower_msg
                or "occupied after freeing idle comfy cache" in lower_msg
            ):
                friendly = "显卡正在执行训练或生图任务，本地翻译已跳过并让出显存（已翻进度已保存）。"
            else:
                friendly = f"本地翻译中断：{msg[:220]}"
            with self._lock:
                self._state.update(
                    running=False,
                    stopping=False,
                    error=friendly,
                    message=friendly,
                    finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                )
        finally:
            with self._lock:
                self._active_session = None
            if session is not None:
                try:
                    session.close()
                except Exception:
                    pass

