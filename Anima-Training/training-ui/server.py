"""Loopback-only Anima training UI. All GPU/ONNX work runs in a child process."""
from __future__ import annotations

import argparse
import ctypes
from collections import OrderedDict
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse, quote
import uuid

from PIL import Image, ImageOps

APP = Path(__file__).resolve().parent
ROOT = APP.parent
PYTHON = ROOT / "python" / "python.exe"
COMFY = ROOT.parent / "ComfyUI-Local" / "ComfyUI_windows_portable" / "ComfyUI"
LORA_DIR = COMFY / "models" / "loras"
sys.path.insert(0, str(APP))
from lora_inspection import inspect_lora, list_loras, resolve_lora
from caption_profiles import get_review_profile
from filename_tags import build_filename_tag_context
from caption_guard import GUARD_VERSION, assess_caption, admission_for_caption, validate_guard, evidence_is_valid
from training_engine import (BAD_LOSS, MEMORY_MODES, OOM_PATTERN, default_memory_mode,
                             find_job_checkpoints, gpu_memory_info_mib,
                             install_recovery_checkpoint)

HYBRID_FIELDS = ("hybrid_version", "filename_tags_confirmed", "source_tag_decisions", "visual_tag_candidates", "character_tags", "detail_phrases",
                 "hybrid_attention_flags", "short_caption", "detail_caption", "hybrid_original_notes", "hybrid_rejected")


def hybrid_provenance(data, stored=False):
    """Bound UI audit metadata without changing the actual training caption."""
    prefix = "ai_" if stored else ""
    def strings(key, limit, length=200):
        value = data.get(prefix + key, [])
        return [text[:length] for text in value[:limit] if isinstance(text, str)] if isinstance(value, list) else []

    source_decisions = []
    decisions = data.get(prefix + "source_tag_decisions", [])
    if isinstance(decisions, list):
        for row in decisions[:32]:
            if (not isinstance(row, dict) or not isinstance(row.get("raw"), str) or
                    type(row.get("accepted")) is not bool):
                continue
            index = row.get("index")
            if type(index) is not int or not 0 <= index < 10000:
                continue
            kind = row.get("kind")
            kind = kind if isinstance(kind, str) and kind in {"visual", "identity", "nonvisual", "uncertain", "unclassified"} else "unclassified"
            value = {"index": index, "raw": row["raw"][:120],
                     "canonical": row.get("canonical", "")[:200] if isinstance(row.get("canonical", ""), str) else "",
                     "kind": kind, "accepted": row["accepted"],
                     "reason": str(row.get("reason", ""))[:120]}
            for key, length in (("observation", 600), ("match_type", 80)):
                if isinstance(row.get(key), str):
                    value[key] = row[key][:length]
            reasons = row.get("guard_reasons")
            if isinstance(reasons, list):
                value["guard_reasons"] = [{"code": str(reason.get("code", ""))[:100],
                    "message": str(reason.get("message", ""))[:200]} for reason in reasons[:10] if isinstance(reason, dict)]
            source_decisions.append(value)

    version = data.get(prefix + "hybrid_version")
    if not isinstance(version, str) or not version.strip():
        values = ({"filename_tags_confirmed": strings("filename_tags_confirmed", 32, 120)}
                  if prefix + "filename_tags_confirmed" in data else {})
        if prefix + "source_tag_decisions" in data:
            values["source_tag_decisions"] = source_decisions
        return values

    values = {"hybrid_version": version[:128], "filename_tags_confirmed": strings("filename_tags_confirmed", 32, 120),
              "character_tags": strings("character_tags", 20, 120),
              "detail_phrases": strings("detail_phrases", 60, 120),
              "hybrid_attention_flags": strings("hybrid_attention_flags", 10),
              "visual_tag_candidates": [], "hybrid_rejected": [], "source_tag_decisions": source_decisions}
    for key in ("short_caption", "detail_caption", "hybrid_original_notes"):
        text = data.get(prefix + key, "")
        values[key] = text[:6000] if isinstance(text, str) else ""
    candidates = data.get(prefix + "visual_tag_candidates", [])
    if isinstance(candidates, list):
        for row in candidates[:32]:
            if not isinstance(row, dict) or not isinstance(row.get("tag"), str):
                continue
            score = row.get("score")
            if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
                continue
            values["visual_tag_candidates"].append({"tag": row["tag"][:120], "score": float(score),
                "group": str(row.get("group", ""))[:80], "confidence": str(row.get("confidence", "candidate"))[:40]})
    rejected = data.get(prefix + "hybrid_rejected", [])
    if isinstance(rejected, list):
        for row in rejected[:60]:
            if isinstance(row, dict):
                values["hybrid_rejected"].append({key: str(row.get(key, ""))[:200] for key in ("text", "reason", "source")})
    return values
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
TERMINAL = {"completed", "failed", "cancelled"}
HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
REVIEW_METRICS = ("review_quality", "review_engine", "review_batch_size", "peak_vram_mb",
                  "images_per_minute", "model_load_seconds", "generated_tokens", "failed",
                  "oom_fallbacks", "vram_target_mb", "allocator_limit_mb", "outside_vram_mb")
CAPTION_MODELS = {"qwen3vl8b", "qwen35_9b", "legacy2b"}


def local_now():
    return datetime.now(timezone(timedelta(hours=8)))


def atomic_json(path, value):
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return default


def validate_trigger(value):
    value = str(value).strip()
    if not value or len(value) > 80 or any(c in value for c in ",\r\n\x00"):
        raise ValueError("触发词请填写 1–80 个字符，不要包含逗号或换行。")
    return value


def caption_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def image_signature(path):
    path = Path(path)
    before = path.stat()
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    stat = path.stat()
    if (before.st_size, before.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        raise ValueError("计算图片校验值期间文件发生变化，请重新读取。")
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest}


def history_image_matches(previous, current):
    """Retain stat-only legacy audit history; never use this for AI admission."""
    if previous == current:
        return True
    return (isinstance(previous, dict) and set(previous) == {"size", "mtime_ns"} and
            isinstance(current, dict) and "sha256" in current and
            type(previous.get("size")) is int and type(previous.get("mtime_ns")) is int and
            previous["size"] >= 0 and previous["mtime_ns"] >= 0 and
            previous["size"] == current.get("size") and previous["mtime_ns"] == current.get("mtime_ns"))


def effective_result_evidence(result):
    """Recheck stored candidate disagreements without rewriting a result or facts."""
    evidence = deepcopy(result.get("evidence"))
    observation, candidates = result.get("blind_observation"), result.get("visual_tag_candidates")
    if not evidence_is_valid(evidence) or not isinstance(observation, dict) or not isinstance(candidates, list):
        return evidence
    if any(not isinstance(observation.get(key), list) or
           any(not isinstance(value, str) for value in observation[key]) for key in ("character_tags", "detail_phrases")):
        return evidence
    existing = evidence.get("candidate_conflicts", [])
    if not isinstance(existing, list) or any(not isinstance(row, dict) or not isinstance(row.get("code"), str)
                                           or not isinstance(row.get("message"), str) for row in existing):
        return evidence  # Malformed evidence must not be repaired into a machine pass.
    candidates = [row for row in candidates[:64] if isinstance(row, dict) and isinstance(row.get("tag"), str)]
    # This module only defines functions on import; GPU/model imports are lazy.
    from guarded_caption_worker import candidate_engine_conflicts
    conflicts = candidate_engine_conflicts(observation, candidates)
    merged = {row["code"]: row for row in existing}
    for row in conflicts:
        merged.setdefault(row["code"], row)
    if merged or "candidate_conflicts" in evidence:
        evidence["candidate_conflicts"] = list(merged.values())
    return evidence


def assess_result_caption(result, caption, signature):
    return assess_caption(caption, signature, evidence=effective_result_evidence(result),
                          engine=result.get("review_engine", ""), origin="ai")


def worker_image(item, filename_tag_context=None):
    path = Path(item["path"])
    source = path.with_suffix(".txt")
    raw = source.read_bytes() if source.is_file() else b""
    result = {"id": item["id"], "path": item["path"], "caption": raw.decode("utf-8-sig"),
            "source_caption_hash": hashlib.sha256(raw).hexdigest(), "image_signature": image_signature(path),
            "original_caption": item.get("original_caption", "")}
    if isinstance(item.get("caption_guard"), dict):
        result["caption_guard"] = item["caption_guard"]
    if filename_tag_context is not None:
        result["filename_tag_context"] = filename_tag_context
    return result


def _pid_alive(pid):
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == 259
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)


class AppState:
    def __init__(self):
        self.lock = threading.RLock()
        self.token = secrets.token_urlsafe(32)
        _, self.gpu_total_mib = gpu_memory_info_mib()
        self.recommended_memory_mode = default_memory_mode(self.gpu_total_mib)
        self.config = read_json(APP / "config.json", {})
        saved_settings = self.config.get("settings", {})
        if not isinstance(saved_settings, dict):
            saved_settings = {}
        self.settings = {"steps": 300, "trigger": "mystyle", "memory_mode": self.recommended_memory_mode,
                         "require_reviewed": False,
                         "training_mode": "new", "resume_lora": "", "learning_rate": 0.0001,
                         "review_quality": "detailed", "use_filename_tags": True, "caption_model": "qwen35_9b"}
        self.settings.update(saved_settings)
        if self.settings.get("memory_mode") not in MEMORY_MODES:
            self.settings["memory_mode"] = self.recommended_memory_mode
        if self.settings.get("review_quality") not in {"fast", "detailed"}:
            self.settings["review_quality"] = "detailed"
        if type(self.settings.get("use_filename_tags")) is not bool:
            self.settings["use_filename_tags"] = True
        if self.settings.get("caption_model") not in CAPTION_MODELS:
            self.settings["caption_model"] = "qwen35_9b"
        self._config_mtime_ns = (APP / "config.json").stat().st_mtime_ns if (APP / "config.json").is_file() else None
        self.dataset = None
        self.images = {}
        self.revision = 0
        self.job = None
        self.external_job_id = None
        self.process = None
        self.thumbnail_cache = OrderedDict()
        self.recent = self.config.get("recent", [])[:10]
        self.dataset_meta = self.config.get("dataset_meta", {})
        self.reviews = read_json(APP / "image-reviews.json", {})
        self.lora_cache = []
        self.lora_signature = None
        self.filename_tag_cache = {}
        self.proposal_action = None
        self.batch_preview = None
        self.recovery_cache = []
        self.recovery_signature = None
        self._reconcile_interrupted_jobs()
        # Reopening the UI never starts a job or silently selects an old dataset.

    def save_config(self):
        cfg_path = APP / "config.json"
        atomic_json(cfg_path, {"settings": self.settings, "recent": self.recent,
                               "dataset_meta": self.dataset_meta})
        try:
            self._config_mtime_ns = cfg_path.stat().st_mtime_ns
        except OSError:
            pass

    def _sync_external_config(self):
        cfg_path = APP / "config.json"
        try:
            if not cfg_path.is_file():
                return
            mtime_ns = cfg_path.stat().st_mtime_ns
            if mtime_ns == self._config_mtime_ns:
                return
            raw = read_json(cfg_path, {})
            self._config_mtime_ns = mtime_ns
            ext_mode = (raw.get("settings") or {}).get("memory_mode") if isinstance(raw, dict) else None
            if ext_mode in MEMORY_MODES:
                self.settings["memory_mode"] = ext_mode
        except OSError:
            pass

    def update_settings(self, data):
        mode_changed = None
        if "memory_mode" in data:
            mode = data.get("memory_mode")
            if mode not in MEMORY_MODES:
                raise ValueError("请选择有效的显存模式。")
            self.settings["memory_mode"] = mode
            mode_changed = mode
        if "caption_model" in data:
            model = data.get("caption_model")
            if model not in CAPTION_MODELS:
                raise ValueError("请选择有效的描述模型。")
            self.settings["caption_model"] = model
        if "review_quality" in data:
            quality = data.get("review_quality")
            if quality not in {"fast", "detailed"}:
                raise ValueError("请选择有效的描述模式。")
            self.settings["review_quality"] = quality
        if "use_filename_tags" in data:
            flag = data.get("use_filename_tags")
            if type(flag) is not bool:
                raise ValueError("文件名标签开关必须为布尔值。")
            self.settings["use_filename_tags"] = flag
        self.save_config()
        if mode_changed is not None:
            def _notify_comfy(m):
                try:
                    from urllib.request import Request, urlopen
                    req = Request(
                        "http://127.0.0.1:8188/anima/vram_mode",
                        data=json.dumps({"memory_mode": m}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(req, timeout=1.0) as resp:
                        resp.read()
                except Exception:
                    pass
            threading.Thread(target=_notify_comfy, args=(mode_changed,), daemon=True).start()
        return {"ok": True, "settings": dict(self.settings)}

    def save_reviews(self):
        atomic_json(APP / "image-reviews.json", self.reviews)

    def available_loras(self, force=False):
        signature = []
        if LORA_DIR.is_dir():
            for path in sorted(LORA_DIR.rglob("*.safetensors")):
                try:
                    stat = path.stat()
                    sidecar = path.with_suffix(".training.json")
                    sidecar_stamp = sidecar.stat().st_mtime_ns if sidecar.is_file() else None
                    signature.append((str(path), stat.st_size, stat.st_mtime_ns, sidecar_stamp))
                except OSError:
                    continue
        if force or signature != self.lora_signature:
            self.lora_cache = list_loras(LORA_DIR)
            self.lora_signature = signature
        return self.lora_cache

    def filename_tag_context(self, item, enabled=None, refresh=False):
        """Reuse extracted metadata between UI polls; jobs refresh their candidates."""
        enabled = self.settings["use_filename_tags"] if enabled is None else enabled
        if type(enabled) is not bool:
            raise ValueError("文件名标签开关必须为布尔值。")
        if not enabled:
            return build_filename_tag_context(item["path"], False)
        key = str(item["path"])
        cached = self.filename_tag_cache.get(key)
        if cached and not refresh:
            context, signature = cached
            source_path = context.get("source_path")
            if not source_path:
                return context
            try:
                stat = Path(source_path).stat()
                if (stat.st_size, stat.st_mtime_ns) == signature:
                    return context
            except OSError:
                pass
        context = build_filename_tag_context(item["path"], True)
        signature = None
        if context.get("source_path"):
            try:
                stat = Path(context["source_path"]).stat()
                signature = (stat.st_size, stat.st_mtime_ns)
            except OSError:
                pass
        self.filename_tag_cache[key] = (context, signature)
        return context

    @staticmethod
    def filename_context_matches(previous, current):
        return (isinstance(previous, dict) and type(previous.get("enabled")) is bool and
                previous.get("enabled") == current.get("enabled") and
                previous.get("fingerprint") == current.get("fingerprint"))

    @staticmethod
    def _review_image_sha256(record):
        if not isinstance(record, dict):
            return ""
        for holder in (
            record.get("reviewed_image"),
            record.get("ai_image"),
            (record.get("caption_guard") or {}).get("image_signature") if isinstance(record.get("caption_guard"), dict) else None,
            (record.get("ai_proposal") or {}).get("image_signature") if isinstance(record.get("ai_proposal"), dict) else None,
        ):
            if isinstance(holder, dict):
                sha = holder.get("sha256")
                if isinstance(sha, str) and len(sha) == 64:
                    return sha
        return ""

    def _rebind_moved_review(self, item_id, path_str, active_ids):
        if item_id in self.reviews:
            return False
        sig = image_signature(path_str)
        sha = sig.get("sha256", "")
        if not sha:
            return False
        matches = [
            key for key, rec in self.reviews.items()
            if key not in active_ids and self._review_image_sha256(rec) == sha
        ]
        if len(matches) == 1:
            self.reviews[item_id] = self.reviews.pop(matches[0])
            return True
        return False

    def decorate_image(self, item, use_filename_tags=None):
        metadata = self.reviews.get(item["id"], {})
        digest = caption_hash(item["caption"])
        signature = image_signature(item["path"])
        target_engine = get_review_profile(self.settings["review_quality"])["engine_id"] + ":" + self.settings["caption_model"]
        target_context = self.filename_tag_context(item, use_filename_tags)
        previous_context = metadata.get("ai_filename_tag_context")
        filename_stale = not self.filename_context_matches(previous_context, target_context)
        flags = metadata.get("ai_attention_flags", [])
        flags = [flag[:200] for flag in flags[:10] if isinstance(flag, str)] if isinstance(flags, list) else []
        guard = admission_for_caption(item["caption"], signature, metadata)
        valid, reasons = validate_guard(guard, item["caption"], signature)
        historical_image_matches = history_image_matches(metadata.get("ai_image"), signature)
        legacy_ai_binding = bool(historical_image_matches and metadata.get("ai_image") != signature)
        item.update(caption_hash=digest,
                    image_version=hashlib.sha256(f"{signature['size']}:{signature['mtime_ns']}:{signature['sha256']}".encode("ascii")).hexdigest(),
                    reviewed=bool(item["caption"].strip() and valid and guard.get("status") == "human_verified" and
                                  metadata.get("reviewed_hash") == digest),
                    ai_reviewed=bool(metadata.get("ai_caption") and not metadata.get("ai_stale") and
                                     historical_image_matches),
                    original_caption=metadata.get("original_caption", ""),
                    ai_caption=metadata.get("ai_caption", ""), ai_notes=metadata.get("ai_notes", ""),
                    ai_manually_edited=bool(metadata.get("ai_caption") and digest != caption_hash(metadata["ai_caption"])),
                    ai_error=metadata.get("ai_error", ""),
                    ai_review_quality=metadata.get("ai_review_quality", ""),
                    ai_review_engine=metadata.get("ai_review_engine", ""),
                    ai_caption_model=metadata.get("ai_caption_model", ""),
                    ai_legacy_image_binding=legacy_ai_binding,
                    ai_attention_flags=flags,
                    ai_filename_tag_context=previous_context if isinstance(previous_context, dict) else None,
                    ai_filename_tags_considered=metadata.get("ai_filename_tags_considered", 0),
                    filename_tag_context=target_context)
        item["ai_filename_tags_stale"] = bool(item["ai_reviewed"] and filename_stale)
        item["ai_needs_upgrade"] = bool(item["ai_reviewed"] and
            (legacy_ai_binding or item["ai_review_engine"] != target_engine or filename_stale))
        source = Path(item["path"]).with_suffix(".txt")
        raw = source.read_bytes() if source.is_file() else b""
        item["source_caption_hash"] = hashlib.sha256(raw).hexdigest()
        item.update(caption_guard=guard, train_ready=bool(valid), train_block_reasons=reasons)
        proposal = metadata.get("ai_proposal")
        item["ai_proposal"] = None
        if isinstance(proposal, dict) and isinstance(proposal.get("result"), dict):
            result = proposal["result"]
            proposed_caption = result.get("caption", "")
            proposal_guard = assess_result_caption(result, proposed_caption, proposal.get("image_signature"))
            stale = (proposal.get("source_caption_hash") != item["source_caption_hash"] or
                     proposal.get("image_signature") != signature)
            item["ai_proposal"] = {"caption": proposed_caption, "guard": proposal_guard,
                "source_caption_hash": proposal.get("source_caption_hash", ""),
                "image_signature": proposal.get("image_signature"), "image_version": item["image_version"],
                "created_at": proposal.get("created_at", ""), "job_id": proposal.get("job_id", ""),
                "stale": stale, "notes": str(result.get("notes", ""))[:2000],
                "result": {**result, "evidence": proposal_guard.get("evidence") or effective_result_evidence(result)}}
        hybrid = hybrid_provenance(metadata, stored=True)
        for key in HYBRID_FIELDS:
            item["ai_" + key] = hybrid.get(key, "" if key in {"hybrid_version", "short_caption", "detail_caption", "hybrid_original_notes"} else [])
        if metadata.get("ai_image") and not historical_image_matches:
            item.update(original_caption="", ai_caption="", ai_notes="", ai_manually_edited=False,
                        ai_attention_flags=[], ai_needs_upgrade=False)
            for key in HYBRID_FIELDS:
                item["ai_" + key] = "" if key in {"hybrid_version", "short_caption", "detail_caption", "hybrid_original_notes"} else []

    def _sync_external_job(self):
        if self.process is not None:
            return
        jobs_root = APP / "jobs"
        if not jobs_root.is_dir():
            return
        job_keys = ("status", "progress", "message", "log_tail", "output", "workflow", "workflow_name",
                    "processed", "training_mode", "parent_lora", "added_steps", "cumulative_steps",
                    "provenance", "trainer_pid", "retained_blocks", "blocks_to_swap", "optimizer_type") + REVIEW_METRICS
        if self.external_job_id:
            job_dir = jobs_root / self.external_job_id
            worker_state = read_json(job_dir / "status.json", {})
            if isinstance(worker_state, dict) and worker_state:
                request = read_json(job_dir / "request.json", {})
                kind = str(request.get("type") or (self.job or {}).get("type") or "train")
                if kind == "resume_train":
                    kind = "train"
                synced = {"id": self.external_job_id, "type": kind, "status": "running", "progress": 0,
                          "message": "正在同步后台任务…", "log_tail": []}
                for key in job_keys:
                    if key in worker_state:
                        synced[key] = worker_state[key]
                if synced.get("status") not in TERMINAL and not _pid_alive(synced.get("trainer_pid")):
                    self._mark_job_interrupted(job_dir, worker_state)
                    updated = read_json(job_dir / "status.json", synced)
                    for key in job_keys:
                        if key in updated:
                            synced[key] = updated[key]
                    synced["status"] = "failed"
                self.job = synced
                return
        if self.job is not None and self.job.get("status") not in TERMINAL:
            return
        for job_dir in sorted(jobs_root.iterdir(), reverse=True):
            if not job_dir.is_dir() or job_dir.is_symlink():
                continue
            worker_state = read_json(job_dir / "status.json", {})
            if not isinstance(worker_state, dict) or worker_state.get("status") in TERMINAL:
                continue
            if worker_state.get("status") != "running" or not _pid_alive(worker_state.get("trainer_pid")):
                continue
            request = read_json(job_dir / "request.json", {})
            kind = str(request.get("type") or "train")
            if kind == "resume_train":
                kind = "train"
            synced = {"id": job_dir.name, "type": kind, "status": "running", "progress": 0,
                      "message": "正在同步后台任务…", "log_tail": []}
            for key in job_keys:
                if key in worker_state:
                    synced[key] = worker_state[key]
            self.external_job_id = job_dir.name
            self.job = synced
            return

    def _job_log_tail(self, job_dir, limit=20):
        logs = sorted(job_dir.glob("blocks_*/training.log"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
        for candidate in [*logs, job_dir / "worker.log"]:
            if candidate.is_file() and candidate.stat().st_size > 0:
                try:
                    return candidate.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]
                except OSError:
                    continue
        return []

    def _mark_job_interrupted(self, job_dir, status_data=None):
        status_path = job_dir / "status.json"
        if not isinstance(status_data, dict):
            status_data = read_json(status_path, {})
        if not isinstance(status_data, dict) or not status_data:
            return False
        if status_data.get("status") in TERMINAL:
            return False
        tail = status_data.get("log_tail") or self._job_log_tail(job_dir, 25)
        tail_text = "\n".join(str(line) for line in tail)
        oom = bool(OOM_PATTERN.search(tail_text))
        nonfinite = bool(BAD_LOSS.search(tail_text))
        if not oom:
            for tlog in job_dir.glob("blocks_*/training.log"):
                try:
                    chunk = tlog.read_text(encoding="utf-8", errors="replace")[-65536:]
                    if OOM_PATTERN.search(chunk):
                        oom = True
                    if BAD_LOSS.search(chunk):
                        nonfinite = True
                except OSError:
                    pass
        completed = status_data.get("completed_steps") or 0
        planned = status_data.get("added_steps") or read_json(job_dir / "training.json", {}).get("steps") or "?"
        reason = "显存不足导致中断" if oom else "数值溢出 (NaN/Inf)" if nonfinite else "训练进程意外中断"
        status_data.update(
            status="failed",
            interrupted=True,
            oom_detected=oom,
            log_tail=tail[-35:] if isinstance(tail, list) else [],
            message=f"{reason}（停在第 {completed}/{planned} 步）。可在下方恢复检查点或重设参数后重试。",
        )
        atomic_json(status_path, status_data)
        self.recovery_signature = None
        return True

    def _reconcile_interrupted_jobs(self):
        jobs_root = APP / "jobs"
        if not jobs_root.is_dir():
            return
        now_ts = time.time()
        for job_dir in sorted(jobs_root.iterdir(), reverse=True)[:30]:
            if not job_dir.is_dir() or job_dir.is_symlink():
                continue
            if self.process is not None and self.job and self.job.get("id") == job_dir.name:
                continue
            status_path = job_dir / "status.json"
            if not status_path.is_file():
                continue
            data = read_json(status_path, {})
            if not isinstance(data, dict) or data.get("status") not in {"running", "starting", "preparing", "queued", "cancelling"}:
                continue
            pid = data.get("trainer_pid")
            if pid and _pid_alive(pid):
                continue
            try:
                stale_no_pid = (not pid) and (now_ts - status_path.stat().st_mtime > 30)
            except OSError:
                stale_no_pid = False
            if pid or stale_no_pid:
                self._mark_job_interrupted(job_dir, data)

    def recoverable_jobs(self, force=False):
        jobs_root = APP / "jobs"
        if not jobs_root.is_dir():
            return []
        self._reconcile_interrupted_jobs()
        dirs = sorted((d for d in jobs_root.iterdir() if d.is_dir() and not d.is_symlink()), reverse=True)[:30]
        sig = []
        for d in dirs:
            parts = [d.name]
            for rel in ("status.json", "installed.json", "result.json", "recovery_dismissed.flag", "recovery_exports.json"):
                p = d / rel
                try:
                    st = p.stat()
                    parts.append((rel, st.st_size, st.st_mtime_ns))
                except OSError:
                    parts.append((rel, None, None))
            for w in sorted(d.glob("blocks_*/weights")):
                try:
                    parts.append((w.parent.name, w.stat().st_mtime_ns))
                except OSError:
                    pass
            sig.append(tuple(parts))
        sig_tuple = tuple(sig)
        if not force and sig_tuple == self.recovery_signature:
            return self.recovery_cache
        superseded = set()
        for d in dirs:
            st = read_json(d / "status.json", {})
            if not isinstance(st, dict) or st.get("status") != "completed":
                continue
            tr = read_json(d / "training.json", {})
            if isinstance(tr.get("recovery_source_job"), str):
                superseded.add(tr["recovery_source_job"])
            parent = tr.get("parent") if isinstance(tr.get("parent"), dict) else {}
            if isinstance(parent.get("interrupted_job"), str):
                superseded.add(parent["interrupted_job"])
        items = []
        for d in dirs:
            if (d / "recovery_dismissed.flag").is_file() or (d / "installed.json").is_file() or d.name in superseded:
                continue
            request = read_json(d / "request.json", {})
            if request.get("type") not in {"train", "resume_train"}:
                continue
            status_data = read_json(d / "status.json", {})
            status = status_data.get("status")
            if status not in {"failed", "cancelled"}:
                continue
            training = read_json(d / "training.json", {})
            checkpoints = [c for c in find_job_checkpoints(d) if c.get("compatible")]
            planned = training.get("steps") or request.get("steps") or 300
            completed = status_data.get("completed_steps") or 0
            latest_steps = checkpoints[0]["steps"] if checkpoints and checkpoints[0].get("steps") is not None else 0
            recommended_steps = max(1, int(planned) - int(latest_steps)) if checkpoints and latest_steps < int(planned) else int(planned)
            tail = status_data.get("log_tail") or self._job_log_tail(d, 15)
            tail_text = "\n".join(str(x) for x in tail)
            attempt_results = sorted(d.glob("blocks_*/result.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
            latest_attempt_oom = bool(status == "failed" and attempt_results and read_json(attempt_results[0], {}).get("oom"))
            oom = bool(status_data.get("oom_detected") or latest_attempt_oom or OOM_PATTERN.search(tail_text))
            raw_mode = training.get("memory_mode", request.get("memory_mode", self.recommended_memory_mode))
            saved_mode = raw_mode if raw_mode in MEMORY_MODES else self.recommended_memory_mode
            exports = read_json(d / "recovery_exports.json", [])
            items.append({
                "id": d.name,
                "status": status,
                "message": status_data.get("message") or "训练未完成。",
                "created_at": training.get("created_at") or "",
                "trigger": training.get("trigger") or request.get("trigger") or "",
                "author": training.get("material_author") or "",
                "dataset": request.get("dataset") or "",
                "dataset_exists": bool(request.get("dataset") and Path(request["dataset"]).is_dir()),
                "has_snapshot": (d / "dataset").is_dir() and (d / "snapshot.json").is_file(),
                "planned_steps": int(planned),
                "completed_steps": int(completed),
                "learning_rate": training.get("learning_rate", request.get("learning_rate", 0.0001)),
                "memory_mode": saved_mode,
                "oom_detected": oom,
                "checkpoints": [{"name": c["name"], "steps": c["steps"], "blocks": c["blocks"],
                                 "blocks_to_swap": c.get("blocks_to_swap", 0), "size": c["size"]}
                                for c in checkpoints[:12]],
                "recommended_steps": recommended_steps,
                "exports": exports if isinstance(exports, list) else [],
                "log_tail": tail[-15:] if isinstance(tail, list) else [],
            })
            if len(items) >= 5:
                break
        self.recovery_cache = items
        self.recovery_signature = sig_tuple
        return items

    def busy(self):
        self._sync_external_job()
        return bool((self.process and self.process.poll() is None) or
                    (self.job and self.job["status"] not in TERMINAL))

    def require_idle(self):
        if self.busy():
            raise RuntimeError("当前任务尚未结束，请先等待完成或停止任务。")

    def scan_dataset(self, folder, remember=True, use_filename_tags=None):
        raw = str(folder).strip().strip('"')
        if not raw or raw.startswith("\\\\"):
            raise ValueError("请选择本机图片文件夹，或填写本机的完整路径。")
        directory = Path(raw).resolve(strict=True)
        if not directory.is_dir():
            raise ValueError("这不是文件夹。")
        skip_previews = directory.name.casefold() not in {"预览图", "previews"}
        items = []
        for current, children, files in os.walk(directory, followlinks=False):
            cur_path = Path(current)
            rel_parts = cur_path.relative_to(directory).parts
            if len(rel_parts) >= 4:
                children[:] = []
            else:
                filtered_children = []
                for name in sorted(children):
                    child_path = cur_path / name
                    if (name.startswith(".") or name in {"_metadata", "__pycache__", "backups", "raw"} or
                            child_path.is_symlink() or (hasattr(child_path, "is_junction") and child_path.is_junction())):
                        continue
                    if skip_previews and (name.casefold() in {"预览图", "previews"} or name.endswith("-预览图")):
                        continue
                    filtered_children.append(name)
                children[:] = filtered_children
            for fname in files:
                p = cur_path / fname
                if p.is_file() and not p.is_symlink() and p.suffix.lower() in EXTENSIONS:
                    items.append(p)
        items.sort(key=lambda p: str(p.relative_to(directory)).casefold())
        expected_ids = {hashlib.sha256(str(p).encode("utf-8")).hexdigest()[:24] for p in items}
        reviews_rebound = False
        stems = set()
        images = {}
        captions = []
        for path in items:
            stem_key = (path.parent, path.stem.casefold())
            if stem_key in stems:
                raise ValueError(f"存在同名不同格式图片：{path.stem}。请先改名，以免共用同一份描述。")
            stems.add(stem_key)
            caption_path = path.with_suffix(".txt")
            try:
                caption = caption_path.read_bytes().decode("utf-8-sig") if caption_path.is_file() else ""
            except UnicodeError:
                raise ValueError(f"{caption_path.name} 不是 UTF-8 文本，请转换编码后再打开。")
            if len(caption) > 65536:
                raise ValueError(f"{caption_path.name} 超过 64 KB，请检查描述内容。")
            item_id = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:24]
            if self._rebind_moved_review(item_id, str(path), expected_ids):
                reviews_rebound = True
                expected_ids.add(item_id)
            rel_name = str(path.relative_to(directory))
            images[item_id] = {"id": item_id, "path": str(path), "name": rel_name,
                               "caption": caption, "caption_exists": bool(caption.strip()),
                               "thumbnail": "/api/image?id=" + item_id}
            metadata = self.reviews.get(item_id, {})
            if metadata.get("known_caption_hash") and metadata["known_caption_hash"] != caption_hash(caption):
                metadata["ai_stale"] = True
            self.decorate_image(images[item_id], use_filename_tags)
            if caption.strip():
                captions.append(caption.strip())
        if reviews_rebound:
            self.save_reviews()
        old_trigger = self.dataset_meta.get(str(directory), {}).get("trigger", "")
        if not old_trigger and captions:
            first = {c.split(",", 1)[0].strip() for c in captions}
            if len(first) == 1:
                possible = next(iter(first))
                excluded = {"1girl", "1boy", "solo", "masterpiece", "best quality", "high quality", "anime"}
                if possible.lower() not in excluded and possible.lower().endswith("style") and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{2,49}", possible):
                    old_trigger = possible
        self.revision += 1
        self.images = images
        self.dataset = {"path": str(directory), "count": len(items), "revision": self.revision,
                        "old_trigger": old_trigger}
        if old_trigger:
            self.settings["trigger"] = old_trigger
        self.thumbnail_cache.clear()
        if remember:
            self.recent = [str(directory)] + [p for p in self.recent if p != str(directory)]
            self.recent = self.recent[:10]
            self.save_config()

    def folders(self, folder):
        raw = str(folder).strip().strip('"') or str(ROOT)
        if raw.startswith("\\\\"):
            raise ValueError("请选择本机文件夹。")
        path = Path(raw).resolve(strict=True)
        if not path.is_dir():
            raise ValueError("文件夹不存在。")
        folders = []
        for child in path.iterdir():
            try:
                if child.is_dir() and not child.name.startswith("."):
                    folders.append({"name": child.name, "path": str(child)})
            except OSError:
                continue
        folders.sort(key=lambda item: item["name"].casefold())
        mask = ctypes.windll.kernel32.GetLogicalDrives() if os.name == "nt" else 0
        drives = [{"name": chr(65 + i) + ":", "path": chr(65 + i) + ":\\"}
                  for i in range(26) if mask & (1 << i)]
        return {"path": str(path), "parent": str(path.parent) if path.parent != path else None,
                "folders": folders, "drives": drives}

    def state(self):
        with self.lock:
            self._sync_external_config()
            self._sync_external_job()
            dataset = None
            if self.dataset:
                dataset = {k: v for k, v in self.dataset.items() if k != "old_trigger"}
                dataset["images"] = [{k: v for k, v in item.items() if k != "path"}
                                     for item in self.images.values()]
                dataset["reviewed_count"] = sum(bool(item["reviewed"]) for item in self.images.values())
                dataset["unreviewed_count"] = len(self.images) - dataset["reviewed_count"]
                dataset["ai_reviewed_count"] = sum(bool(item["ai_reviewed"]) for item in self.images.values())
                dataset["train_ready_count"] = sum(bool(item.get("train_ready")) for item in self.images.values())
                dataset["blocked_count"] = len(self.images) - dataset["train_ready_count"]
                dataset["proposal_count"] = sum(bool(item.get("ai_proposal")) for item in self.images.values())
                dataset["safe_proposal_count"] = sum(bool(item.get("ai_proposal") and
                    not item["ai_proposal"]["stale"] and item["ai_proposal"]["guard"].get("status") == "passed")
                    for item in self.images.values())
            recent = [{"path": path, "name": Path(path).name} for path in self.recent]
            # JSON roundtrip prevents a response being mutated by the monitor.
            return json.loads(json.dumps({"dataset": dataset, "datasets": recent,
                                          "settings": self.settings, "job": self.job,
                                          "gpu_total_mib": self.gpu_total_mib,
                                          "recommended_memory_mode": self.recommended_memory_mode,
                                          "recoverable_jobs": self.recoverable_jobs(),
                                          "loras": self.available_loras(), "proposal_action": self.proposal_action,
                                          "caption_guard_version": GUARD_VERSION,
                                          "bulk_proposal_acceptance_version": 1}))

    def write_caption(self, item, caption, reason="edit"):
        if not isinstance(caption, str) or len(caption) > 65536 or "\x00" in caption:
            raise ValueError("描述需为不超过 64 KB 的文本。")
        target = Path(item["path"]).with_suffix(".txt")
        if target.exists() and target.read_bytes().decode("utf-8-sig") != caption:
            backup_dir = APP / "backups" / local_now().strftime("%Y%m%d")
            backup_dir.mkdir(parents=True, exist_ok=True)
            backup = backup_dir / (local_now().strftime("%H%M%S_%f_") + reason + "_" + item["id"] + "_" + target.name)
            backup.write_bytes(target.read_bytes())
        temp = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
        temp.write_bytes(caption.encode("utf-8"))
        os.replace(temp, target)
        changed = item["caption"] != caption
        item.update(caption=caption, caption_exists=bool(caption.strip()))
        metadata = self.reviews.setdefault(item["id"], {})
        if changed:
            metadata.update(reviewed_hash="", reviewed_image=None)
            metadata.pop("caption_guard", None)
        metadata.update(known_caption_hash=caption_hash(caption))
        self.decorate_image(item)
        self.revision += 1
        self.dataset["revision"] = self.revision

    def save_caption(self, item_id, caption):
        self.require_idle()
        if item_id not in self.images:
            raise ValueError("图片已不在当前数据集中，请重新选择。")
        self.write_caption(self.images[item_id], caption)
        self.save_reviews()

    def review_caption(self, data):
        self.require_idle()
        if not self.dataset:
            raise ValueError("请先选择图片文件夹。")
        self.scan_dataset(self.dataset["path"], remember=False)
        item = self.images.get(data.get("id"))
        if not item:
            raise ValueError("图片已不在当前数据集中，请重新选择。")
        reviewed = data.get("reviewed") is True
        if reviewed and (data.get("caption_hash") != item["caption_hash"] or data.get("image_version") != item["image_version"]):
            raise ValueError("图片或描述已发生变化，请重新读取并检查最新内容后再确认。")
        if reviewed and not item["caption_exists"]:
            raise ValueError("请先填写或生成这张图片的描述。")
        metadata = self.reviews.setdefault(item["id"], {})
        if reviewed:
            guard = admission_for_caption(item["caption"], image_signature(item["path"]), metadata)
            metadata["caption_guard"] = self.acknowledge_guard(guard, item["caption"], image_signature(item["path"]), data)
        elif isinstance(metadata.get("caption_guard"), dict) and metadata["caption_guard"].get("status") == "human_verified":
            metadata.pop("caption_guard", None)
        metadata.update(reviewed_hash=item["caption_hash"] if reviewed else "",
                        reviewed_image=image_signature(item["path"]) if reviewed else None,
                        reviewed_at=local_now().isoformat() if reviewed else "",
                        known_caption_hash=item["caption_hash"])
        self.decorate_image(item)
        self.revision += 1
        self.dataset["revision"] = self.revision
        self.save_reviews()

    @staticmethod
    def guard_codes(guard):
        return [str(reason.get("code", "")) if isinstance(reason, dict) else str(reason)
                for reason in guard.get("blocking_reasons", []) if reason]

    @staticmethod
    def guard_messages(guard):
        return [str(reason.get("message", reason.get("code", ""))) if isinstance(reason, dict) else str(reason)
                for reason in guard.get("blocking_reasons", []) if reason]

    def acknowledge_guard(self, guard, caption, signature, data):
        codes = self.guard_codes(guard)
        acknowledged = data.get("risk_codes", [])
        if not isinstance(acknowledged, list) or any(not isinstance(code, str) for code in acknowledged):
            raise ValueError("风险确认清单格式无效。")
        if codes and (data.get("acknowledge_risks") is not True or not set(codes).issubset(acknowledged)):
            raise ValueError("请先对照原图核查并确认当前显示的全部风险。")
        approved = json.loads(json.dumps(guard))
        approved.update(version=GUARD_VERSION, status="human_verified")
        approved["manual_ack"] = {"risk_codes": codes, "caption_sha256": caption_hash(caption),
            "image_signature": signature, "policy_version": GUARD_VERSION, "confirmed_at": local_now().isoformat()}
        valid, reasons = validate_guard(approved, caption, signature)
        if not valid:
            raise ValueError("这份描述仍不能通过训练准入：" + "；".join(str(reason.get("message", reason)) if isinstance(reason, dict) else str(reason) for reason in reasons))
        return approved

    def proposal_ready(self, item):
        metadata = self.reviews.get(item["id"], {})
        proposal = metadata.get("ai_proposal")
        if not isinstance(proposal, dict) or not isinstance(proposal.get("result"), dict):
            raise ValueError("当前图片没有待采纳的 AI 建议。")
        if proposal["result"].get("error"):
            raise ValueError("这份 AI 结果处理失败，不能采纳。请重新生成。")
        source = Path(item["path"]).with_suffix(".txt")
        current_raw = source.read_bytes() if source.is_file() else b""
        signature = image_signature(item["path"])
        if hashlib.sha256(current_raw).hexdigest() != proposal.get("source_caption_hash") or signature != proposal.get("image_signature"):
            raise ValueError("生成建议后图片或当前描述已变化，请重新生成建议。")
        return proposal, signature

    @staticmethod
    def proposal_digest(proposal):
        return hashlib.sha256(json.dumps(proposal, sort_keys=True, ensure_ascii=False,
                                         separators=(",", ":")).encode("utf-8")).hexdigest()

    @staticmethod
    def excluded_proposals(data):
        excluded = data.get("exclude_ids", [])
        if not isinstance(excluded, list) or any(not isinstance(value, str) for value in excluded):
            raise ValueError("跳过的建议清单无效。")
        return set(excluded)

    def preview_proposal_batch(self, data):
        self.require_idle()
        if not self.dataset:
            raise ValueError("请先读取图片文件夹。")
        excluded = self.excluded_proposals(data)
        self.scan_dataset(self.dataset["path"], remember=False)
        entries, skipped = [], []
        risky = unverified = 0
        for item in self.images.values():
            if not item.get("ai_proposal"):
                continue
            try:
                if item["id"] in excluded:
                    raise ValueError("建议已在网页中修改，保留给你单独采纳。")
                proposal, signature = self.proposal_ready(item)
                caption = proposal["result"].get("caption")
                if not isinstance(caption, str) or not caption.strip() or len(caption) > 65536 or "\x00" in caption:
                    raise ValueError("AI 建议为空或格式无效。")
                guard = assess_result_caption(proposal["result"], caption, signature)
                if any(code in {"caption_empty", "caption_invalid", "image_signature_invalid"}
                       for code in self.guard_codes(guard)):
                    raise ValueError("AI 建议或图片绑定无效。")
                risky += guard["status"] == "needs_review"
                unverified += guard["status"] == "unverified"
                entries.append({"id": item["id"], "source_caption_hash": item["source_caption_hash"],
                    "image_signature": signature, "image_version": item["image_version"],
                    "proposal_sha256": self.proposal_digest(proposal), "caption_sha256": caption_hash(caption)})
            except (OSError, ValueError) as exc:
                skipped.append({"id": item["id"], "reason": str(exc)[:300]})
        token = secrets.token_urlsafe(32)
        self.batch_preview = {"token": token, "expires": time.monotonic() + 300,
            "policy": GUARD_VERSION, "dataset": self.dataset["path"], "entries": entries,
            "exclude_ids": sorted(excluded), "skipped": skipped}
        return {"batch_token": token, "count": len(entries), "risky_count": risky,
                "unverified_count": unverified, "skipped_count": len(skipped), "items": entries}

    def apply_all_proposals(self, data):
        # All checks precede any source write. A token authorizes only the exact
        # suggestions and source versions included in the displayed preview.
        self.require_idle()
        plan = self.batch_preview
        excluded = self.excluded_proposals(data)
        if (data.get("accept_risks") is not True or not isinstance(plan, dict) or
                data.get("batch_token") != plan["token"] or plan["expires"] < time.monotonic() or
                plan["policy"] != GUARD_VERSION or not self.dataset or
                plan["dataset"] != self.dataset["path"] or sorted(excluded) != plan["exclude_ids"]):
            raise ValueError("批量采纳预览已变化或过期，请重新预览并确认。")
        self.batch_preview = None
        self.scan_dataset(self.dataset["path"], remember=False)
        batch_id = local_now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
        directory = APP / "backups" / ("bulk-accept-" + batch_id)
        directory.mkdir(parents=True, exist_ok=False)
        journal = {"batch_id": batch_id, "status": "running", "dataset": plan["dataset"],
            "policy": GUARD_VERSION, "created_at": local_now().isoformat(), "items": []}
        journal_path = directory / "journal.json"
        atomic_json(journal_path, journal)
        applied, errors, skipped = 0, [], list(plan["skipped"])
        for entry in plan["entries"]:
            item = self.images.get(entry["id"])
            try:
                if not item:
                    raise ValueError("图片已不在当前数据集中。")
                proposal, signature = self.proposal_ready(item)
                if (signature != entry["image_signature"] or item["source_caption_hash"] != entry["source_caption_hash"] or
                        self.proposal_digest(proposal) != entry["proposal_sha256"]):
                    raise ValueError("预览后图片、当前描述或 AI 建议已变化，已跳过。")
                caption = proposal["result"].get("caption")
                if not isinstance(caption, str) or not caption.strip() or caption_hash(caption) != entry["caption_sha256"]:
                    raise ValueError("预览后 AI 建议已变化，已跳过。")
                guard = assess_result_caption(proposal["result"], caption, signature)
                guard.update(status="user_accepted", origin="user_bulk_acceptance")
                guard["user_acceptance"] = {"mode": "bulk", "explicit_accept": True, "batch_id": batch_id,
                    "policy_version": GUARD_VERSION, "caption_sha256": caption_hash(caption),
                    "image_signature": signature, "source_caption_hash": entry["source_caption_hash"],
                    "proposal_sha256": entry["proposal_sha256"], "risk_codes": self.guard_codes(guard),
                    "accepted_at": local_now().isoformat()}
                valid, reasons = validate_guard(guard, caption, signature)
                if not valid:
                    raise ValueError("建议不能采纳：" + "；".join(str(row.get("message", row)) for row in reasons))
            except (ValueError, OSError) as exc:
                skipped.append({"id": entry["id"], "reason": str(exc)[:300]})
                continue
            try:
                target = Path(item["path"]).with_suffix(".txt")
                existed = target.is_file()
                original = target.read_bytes() if existed else b""
                if hashlib.sha256(original).hexdigest() != entry["source_caption_hash"]:
                    skipped.append({"id": item["id"], "reason": "当前描述在采纳前变化，已跳过。"})
                    continue
                previous_meta = deepcopy(self.reviews.get(item["id"], {}))
                previous_item = deepcopy(item)
                previous_dataset_meta = deepcopy(self.dataset_meta)
                backup = directory / (item["id"] + "-before.txt")
                backup.write_bytes(original)
                record = {"id": item["id"], "path": str(target), "existed": existed,
                    "backup": str(backup), "previous_metadata": previous_meta,
                    "before_sha256": hashlib.sha256(original).hexdigest(),
                    "after_sha256": caption_hash(caption), "status": "prepared"}
                journal["items"].append(record)
                atomic_json(journal_path, journal)
                if ((target.read_bytes() if target.is_file() else b"") != original or
                        image_signature(item["path"]) != signature):
                    record["status"] = "skipped_changed"
                    skipped.append({"id": item["id"], "reason": "图片或描述在提交前变化，已保留你的修改。"})
                    atomic_json(journal_path, journal)
                    continue
            except OSError as exc:
                errors.append({"id": item["id"], "reason": "准备备份失败，未写入当前描述：" + str(exc)[:240]})
                journal["status"] = "stopped_after_error"
                break
            try:
                self.commit_proposal(item, proposal, caption, guard, human=False)
                record["status"] = "committed"
                atomic_json(journal_path, journal)
                applied += 1
            except Exception as exc:
                self.reviews[item["id"]] = previous_meta
                item.clear(); item.update(previous_item)
                self.dataset_meta = previous_dataset_meta
                record.update(status="failed", error=str(exc)[:500])
                try:
                    current_raw = target.read_bytes() if target.is_file() else b""
                    if current_raw not in (original, caption.encode("utf-8")):
                        record.update(rolled_back=False, rollback_conflict="外部程序已修改TXT，已保留外部文本。")
                    elif current_raw == original:
                        record["rolled_back"] = True
                    elif existed:
                        temp = target.with_name(target.name + "." + uuid.uuid4().hex + ".rollback")
                        temp.write_bytes(original); os.replace(temp, target)
                        record["rolled_back"] = True
                    else:
                        target.unlink(missing_ok=True)
                        record["rolled_back"] = True
                    self.save_reviews()
                    self.save_config()
                except Exception as rollback_error:
                    record.update(rolled_back=False, rollback_error=str(rollback_error)[:500])
                errors.append({"id": item["id"], "reason": str(exc)[:300]})
                journal["status"] = "stopped_after_error"
                try:
                    atomic_json(journal_path, journal)
                finally:
                    break
        else:
            journal["status"] = "completed"
        journal.update(applied=applied, skipped=len(skipped), errors=errors, finished_at=local_now().isoformat())
        self.proposal_action = {"action": "apply_all", "applied": applied, "skipped": len(skipped),
            "errors": errors, "remaining": max(0, len(plan["entries"]) - applied - len(errors) -
                (len(skipped) - len(plan["skipped"]))), "backup": str(directory)}
        atomic_json(journal_path, journal)

    def commit_proposal(self, item, proposal, caption, guard, human=False):
        result = proposal["result"]
        metadata = self.reviews.setdefault(item["id"], {})
        current = item["caption"]
        hybrid = hybrid_provenance(result)
        flags = result.get("attention_flags", [])
        flags = flags if isinstance(flags, list) else []
        flags = list(dict.fromkeys(str(flag)[:200] for flag in flags + hybrid.get("hybrid_attention_flags", [])
                                   if isinstance(flag, str)))[:10]
        count = result.get("filename_tags_considered", 0)
        count = min(10000, max(0, count)) if type(count) is int else 0
        self.write_caption(item, caption, reason="before-accept-ai")
        original = metadata.get("original_caption") if history_image_matches(metadata.get("ai_image"), proposal["image_signature"]) else ""
        metadata.update(original_caption=original or result.get("original_caption") or current,
            ai_caption=result["caption"], ai_notes=str(result.get("notes", ""))[:2000], ai_error="", ai_stale=False,
            ai_image=proposal["image_signature"], ai_at=local_now().isoformat(),
            ai_review_quality=result.get("review_quality", ""), ai_review_engine=result.get("review_engine", ""),
            ai_caption_model=result.get("caption_model", str(result.get("review_engine", "")).rsplit(":", 1)[-1]),
            ai_attention_flags=flags,
            caption_guard=guard, ai_job=proposal.get("job_id", ""),
            reviewed_hash=caption_hash(caption) if human else "",
            reviewed_image=proposal["image_signature"] if human else None,
            reviewed_at=local_now().isoformat() if human else "")
        context = result.get("filename_tag_context")
        if isinstance(context, dict):
            metadata["ai_filename_tag_context"] = context
            metadata["ai_filename_tags_considered"] = count
        else:
            metadata.pop("ai_filename_tag_context", None)
            metadata["ai_filename_tags_considered"] = 0
        for key in HYBRID_FIELDS:
            if key in hybrid:
                metadata["ai_" + key] = hybrid[key]
            else:
                metadata.pop("ai_" + key, None)
        metadata.pop("ai_proposal", None)
        metadata.pop("ai_proposal_job", None)
        if self.dataset:
            dataset_meta = self.dataset_meta.setdefault(self.dataset["path"], {})
            trigger = caption.split(",", 1)[0].strip()
            history = set(dataset_meta.get("triggers", [])) | {dataset_meta.get("trigger", ""), trigger}
            dataset_meta.update(trigger=trigger, triggers=sorted(history - {""}))
            self.save_config()
        self.decorate_image(item)
        self.save_reviews()

    def apply_proposal(self, data):
        self.require_idle()
        if data.get("scope") == "all":
            return self.apply_all_proposals(data)
        if not self.dataset:
            raise ValueError("请先读取图片文件夹。")
        self.scan_dataset(self.dataset["path"], remember=False)
        scope = data.get("scope", "selected")
        if scope not in {"selected", "all_safe"}:
            raise ValueError("采纳范围无效。")
        selected = list(self.images.values()) if scope == "all_safe" else [self.images.get(data.get("id"))]
        if not selected or selected[0] is None:
            raise ValueError("请先选择图片。")
        applied, skipped = 0, 0
        excluded = data.get("exclude_ids", [])
        if not isinstance(excluded, list) or any(not isinstance(value, str) for value in excluded):
            raise ValueError("跳过的建议清单无效。")
        for item in selected:
            if scope == "all_safe" and item["id"] in excluded:
                skipped += 1
                continue
            try:
                proposal, signature = self.proposal_ready(item)
                if scope == "selected" and (data.get("source_caption_hash") != item["source_caption_hash"] or
                                             data.get("image_version") != item["image_version"]):
                    raise ValueError("图片或当前描述已变化，请重新核对后采纳。")
                caption = data.get("caption", proposal["result"]["caption"]) if scope == "selected" else proposal["result"]["caption"]
                if not isinstance(caption, str) or not caption.strip() or len(caption) > 65536 or "\x00" in caption:
                    raise ValueError("待采纳描述无效。")
                guard = assess_result_caption(proposal["result"], caption, signature)
                valid, _ = validate_guard(guard, caption, signature)
                human = False
                if not valid:
                    if scope == "all_safe":
                        skipped += 1
                        continue
                    guard = self.acknowledge_guard(guard, caption, signature, data)
                    human = True
                self.commit_proposal(item, proposal, caption, guard, human)
                applied += 1
            except ValueError:
                if scope == "selected":
                    raise
                skipped += 1
        self.proposal_action = {"action": "apply", "applied": applied, "skipped": skipped}
        self.save_reviews()

    def discard_proposal(self, data):
        self.require_idle()
        metadata = self.reviews.get(data.get("id"), {})
        metadata.pop("ai_proposal", None)
        metadata.pop("ai_proposal_job", None)
        item = self.images.get(data.get("id"))
        if item:
            self.decorate_image(item)
        self.proposal_action = {"action": "discard", "applied": 0, "skipped": 0}
        self.save_reviews()

    def assess_proposal(self, data):
        self.require_idle()
        item = self.images.get(data.get("id"))
        if not item:
            raise ValueError("请先选择图片。")
        self.decorate_image(item)
        proposal, signature = self.proposal_ready(item)
        if data.get("source_caption_hash") != item["source_caption_hash"] or data.get("image_version") != item["image_version"]:
            raise ValueError("图片或当前描述已变化，请重新读取。")
        caption = data.get("caption", proposal["result"].get("caption", ""))
        if not isinstance(caption, str) or not caption.strip() or len(caption) > 65536 or "\x00" in caption:
            raise ValueError("待评估建议为空或无效。")
        return {"guard": assess_result_caption(proposal["result"], caption, signature),
                "source_caption_hash": item["source_caption_hash"], "image_version": item["image_version"]}

    def collect_ai_results(self, job_dir, applied):
        for result_path in (job_dir / "ai_reviews").glob("*.json"):
            if result_path.stem in applied:
                continue
            result = read_json(result_path)
            if not result or result.get("id") != result_path.stem:
                continue
            item = self.images.get(result["id"])
            if not item:
                continue
            metadata = self.reviews.setdefault(item["id"], {})
            try:
                self.apply_ai_result(result, item, metadata)
                if isinstance(metadata.get("ai_proposal"), dict) and metadata["ai_proposal"]["result"].get("caption") == result.get("caption"):
                    metadata["ai_proposal"]["job_id"] = job_dir.name
                    metadata["ai_proposal_job"] = job_dir.name
                self.decorate_image(item)
            except (OSError, ValueError) as error:
                metadata.update(ai_error="未保存这张图的建议，当前训练描述保留：" + str(error))
                item.update(ai_error=metadata["ai_error"])
            applied.add(item["id"])
            self.revision += 1
            self.dataset["revision"] = self.revision
            self.save_reviews()

    def apply_ai_result(self, result, item, metadata):
        # Model output is a proposal; no training TXT is changed during collection.
        if result.get("error"):
            metadata["ai_error"] = str(result["error"])[-1500:]
            return
        source = Path(item["path"]).with_suffix(".txt")
        raw_hash = hashlib.sha256(source.read_bytes() if source.exists() else b"").hexdigest()
        signature = image_signature(item["path"])
        if raw_hash != result.get("source_caption_hash") or signature != result.get("image_signature"):
            metadata["ai_error"] = "处理期间图片或当前描述已变化，未保存这份建议。请重新读取后生成。"
            return
        caption = result.get("caption", "")
        if not isinstance(caption, str) or not caption.strip() or len(caption) > 65536 or "\x00" in caption:
            metadata["ai_error"] = "AI 建议为空或无效，当前训练描述已保留。"
            return
        guard = assess_result_caption(result, caption, signature)
        metadata["ai_proposal"] = {"result": json.loads(json.dumps(result)), "guard": guard,
            "source_caption_hash": raw_hash, "image_signature": signature,
            "created_at": local_now().isoformat()}
        metadata["ai_error"] = ""

    def select_ai_images(self, data, profile):
        """Select proposals to regenerate without silently replacing human edits."""
        scope = data.get("scope", "all")
        if scope not in {"all", "selected"}:
            raise ValueError("AI 检查范围无效。")
        generation = data.get("caption_generation") is True
        overwrite = data.get("overwrite") is True
        use_filename_tags = data.get("use_filename_tags", self.settings["use_filename_tags"])
        if type(use_filename_tags) is not bool:
            raise ValueError("文件名标签开关必须为布尔值。")
        caption_model = data.get("caption_model", self.settings["caption_model"])
        if caption_model not in CAPTION_MODELS:
            raise ValueError("请选择有效的描述模型。")
        target_engine = profile["engine_id"] + ":" + caption_model
        if scope == "selected":
            item = self.images.get(data.get("id"))
            if not item:
                raise ValueError("请先选择需要 AI 检查的图片。")
            selected = [item]
            if generation and item["caption_exists"] and not overwrite:
                selected = []
        elif generation:
            selected = [item for item in self.images.values() if overwrite or not item["caption_exists"]]
        else:
            selected = [item for item in self.images.values() if overwrite or
                        (not item["reviewed"] and not item["ai_manually_edited"] and
                         (not item["ai_reviewed"] or item.get("ai_legacy_image_binding") or item.get("ai_review_engine") != target_engine or
                          item.get("ai_review_quality") != profile["quality"] or
                          not self.filename_context_matches(self.reviews.get(item["id"], {}).get("ai_filename_tag_context"),
                                                            self.filename_tag_context(item, use_filename_tags, refresh=True))))]
        if not selected:
            if generation:
                raise ValueError("已有描述已保留。需要重新生成时，请勾选“重新生成已有描述”。")
            raise ValueError("可处理的图片已按当前精度检查；已确认或手动修改的描述已保留，可选择单张重新检查。")
        if not generation and any(not item["caption_exists"] for item in selected):
            raise ValueError("部分图片还没有描述，请先生成描述，再复核已有描述。")
        return selected

    def new_job(self, kind):
        self.require_idle()
        self.external_job_id = None
        job_id = local_now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
        self.job = {"id": job_id, "type": kind, "status": "running", "progress": 0,
                    "message": "正在准备…", "log_tail": []}
        return job_id

    def start_worker(self, kind, data):
        if not self.dataset or not self.images:
            raise ValueError("请先选择包含图片的文件夹。")
        self.require_idle()
        use_filename_tags = data.get("use_filename_tags", self.settings["use_filename_tags"])
        if kind in {"caption", "ai_review"} and type(use_filename_tags) is not bool:
            raise ValueError("文件名标签开关必须为布尔值。")
        self.scan_dataset(self.dataset["path"], remember=False,
                          use_filename_tags=use_filename_tags if kind in {"caption", "ai_review"} else None)
        review_quality = data.get("review_quality", self.settings["review_quality"])
        profile = get_review_profile(review_quality)
        caption_model = data.get("caption_model", self.settings["caption_model"])
        if kind in {"caption", "ai_review"} and caption_model not in CAPTION_MODELS:
            raise ValueError("请选择有效的描述模型。")
        trigger = validate_trigger(data.get("trigger", self.settings["trigger"]))
        try:
            steps = int(data.get("steps", self.settings["steps"]))
        except (ValueError, TypeError):
            raise ValueError("训练步数请填写整数。")
        if not 1 <= steps <= 1000000:
            raise ValueError("训练步数须在 1–1000000 之间。")
        memory_mode = data.get("memory_mode", self.settings["memory_mode"])
        if memory_mode not in MEMORY_MODES:
            raise ValueError("请选择有效的显存模式。")
        training_mode, resume_name, source_path, parent = "new", "", None, None
        learning_rate = 0.0001
        if kind == "train":
            training_mode = data.get("training_mode", "new")
            if training_mode not in {"new", "continue"}:
                raise ValueError("请选择训练新 LoRA 或从已有 LoRA 续训。")
            default_rate = 0.00005 if training_mode == "continue" else 0.0001
            try:
                raw_rate = data.get("learning_rate", default_rate)
                if isinstance(raw_rate, bool):
                    raise ValueError()
                learning_rate = float(raw_rate)
            except (ValueError, TypeError):
                raise ValueError("学习率请填写有效数字。")
            if not math.isfinite(learning_rate) or not 0.0000001 <= learning_rate <= 0.001:
                raise ValueError("学习率须在 0.0000001–0.001 之间。")
            if training_mode == "continue":
                resume_name = data.get("resume_lora", "")
                if not isinstance(resume_name, str) or not resume_name:
                    raise ValueError("请先选择要继续学习的旧 LoRA。")
                source_path = resolve_lora(resume_name, LORA_DIR)
                parent = inspect_lora(source_path)
                if not parent.get("compatible", True):
                    raise ValueError(parent.get("error") or "这份 LoRA 与当前 Anima Base 不兼容。")
            missing = [x["name"] for x in self.images.values() if not x["caption"].strip()]
            if missing:
                raise ValueError("这些图片还没有描述，请先自动生成或手动填写：" + "、".join(missing[:5]))
            blocked = [item for item in self.images.values() if not item.get("train_ready")]
            if blocked:
                preview = "、".join(item["name"] for item in blocked[:3])
                raise ValueError(f"还有 {len(blocked)} 张描述未通过训练准入：{preview}。请先生成并采纳规则通过的建议，或对照原图核查风险后确认。")
            if data.get("require_reviewed", self.settings["require_reviewed"]) is not False:
                pending = [x["name"] for x in self.images.values() if not x["reviewed"]]
                if pending:
                    raise ValueError(f"还有 {len(pending)} 张图片的描述未确认，请逐张复核后训练。")
        selected_images = list(self.images.values())
        if kind == "ai_review":
            selected_images = self.select_ai_images(data, profile)
        filename_contexts = ({item["id"]: self.filename_tag_context(item, use_filename_tags, refresh=True)
                              for item in selected_images} if kind in {"caption", "ai_review"} else {})
        job_id = self.new_job(kind)
        job_dir = APP / "jobs" / job_id
        job_dir.mkdir(parents=True)
        request = {"type": kind, "dataset": self.dataset["path"],
                   "images": [worker_image(item, filename_contexts.get(item["id"])) for item in selected_images],
                   "trigger": trigger, "old_trigger": self.dataset.get("old_trigger", ""),
                   "old_triggers": self.dataset_meta.get(self.dataset["path"], {}).get("triggers", []),
                   "steps": steps, "memory_mode": memory_mode,
                   "overwrite": data.get("overwrite") is True, "job_dir": str(job_dir), "job_id": job_id}
        if kind in {"caption", "ai_review"}:
            self.settings["review_quality"] = review_quality
            self.settings["use_filename_tags"] = use_filename_tags
            self.settings["caption_model"] = caption_model
            request["use_filename_tags"] = use_filename_tags
            request["caption_model"] = caption_model
            for item in self.images.values():
                self.decorate_image(item)
        if kind == "ai_review":
            request.update(review_quality=review_quality, caption_generation=data.get("caption_generation") is True)
            self.job.update(review_quality=review_quality, review_engine=profile["engine_id"] + ":" + caption_model,
                            caption_model=caption_model,
                            caption_generation=request["caption_generation"])
        if kind == "train":
            request.update(training_mode=training_mode, resume_lora=resume_name,
                           source_lora_path=str(source_path) if source_path else "", learning_rate=learning_rate)
            self.job.update(training_mode=training_mode, parent_lora=resume_name or None, added_steps=steps)
            if parent and parent.get("cumulative_steps") is not None:
                self.job["cumulative_steps"] = parent["cumulative_steps"] + steps
        atomic_json(job_dir / "request.json", request)
        self.settings.update(steps=steps, trigger=trigger, memory_mode=memory_mode)
        if kind == "train":
            self.settings["require_reviewed"] = data.get("require_reviewed", self.settings["require_reviewed"]) is not False
            self.settings.update(training_mode=training_mode, resume_lora=resume_name, learning_rate=learning_rate)
        self.save_config()
        env = os.environ.copy()
        env.update(PYTHONUTF8="1", HF_HOME=str(ROOT / "cache" / "huggingface"),
                   TEMP=str(ROOT / "scratch"), TMP=str(ROOT / "scratch"))
        log_handle = (job_dir / "worker.log").open("w", encoding="utf-8")
        try:
            worker = "guarded_caption_worker.py" if kind == "ai_review" else "worker.py"
            self.process = subprocess.Popen([str(PYTHON), "-u", str(APP / worker),
                                             "--request", str(job_dir / "request.json")],
                                            cwd=APP, env=env, stdin=subprocess.DEVNULL,
                                            stdout=log_handle, stderr=subprocess.STDOUT, creationflags=HIDDEN)
        except Exception:
            self.job.update(status="failed", message="工作进程启动失败，请检查 Python 环境。")
            raise
        finally:
            log_handle.close()
        threading.Thread(target=self.monitor, args=(job_id, self.process, job_dir), daemon=True).start()
        return self.job

    def monitor(self, job_id, process, job_dir):
        applied_ai = set()
        try:
            while True:
                worker_state = read_json(job_dir / "status.json", {})
                with self.lock:
                    if not self.job or self.job["id"] != job_id:
                        return
                    if self.job["status"] not in {"cancelling", "cancelled"}:
                        if self.job["type"] in {"caption", "ai_review"}:
                            self.collect_ai_results(job_dir, applied_ai)
                        for key in ("status", "progress", "message", "log_tail", "output", "workflow", "workflow_name", "processed",
                                    "training_mode", "parent_lora", "added_steps", "cumulative_steps", "provenance",
                                    "retained_blocks", "blocks_to_swap", "optimizer_type") + REVIEW_METRICS:
                            if key in worker_state:
                                if key == "status" and worker_state[key] in TERMINAL:
                                    continue
                                self.job[key] = worker_state[key]
                code = process.poll()
                if code is not None:
                    break
                time.sleep(0.5)
            # Worker may have written its final status immediately before exit.
            final = read_json(job_dir / "status.json", {})
            with self.lock:
                if not self.job or self.job["id"] != job_id:
                    return
                if self.job["status"] in {"cancelling", "cancelled"}:
                    self.job.update(status="cancelled", message="任务已停止。已保存的描述和日志会保留。")
                else:
                    self.job.update({k: final[k] for k in ("status", "progress", "message", "log_tail", "output", "workflow", "workflow_name", "processed",
                                                         "training_mode", "parent_lora", "added_steps", "cumulative_steps", "provenance",
                                                         "retained_blocks", "blocks_to_swap", "optimizer_type") + REVIEW_METRICS if k in final})
                    if code != 0 or self.job["status"] not in TERMINAL:
                        tail = (job_dir / "worker.log").read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
                        self.job.update(status="failed", message="任务未能完成，请查看下方日志。", log_tail=tail)
                if self.job["type"] in {"caption", "ai_review"} and self.dataset:
                    self.collect_ai_results(job_dir, applied_ai)
                    self.scan_dataset(self.dataset["path"], remember=False)
                    if self.job["status"] == "completed":
                        self.job["message"] = f"AI 建议已生成 {final.get('processed', 0)} 张；当前训练描述保持原样，请检查并采纳。"
                atomic_json(job_dir / "result.json", self.job)
                if self.process is process:
                    self.process = None
        except Exception as error:
            with self.lock:
                if self.job and self.job["id"] == job_id:
                    try:
                        self.stop_process(process)
                    except Exception as stop_error:
                        self.job.update(status="running", message="读取结果失败，请点击停止任务。", log_tail=[str(error), str(stop_error)])
                    else:
                        self.job.update(status="failed", message="读取任务结果失败：" + str(error))
                        if self.process is process:
                            self.process = None

    def stop_process(self, process):
        if process and process.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=HIDDEN, timeout=20)
            else:
                process.terminate()
            process.wait(timeout=20)

    def cancel(self, include_external=False):
        with self.lock:
            self._sync_external_job()
            if not self.busy():
                return
            if self.process is None and not include_external:
                return
            self.job.update(status="cancelling", message="正在停止任务…")
            process = self.process
            ext_pid = self.job.get("trainer_pid") if process is None else None
            if process is not None:
                self.stop_process(process)
            elif include_external and isinstance(ext_pid, int) and ext_pid > 0 and _pid_alive(ext_pid):
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(ext_pid), "/T", "/F"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=HIDDEN, timeout=20)
            self.job.update(status="cancelled", message="任务已停止。已保存的描述和日志会保留。")

    def reset_job(self):
        with self.lock:
            self._sync_external_job()
            if self.process and self.process.poll() is None:
                raise RuntimeError("训练进程仍在运行，请先点击“停止任务”。")
            if self.job and self.job.get("status") not in TERMINAL and _pid_alive(self.job.get("trainer_pid")):
                raise RuntimeError("后台训练进程仍在运行，请先点击“停止任务”。")
            self.process = None
            self.external_job_id = None
            self.job = None
            self.recovery_signature = None

    def recover_job(self, data):
        job_id = data.get("job_id", "")
        if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", job_id):
            raise ValueError("任务编号无效。")
        jobs_root = (APP / "jobs").resolve(strict=True)
        source_dir = (jobs_root / job_id).resolve(strict=True)
        source_dir.relative_to(jobs_root)
        action = data.get("action", "")
        if action == "dismiss":
            if self.job and self.job.get("id") == job_id and self.job.get("status") not in TERMINAL and _pid_alive(self.job.get("trainer_pid")):
                raise RuntimeError("该任务仍在运行，请先停止任务。")
            atomic_json(source_dir / "recovery_dismissed.flag", {"dismissed_at": local_now().isoformat()})
            if self.job and self.job.get("id") == job_id:
                self.job = None
                self.external_job_id = None
            self.recovery_signature = None
            return None
        if action == "load_dataset":
            self.require_idle()
            old_req = read_json(source_dir / "request.json", {})
            old_tr = read_json(source_dir / "training.json", {})
            dataset_path = old_req.get("dataset")
            if not dataset_path or not Path(dataset_path).is_dir():
                raise ValueError("原素材文件夹已不存在，请手动重新选择文件夹。")
            self.scan_dataset(dataset_path)
            for key in ("trigger", "steps", "learning_rate", "memory_mode"):
                val = old_tr[key] if key in old_tr else old_req.get(key)
                if val is not None:
                    if key == "memory_mode" and val not in MEMORY_MODES:
                        continue
                    self.settings[key] = val
            self.save_config()
            return None
        if action == "install_checkpoint":
            checkpoint = data.get("checkpoint", "")
            installed = install_recovery_checkpoint(source_dir, checkpoint)
            exports = read_json(source_dir / "recovery_exports.json", [])
            if not isinstance(exports, list):
                exports = []
            exports.append({"checkpoint": checkpoint, "installed_at": local_now().isoformat(), **installed})
            atomic_json(source_dir / "recovery_exports.json", exports)
            self.available_loras(force=True)
            self.recovery_signature = None
            return {"installed": installed}
        if action == "resume":
            self.require_idle()
            old_req = read_json(source_dir / "request.json", {})
            old_tr = read_json(source_dir / "training.json", {})
            if old_req.get("type") not in {"train", "resume_train"}:
                raise ValueError("仅支持恢复训练任务。")
            try:
                steps = int(data.get("steps", old_req.get("steps", 300)))
            except (ValueError, TypeError):
                raise ValueError("续跑步数请填写整数。")
            if not 1 <= steps <= 1000000:
                raise ValueError("续跑步数须在 1–1000000 之间。")
            try:
                learning_rate = float(data.get("learning_rate", old_tr.get("learning_rate", old_req.get("learning_rate", 0.0001))))
            except (ValueError, TypeError):
                raise ValueError("学习率请填写有效数字。")
            if not math.isfinite(learning_rate) or not 0.0000001 <= learning_rate <= 0.001:
                raise ValueError("学习率须在 0.0000001–0.001 之间。")
            memory_mode = data.get("memory_mode", old_tr.get("memory_mode", old_req.get("memory_mode", self.recommended_memory_mode)))
            if memory_mode not in MEMORY_MODES:
                raise ValueError("请选择有效的显存模式。")
            self.settings["memory_mode"] = memory_mode
            self.save_config()
            checkpoint = str(data.get("checkpoint") or "")
            new_job_id = self.new_job("train")
            job_dir = APP / "jobs" / new_job_id
            job_dir.mkdir(parents=True)
            req = dict(old_req)
            req.update(
                type="resume_train",
                steps=steps,
                learning_rate=learning_rate,
                memory_mode=memory_mode,
                job_dir=str(job_dir),
                job_id=new_job_id,
                recovery_source_job=job_id,
                recovery_checkpoint=checkpoint,
            )
            self.job.update(training_mode="continue" if checkpoint else old_tr.get("training_mode", "new"),
                            parent_lora=checkpoint or old_req.get("resume_lora") or None,
                            added_steps=steps)
            atomic_json(job_dir / "request.json", req)
            env = os.environ.copy()
            env.update(PYTHONUTF8="1", HF_HOME=str(ROOT / "cache" / "huggingface"),
                       TEMP=str(ROOT / "scratch"), TMP=str(ROOT / "scratch"))
            log_handle = (job_dir / "worker.log").open("w", encoding="utf-8")
            try:
                self.process = subprocess.Popen([str(PYTHON), "-u", str(APP / "worker.py"),
                                                 "--request", str(job_dir / "request.json")],
                                                cwd=APP, env=env, stdin=subprocess.DEVNULL,
                                                stdout=log_handle, stderr=subprocess.STDOUT, creationflags=HIDDEN)
            except Exception:
                self.job.update(status="failed", message="恢复任务启动失败，请检查 Python 环境。")
                raise
            finally:
                log_handle.close()
            self.recovery_signature = None
            threading.Thread(target=self.monitor, args=(new_job_id, self.process, job_dir), daemon=True).start()
            return None
        raise ValueError("不支持的恢复操作。")

STATE = AppState()


class Handler(BaseHTTPRequestHandler):
    server_version = "AnimaTrainingUI/1.0"

    def log_message(self, format, *args):
        msg = str(args)
        if " /api/state " not in msg and " /api/health " not in msg:
            super().log_message(format, *args)

    def send_bytes(self, data, content_type, code=200, filename=None):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'self' http://127.0.0.1:8180 http://localhost:8180")
        if filename:
            self.send_header("Content-Disposition", "attachment; filename=\"workflow.json\"; filename*=UTF-8''" + quote(filename, safe=""))
        self.end_headers()
        self.wfile.write(data)

    def json(self, value, code=200):
        self.send_bytes(json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", code)

    def trusted_host(self):
        return self.headers.get("Host", "") in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

    def do_GET(self):
        if not self.trusted_host():
            return self.json({"error": "仅允许从本机地址访问。"}, 403)
        route = urlparse(self.path)
        try:
            if route.path == "/":
                page = (APP / "index.html").read_text(encoding="utf-8").replace("__API_TOKEN__", STATE.token)
                return self.send_bytes(page.encode("utf-8"), "text/html; charset=utf-8")
            if route.path == "/api/health":
                return self.json({"product": "anima-training-ui", "version": "1.0", "pid": os.getpid()})
            if route.path == "/api/state":
                return self.json(STATE.state())
            if route.path == "/api/loras":
                with STATE.lock:
                    return self.json({"loras": STATE.available_loras(force=True)})
            if route.path == "/api/folders":
                query = parse_qs(route.query)
                return self.json(STATE.folders(query.get("path", [""])[0]))
            if route.path == "/api/image":
                query = parse_qs(route.query)
                key = query.get("id", [""])[0]
                with STATE.lock:
                    item = STATE.images.get(key)
                    if not item:
                        return self.json({"error": "图片不存在。"}, 404)
                    path = Path(item["path"])
                    size = 2048 if query.get("full") == ["1"] else 384
                    cache_key = (key, path.stat().st_mtime_ns, size)
                    cached = STATE.thumbnail_cache.get(cache_key)
                if cached is None:
                    with Image.open(path) as source:
                        image = ImageOps.exif_transpose(source).convert("RGB")
                        image.thumbnail((size, size), Image.Resampling.LANCZOS)
                        stream = io.BytesIO()
                        image.save(stream, format="JPEG", quality=88)
                        cached = stream.getvalue()
                    with STATE.lock:
                        STATE.thumbnail_cache[cache_key] = cached
                        while len(STATE.thumbnail_cache) > 128:
                            STATE.thumbnail_cache.popitem(last=False)
                return self.send_bytes(cached, "image/jpeg")
            if route.path == "/api/workflow":
                query = parse_qs(route.query)
                with STATE.lock:
                    job = STATE.job
                    if not job or job["id"] != query.get("job", [""])[0] or job["status"] != "completed" or not job.get("workflow"):
                        return self.json({"error": "尚无已完成的工作流。"}, 404)
                    path = Path(job["workflow"]).resolve()
                    path.relative_to((COMFY / "user" / "default" / "workflows").resolve())
                return self.send_bytes(path.read_bytes(), "application/json; charset=utf-8", filename=path.name)
            if route.path == "/favicon.ico":
                return self.send_bytes(b"", "image/x-icon", 204)
            return self.json({"error": "页面不存在。"}, 404)
        except (ValueError, OSError) as error:
            return self.json({"error": str(error)}, 400)

    def do_POST(self):
        request_token = self.headers.get("X-API-Token") or self.headers.get("X-Anima-Token")
        if not self.trusted_host() or request_token != STATE.token:
            return self.json({"error": "请求验证失败，请刷新界面重试。"}, 403)
        origin = self.headers.get("Origin")
        if origin and origin not in {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}:
            return self.json({"error": "不允许跨站请求。"}, 403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 2 * 1024 * 1024 or length < 0:
                return self.json({"error": "请求内容过大。"}, 413)
            if "application/json" not in self.headers.get("Content-Type", ""):
                return self.json({"error": "请使用 JSON 请求。"}, 415)
            data = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("无效请求。")
            route = urlparse(self.path).path
            with STATE.lock:
                if route == "/api/open-dataset":
                    STATE.require_idle()
                    STATE.scan_dataset(data.get("path", ""))
                elif route == "/api/save-caption":
                    STATE.save_caption(data.get("id"), data.get("caption", ""))
                elif route == "/api/review-caption":
                    STATE.review_caption(data)
                elif route == "/api/preview-proposal-batch":
                    return self.json(STATE.preview_proposal_batch(data))
                elif route == "/api/apply-proposal":
                    STATE.apply_proposal(data)
                elif route == "/api/discard-proposal":
                    STATE.discard_proposal(data)
                elif route == "/api/assess-proposal":
                    return self.json(STATE.assess_proposal(data))
                elif route == "/api/ai-review":
                    STATE.start_worker("ai_review", data)
                elif route in {"/api/caption", "/api/train"}:
                    STATE.start_worker("caption" if route.endswith("caption") else "train", data)
                elif route == "/api/cancel":
                    STATE.cancel(include_external=True)
                elif route == "/api/reset-job":
                    STATE.reset_job()
                elif route == "/api/settings":
                    return self.json(STATE.update_settings(data))
                elif route == "/api/recover-job":
                    extra = STATE.recover_job(data)
                    if extra:
                        return self.json({**STATE.state(), **extra})
                else:
                    return self.json({"error": "接口不存在。"}, 404)
            return self.json(STATE.state())
        except RuntimeError as error:
            return self.json({"error": str(error)}, 409)
        except (ValueError, OSError) as error:
            return self.json({"error": str(error)}, 400)
        except Exception as error:
            return self.json({"error": "操作失败：" + str(error)}, 500)


def restore_completed_session(path):
    """Explicit, one-time maintenance restore; never resumes a GPU job."""
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to((APP / "backups").resolve()) or path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("维护会话记录位置或大小无效。")
    data = read_json(path, {})
    if not isinstance(data, dict):
        raise ValueError("维护会话记录格式无效。")
    job = data.get("job")
    if job is not None:
        if not isinstance(job, dict) or job.get("status") != "completed" or not re.fullmatch(r"\d{8}_\d{6}_[0-9a-f]{8}", str(job.get("id", ""))):
            raise ValueError("只允许恢复已完成任务的显示状态。")
        if job.get("workflow"):
            workflow = Path(job["workflow"]).resolve(strict=True)
            workflow.relative_to((COMFY / "user" / "default" / "workflows").resolve())
            if workflow.name != job.get("workflow_name"):
                raise ValueError("维护记录的工作流名称不一致。")
    with STATE.lock:
        STATE.require_idle()
        if data.get("dataset_path"):
            STATE.scan_dataset(data["dataset_path"], remember=False)
        STATE.job = job
        STATE.process = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8189)
    parser.add_argument("--restore-session", type=Path)
    args = parser.parse_args()
    if args.restore_session:
        restore_completed_session(args.restore_session)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    atomic_json(APP / "server-info.json", {"pid": os.getpid(), "port": args.port})
    print(f"Anima training UI: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        STATE.cancel()
        server.server_close()


if __name__ == "__main__":
    main()
