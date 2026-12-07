"""Read-only training snapshot importer and local, indexed prompt history.

This module never opens source images or writes to a training job. All persistent
state belongs to the separate SQLite database supplied by the caller.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
import hashlib
import importlib.util
import json
import re
import sqlite3
import threading
import unicodedata
import uuid
from pathlib import Path


LOCAL_TZ = timezone(timedelta(hours=8))
SCHEMA_VERSION = 1
_SHARED_LEXICON_PATH = Path(__file__).resolve().parent.parent / "training-ui" / "filename_tags.py"
_LEXICON_LOCK = threading.Lock()
_LEXICON_CACHE = {"sig": None, "alias_to_en": {}, "en_to_zh": {}}
_JP_OR_TRAD_RE = re.compile(r"[\u3040-\u30ff髪髮長馬雙藍紅暈臉內體頭裝襪褲視陽灘櫻黒広涙淚顔絵図歯変単売読帰悪遅臍恥門間輪羽]")


def _zh_rank(text):
    has_kana = bool(re.search(r"[\u3040-\u30ff]", text))
    has_jp_trad = bool(_JP_OR_TRAD_RE.search(text))
    return (1 if has_kana else 0, 1 if has_jp_trad else 0, len(text), text)


def _load_multilingual_lexicon():
    path = _SHARED_LEXICON_PATH
    try:
        st = path.stat()
        sig = (st.st_size, st.st_mtime_ns)
    except OSError:
        return {}, {}
    with _LEXICON_LOCK:
        if _LEXICON_CACHE["sig"] == sig:
            return _LEXICON_CACHE["alias_to_en"], _LEXICON_CACHE["en_to_zh"]
        alias_to_en = {}
        en_to_zh_candidates = {}
        try:
            spec = importlib.util.spec_from_file_location("_prompt_library_shared_filename_tags", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            raw_aliases = getattr(mod, "_ALIASES", {}) or {}
            synonyms = getattr(mod, "_TAGGER_SYNONYMS", {}) or {}
            for raw_k, raw_v in raw_aliases.items():
                k = " ".join(unicodedata.normalize("NFKC", str(raw_k)).casefold().replace("_", " ").split())
                v = " ".join(unicodedata.normalize("NFKC", str(raw_v)).casefold().replace("_", " ").split())
                if not k or not v:
                    continue
                targets = [v]
                for alt in synonyms.get(v, ()):
                    alt_norm = " ".join(unicodedata.normalize("NFKC", str(alt)).casefold().replace("_", " ").split())
                    if alt_norm and alt_norm not in targets:
                        targets.append(alt_norm)
                alias_to_en[k] = tuple(targets)
                if not k.isascii():
                    en_to_zh_candidates.setdefault(v, set()).add(str(raw_k).strip())
            # Also attach concise hints for tagger synonyms (e.g. black thighhighs -> 黑丝).
            for base_en, alt_list in synonyms.items():
                base_norm = " ".join(unicodedata.normalize("NFKC", str(base_en)).casefold().replace("_", " ").split())
                base_cands = en_to_zh_candidates.get(base_norm)
                if not base_cands:
                    continue
                for alt in alt_list:
                    alt_norm = " ".join(unicodedata.normalize("NFKC", str(alt)).casefold().replace("_", " ").split())
                    if alt_norm and alt_norm not in en_to_zh_candidates:
                        en_to_zh_candidates[alt_norm] = set(base_cands)
        except Exception:
            return _LEXICON_CACHE["alias_to_en"], _LEXICON_CACHE["en_to_zh"]
        en_to_zh = {}
        for en_key, zh_set in en_to_zh_candidates.items():
            ordered = sorted(zh_set, key=_zh_rank)
            simp_only = [item for item in ordered if not _JP_OR_TRAD_RE.search(item)]
            zh_only = simp_only or [item for item in ordered if not re.search(r"[\u3040-\u30ff]", item)]
            chosen = (zh_only or ordered)[:2]
            if chosen:
                en_to_zh[en_key] = " / ".join(chosen)
        _LEXICON_CACHE.update(sig=sig, alias_to_en=alias_to_en, en_to_zh=en_to_zh)
        return alias_to_en, en_to_zh


def now_iso():
    return datetime.now(LOCAL_TZ).isoformat(timespec="seconds")


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def split_caption(text):
    """Split comma/newline lists without splitting comma-containing brackets."""
    pairs = {"(": ")", "[": "]", "{": "}", "（": "）", "【": "】"}
    stack, chunk, parts = [], [], []
    for char in str(text):
        if char in pairs:
            stack.append(pairs[char])
        elif stack and char == stack[-1]:
            stack.pop()
        if char in ",，\n\r" and not stack:
            value = " ".join("".join(chunk).strip().split())
            if value:
                parts.append(value)
            chunk = []
        else:
            chunk.append(char)
    value = " ".join("".join(chunk).strip().split())
    if value:
        parts.append(value)
    unique = {}
    for value in parts:
        key = normalized(value)
        if key:
            unique.setdefault(key, value)
    return list(unique.items())


def term_kind(text):
    # A transparent heuristic, not a semantic classifier or an AI-derived tag.
    words = re.findall(r"\b\w+\b", text, flags=re.UNICODE)
    return "fragment" if len(words) > 10 or len(text) > 80 or (len(words) > 5 and text.rstrip().endswith((".", "。", "!", "！", "?", "？"))) else "tag"


def is_short_translatable_term(text, kind):
    if kind != "tag":
        return False
    clean = " ".join(str(text or "").split())
    if not clean or len(clean) > 45:
        return False
    return len(clean.split()) <= 4


def _basename(value):
    return re.split(r"[\\/]+", str(value or ""))[-1]


def _read_json(path, default=None):
    if not path.exists():
        return {} if default is None else default
    with path.open("r", encoding="utf-8-sig") as stream:
        return json.load(stream)


def _stat_signature(paths):
    parts = []
    for path in paths:
        try:
            stat = path.stat()
            parts.append((path.name, stat.st_size, stat.st_mtime_ns))
        except FileNotFoundError:
            parts.append((path.name, None, None))
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _truth(value):
    return value is True or str(value).lower() in {"1", "true", "yes", "on"}


def _params(params=None, **kwargs):
    result = dict(params or {})
    result.update(kwargs)
    return {key: value[0] if isinstance(value, list) and value else value for key, value in result.items()}


class Library:
    def __init__(self, db_path, jobs_root):
        self.db_path = Path(db_path).resolve()
        self.jobs_root = Path(jobs_root).resolve()
        # A database inside jobs could disturb the training service.
        if self.db_path == self.jobs_root or self.jobs_root in self.db_path.parents:
            raise ValueError("提示词库数据库必须保存在训练 jobs 目录之外")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._sync_lock = threading.Lock()
        with self._connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS observations (
                    job_id TEXT PRIMARY KEY, metadata_sig TEXT NOT NULL, request_type TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, author TEXT NOT NULL,
                    model TEXT NOT NULL, trigger TEXT NOT NULL, mode TEXT NOT NULL,
                    parent_model TEXT NOT NULL, dataset TEXT NOT NULL, status TEXT NOT NULL,
                    is_test INTEGER NOT NULL, requested_steps INTEGER NOT NULL,
                    completed_steps INTEGER NOT NULL, expected_images INTEGER NOT NULL,
                    metadata_sig TEXT NOT NULL, status_sig TEXT NOT NULL,
                    snapshot_sig TEXT NOT NULL DEFAULT '', warning TEXT NOT NULL DEFAULT '',
                    synced_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS captions (
                    hash TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS samples (
                    id INTEGER PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id),
                    image TEXT NOT NULL, source TEXT NOT NULL, image_hash TEXT NOT NULL,
                    caption_hash TEXT NOT NULL REFERENCES captions(hash),
                    UNIQUE(job_id,image));
                CREATE TABLE IF NOT EXISTS terms (
                    id INTEGER PRIMARY KEY, normalized TEXT NOT NULL UNIQUE,
                    text TEXT NOT NULL, kind TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS mentions (
                    sample_id INTEGER NOT NULL REFERENCES samples(id),
                    term_id INTEGER NOT NULL REFERENCES terms(id),
                    raw_text TEXT NOT NULL, is_trigger INTEGER NOT NULL,
                    PRIMARY KEY(sample_id,term_id));
                CREATE TABLE IF NOT EXISTS term_translations (
                    normalized TEXT PRIMARY KEY,
                    zh_text TEXT NOT NULL,
                    source TEXT NOT NULL,
                    model TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS idx_samples_image ON samples(image_hash);
                CREATE INDEX IF NOT EXISTS idx_samples_caption ON samples(caption_hash);
                CREATE INDEX IF NOT EXISTS idx_samples_job ON samples(job_id);
                CREATE INDEX IF NOT EXISTS idx_mentions_term ON mentions(term_id,sample_id);
                CREATE INDEX IF NOT EXISTS idx_jobs_filter ON jobs(status,is_test,author,created_at);
                CREATE INDEX IF NOT EXISTS idx_jobs_model ON jobs(model);
                CREATE INDEX IF NOT EXISTS idx_term_translations_zh ON term_translations(zh_text);
            """)
            row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            if row and int(row[0]) != SCHEMA_VERSION:
                raise ValueError("提示词库数据库版本不兼容，请保留数据库并升级程序")
            conn.execute("INSERT OR IGNORE INTO meta VALUES('schema_version',?)", (str(SCHEMA_VERSION),))
            check = conn.execute("PRAGMA quick_check").fetchone()[0]
            if check != "ok":
                raise sqlite3.DatabaseError(f"提示词库数据库检查失败：{check}")

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=10000")
            with conn:
                yield conn
        finally:
            conn.close()

    def _metadata(self, path, request, status, result, training, installed):
        dataset = request.get("dataset", "")
        if isinstance(dataset, dict):
            dataset = dataset.get("path", "")
        dataset = str(dataset or "")
        components = [part for part in re.split(r"[\\/]+", dataset) if part]
        is_test = any(part.casefold() in {"test-data", "continuation-test-data"} for part in components)
        is_test = is_test or _truth(request.get("is_test", False))
        current_status = str(status.get("status", "unknown"))
        # result.json is a terminal monitor record. Prefer it only if it actually
        # belongs to this job and is at least as new as the worker status.
        result_is_current = (not result.get("id") or result.get("id") == path.name)
        try:
            result_is_current = result_is_current and (path / "result.json").stat().st_mtime_ns >= (path / "status.json").stat().st_mtime_ns
        except FileNotFoundError:
            result_is_current = result_is_current and bool(result)
        if result_is_current and result.get("status") in {"completed", "failed", "cancelled"}:
            current_status = result["status"]
        effective_steps = result.get("completed_steps") if result_is_current and "completed_steps" in result else status.get("completed_steps")
        if current_status in {"starting", "cancelling", "queued", "preparing"}:
            current_status = "running"
        output = installed.get("output") or result.get("output") or status.get("output") or training.get("model_name") or training.get("name") or path.name
        model = _basename(output)
        if model and not model.endswith(".safetensors"):
            model += ".safetensors"
        author = str(training.get("material_author") or "")
        if not author:
            match = re.match(r"^\d{8}_\d{6}-(.+)-[^-]+(?:\.safetensors)?$", model)
            author = match.group(1) if match else (components[-1] if components else "未知作者")
        created = training.get("created_at") or result.get("created_at") or ""
        if not created:
            try:
                created = datetime.strptime(path.name[:15], "%Y%m%d_%H%M%S").replace(tzinfo=LOCAL_TZ).isoformat()
            except ValueError:
                created = datetime.fromtimestamp(path.stat().st_mtime, LOCAL_TZ).isoformat()
        parent = training.get("parent") or {}
        if not isinstance(parent, dict):
            parent = {}
        return {
            "id": path.name, "created_at": str(created), "author": author, "model": model,
            "trigger": str(training.get("trigger") or request.get("trigger") or ""),
            "mode": str(training.get("training_mode") or request.get("training_mode") or "new"),
            "parent_model": str(parent.get("name") or status.get("parent_lora") or ""),
            "dataset": dataset, "status": current_status, "is_test": int(is_test),
            "requested_steps": int(training.get("steps") or request.get("steps") or 0),
            "completed_steps": int(effective_steps or 0),
            "expected_images": int(training.get("images") or len(request.get("images") or [])),
        }

    def _snapshot(self, job_path):
        snapshot_path = job_path / "snapshot.json"
        if not snapshot_path.exists():
            return [], "尚无冻结描述快照，暂不计入词条统计"
        manifest = _read_json(snapshot_path, [])
        if not isinstance(manifest, list):
            raise ValueError("snapshot.json 不是有效图片清单")
        payload, seen = [], set()
        for entry in manifest:
            name = str(entry.get("image", ""))
            if not name or _basename(name) != name or name in {".", ".."} or name in seen:
                raise ValueError("冻结快照包含重复或不安全的图片名")
            seen.add(name)
            caption_path = job_path / "dataset" / (Path(name).stem + ".txt")
            # Resolve and validate the exact frozen caption location, never source.
            if caption_path.resolve().parent != (job_path / "dataset").resolve():
                raise ValueError("冻结描述路径超出当前任务")
            data = caption_path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            expected = entry.get("caption_sha256")
            if expected and digest != expected:
                raise ValueError(f"冻结描述完整性校验失败：{caption_path.name}")
            image_hash = str(entry.get("image_sha256") or "")
            if not re.fullmatch(r"[0-9a-fA-F]{64}", image_hash):
                raise ValueError("冻结快照缺少有效图片哈希，无法可靠去重")
            body = data.decode("utf-8-sig")
            payload.append({"image": name, "source": str(entry.get("source", "")),
                            "image_hash": image_hash.lower(), "caption_hash": digest,
                            "caption": body, "terms": split_caption(body)})
        return payload, ""

    def sync(self):
        if not self._sync_lock.acquire(blocking=False):
            return {"busy": True, "last_sync": self.summary().get("last_sync")}
        counters = {"imported_jobs": 0, "updated_jobs": 0, "unchanged_jobs": 0, "skipped_jobs": 0, "errors": []}
        try:
            if not self.jobs_root.is_dir():
                raise FileNotFoundError("未找到训练工作台 jobs 目录")
            with self._connection() as conn:
                known = {row["id"]: dict(row) for row in conn.execute("SELECT * FROM jobs")}
                observed = {row["job_id"]: dict(row) for row in conn.execute("SELECT * FROM observations")}
            for path in sorted(self.jobs_root.iterdir()):
                if not path.is_dir() or path.is_symlink():
                    continue
                meta_sig = _stat_signature([path / name for name in ("request.json", "training.json", "installed.json", "snapshot.json")])
                state_sig = _stat_signature([path / "status.json", path / "result.json"])
                old = known.get(path.name)
                previous = observed.get(path.name)
                if previous and previous["metadata_sig"] == meta_sig and previous["request_type"] != "train":
                    counters["skipped_jobs"] += 1
                    continue
                if old and old["metadata_sig"] == meta_sig and old["status_sig"] == state_sig:
                    counters["unchanged_jobs"] += 1
                    continue
                try:
                    request = _read_json(path / "request.json")
                    kind = str(request.get("type", ""))
                    if kind != "train":
                        with self._connection() as conn:
                            conn.execute("INSERT OR REPLACE INTO observations VALUES(?,?,?)", (path.name, meta_sig, kind))
                        counters["skipped_jobs"] += 1
                        continue
                    training = _read_json(path / "training.json")
                    status = _read_json(path / "status.json")
                    result = _read_json(path / "result.json")
                    installed = _read_json(path / "installed.json")
                    info = self._metadata(path, request, status, result, training, installed)
                    snap_sig = _stat_signature([path / "snapshot.json"])
                    payload, warning = None, old["warning"] if old else ""
                    if not old or not old["snapshot_sig"]:
                        payload, warning = self._snapshot(path)
                        if payload is not None and (path / "snapshot.json").exists() and info["expected_images"] and len(payload) != info["expected_images"]:
                            raise ValueError("冻结快照图片数量与训练记录不一致，暂缓导入")
                    elif old["snapshot_sig"] != snap_sig:
                        # Frozen history is immutable. Preserve it and report a
                        # changed snapshot rather than silently rewriting history.
                        warning = "冻结快照清单后来发生变化：保留首次导入历史，请检查原训练记录"
                    if not (path / "snapshot.json").exists():
                        snap_sig = ""
                    with self._connection() as conn:
                        info.update(metadata_sig=meta_sig, status_sig=state_sig,
                                    snapshot_sig=(old["snapshot_sig"] if old and old["snapshot_sig"] else snap_sig),
                                    warning=warning, synced_at=now_iso())
                        columns = list(info)
                        assignments = ",".join(f"{name}=excluded.{name}" for name in columns if name != "id")
                        conn.execute(f"INSERT INTO jobs({','.join(columns)}) VALUES({','.join('?' for _ in columns)}) ON CONFLICT(id) DO UPDATE SET {assignments}", tuple(info.values()))
                        if payload is not None:
                            for sample in payload:
                                conn.execute("INSERT OR IGNORE INTO captions(hash,body) VALUES(?,?)", (sample["caption_hash"], sample["caption"]))
                                conn.execute("INSERT OR IGNORE INTO samples(job_id,image,source,image_hash,caption_hash) VALUES(?,?,?,?,?)",
                                             (path.name, sample["image"], sample["source"], sample["image_hash"], sample["caption_hash"]))
                                sample_id = conn.execute("SELECT id FROM samples WHERE job_id=? AND image=?", (path.name, sample["image"])).fetchone()[0]
                                for key, raw in sample["terms"]:
                                    conn.execute("INSERT OR IGNORE INTO terms(normalized,text,kind) VALUES(?,?,?)", (key, raw, term_kind(raw)))
                                    term_id = conn.execute("SELECT id FROM terms WHERE normalized=?", (key,)).fetchone()[0]
                                    conn.execute("INSERT OR IGNORE INTO mentions VALUES(?,?,?,?)", (sample_id, term_id, raw, int(key == normalized(info["trigger"]))))
                        conn.execute("INSERT OR REPLACE INTO observations VALUES(?,?,?)", (path.name, meta_sig, kind))
                    counters["updated_jobs" if old else "imported_jobs"] += 1
                except (OSError, ValueError, TypeError, KeyError, UnicodeError, sqlite3.Error) as exc:
                    counters["errors"].append({"job_id": path.name, "message": str(exc)})
            counters["last_sync"] = now_iso()
            with self._connection() as conn:
                conn.execute("INSERT OR REPLACE INTO meta VALUES('last_sync',?)", (counters["last_sync"],))
                conn.execute("INSERT OR REPLACE INTO meta VALUES('last_result',?)", (json.dumps(counters, ensure_ascii=False),))
            return counters
        finally:
            self._sync_lock.release()

    def _where(self, params, alias="j"):
        clauses, values = [], []
        status = str(params.get("status", "completed") or "completed")
        if status != "all":
            statuses = [part for part in status.split(",") if part]
            clauses.append(f"{alias}.status IN ({','.join('?' for _ in statuses)})")
            values.extend(statuses)
        if not _truth(params.get("include_tests", False)):
            clauses.append(f"{alias}.is_test=0")
        if params.get("author"):
            clauses.append(f"{alias}.author=?")
            values.append(str(params["author"]))
        model = params.get("model") or params.get("lora")
        if model:
            clauses.append(f"{alias}.model=?")
            values.append(str(model))
        for key, operator in (("date_from", ">="), ("date_to", "<=")):
            if params.get(key):
                value = str(params[key])
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                    raise ValueError("日期格式应为 YYYY-MM-DD")
                clauses.append(f"substr({alias}.created_at,1,10){operator}?")
                values.append(value)
        return " AND ".join(clauses) or "1=1", values

    @staticmethod
    def _paging(params):
        page = max(1, int(params.get("page", 1) or 1))
        size = max(1, min(200, int(params.get("page_size", 50) or 50)))
        return page, size, (page - 1) * size

    def terms(self, params=None, **kwargs):
        params = _params(params, **kwargs)
        where, values = self._where(params)
        alias_to_en, en_to_zh = _load_multilingual_lexicon()
        terms_where, term_values = [], []
        query = normalized(params.get("q", ""))
        if query:
            match = params.get("match", "contains")
            query_space = " ".join(query.replace("_", " ").split())
            if match == "exact":
                targets = list(alias_to_en.get(query_space, ()))
                if targets:
                    terms_where.append(
                        f"(t.normalized=? OR t.normalized IN ({','.join('?' for _ in targets)}) "
                        "OR LOWER(COALESCE(tt.zh_text,''))=?)"
                    )
                    term_values.extend([query] + targets + [query])
                else:
                    terms_where.append("(t.normalized=? OR LOWER(COALESCE(tt.zh_text,''))=?)")
                    term_values.extend([query, query])
            elif match == "prefix":
                matched_targets = []
                for alias, targets in sorted(alias_to_en.items(), key=lambda kv: (len(kv[0]), kv[0])):
                    if alias.startswith(query_space):
                        for t in targets:
                            if t not in matched_targets:
                                matched_targets.append(t)
                            if len(matched_targets) >= 24:
                                break
                    if len(matched_targets) >= 24:
                        break
                ors = ["(t.normalized>=? AND t.normalized<?)", "(LOWER(COALESCE(tt.zh_text,''))>=? AND LOWER(COALESCE(tt.zh_text,''))<?)"]
                vals = [query, query + "\U0010ffff", query, query + "\U0010ffff"]
                if matched_targets:
                    ors.extend(["instr(t.normalized,?)>0"] * len(matched_targets))
                    vals.extend(matched_targets)
                terms_where.append("(" + " OR ".join(ors) + ")")
                term_values.extend(vals)
            else:
                matched_targets = []
                exact_targets = list(alias_to_en.get(query_space, ()))
                for t in exact_targets:
                    if t not in matched_targets:
                        matched_targets.append(t)
                for alias, targets in sorted(alias_to_en.items(), key=lambda kv: (kv[0] != query_space, len(kv[0]), kv[0])):
                    if query_space in alias:
                        for t in targets:
                            if t not in matched_targets:
                                matched_targets.append(t)
                            if len(matched_targets) >= 32:
                                break
                    if len(matched_targets) >= 32:
                        break
                ors = ["instr(t.normalized,?)>0", "instr(LOWER(COALESCE(tt.zh_text,'')),?)>0"]
                vals = [query, query]
                if matched_targets:
                    ors.extend(["instr(t.normalized,?)>0"] * len(matched_targets))
                    vals.extend(matched_targets)
                terms_where.append("(" + " OR ".join(ors) + ")")
                term_values.extend(vals)
        if params.get("kind") in {"tag", "fragment"}:
            terms_where.append("t.kind=?")
            term_values.append(params["kind"])
        if terms_where:
            where += " AND " + " AND ".join(terms_where)
        page, size, offset = self._paging(params)
        ordering = {"images": "image_count DESC,mention_count DESC,t.normalized ASC", "jobs": "job_count DESC,image_count DESC,t.normalized ASC",
                    "mentions": "mention_count DESC,image_count DESC,t.normalized ASC", "recent": "last_used DESC,image_count DESC,t.normalized ASC",
                    "name": "t.normalized ASC"}.get(params.get("sort"), "image_count DESC,mention_count DESC,t.normalized ASC")
        aggregate = f"""SELECT t.id,t.text,t.normalized,t.kind,COUNT(DISTINCT s.image_hash) image_count,
                       COUNT(DISTINCT j.id) job_count,COUNT(*) mention_count,
                       MIN(j.created_at) first_used,MAX(j.created_at) last_used,MAX(m.is_trigger) is_trigger,
                       MAX(COALESCE(tt.zh_text,'')) db_zh
                       FROM terms t JOIN mentions m ON m.term_id=t.id JOIN samples s ON s.id=m.sample_id
                       JOIN jobs j ON j.id=s.job_id
                       LEFT JOIN term_translations tt ON tt.normalized=t.normalized
                       WHERE {where} GROUP BY t.id"""
        with self._connection() as conn:
            base_where, base_values = self._where(params)
            total_images = conn.execute(f"SELECT COUNT(DISTINCT s.image_hash) FROM samples s JOIN jobs j ON j.id=s.job_id WHERE {base_where}", base_values).fetchone()[0]
            args = values + term_values
            total = conn.execute(f"SELECT COUNT(*) FROM ({aggregate})", args).fetchone()[0]
            rows = conn.execute(aggregate + f" ORDER BY {ordering} LIMIT ? OFFSET ?", args + [size, offset]).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            norm_key = " ".join(str(item["normalized"]).replace("_", " ").split())
            db_zh = str(item.pop("db_zh", "") or "").strip()
            zh_hint = db_zh or en_to_zh.get(norm_key, "")
            item.update(term=item["text"], zh_hint=zh_hint,
                        coverage=item["image_count"] / total_images if total_images else 0,
                        is_trigger=bool(item["is_trigger"]))
            items.append(item)
        return {"items": items, "total": total, "page": page, "page_size": size, "total_images": total_images}

    def sources(self, term_id, params=None, **kwargs):
        params = _params(params, **kwargs)
        where, values = self._where(params)
        page, size, offset = self._paging(params)
        with self._connection() as conn:
            term = conn.execute("SELECT id,text,kind FROM terms WHERE id=?", (int(term_id),)).fetchone()
            if not term:
                raise KeyError("未找到该词条")
            sql = f"""FROM mentions m JOIN samples s ON s.id=m.sample_id JOIN jobs j ON j.id=s.job_id
                      JOIN captions c ON c.hash=s.caption_hash WHERE m.term_id=? AND {where}"""
            total = conn.execute("SELECT COUNT(*) " + sql, [int(term_id)] + values).fetchone()[0]
            rows = conn.execute("""SELECT j.id job_id,j.status job_status,j.created_at trained_at,j.author,j.model,
                                 j.mode,j.parent_model,j.trigger,j.is_test,j.requested_steps,j.completed_steps,
                                 s.image,s.source,s.image_hash image_sha256,s.caption_hash caption_sha256,
                                 c.body caption,m.raw_text,m.is_trigger """ + sql + " ORDER BY j.created_at DESC,s.image ASC LIMIT ? OFFSET ?",
                                [int(term_id)] + values + [size, offset]).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            item.update(status=item["job_status"], lora=item["model"], snapshot_image=item["image"], source_path=item["source"],
                        image_hash=item["image_sha256"], caption_hash=item["caption_sha256"], training_mode=item["mode"])
            items.append(item)
        return {"term": dict(term), "items": items, "total": total, "page": page, "page_size": size}

    def history(self, image_hash, params=None, **kwargs):
        """All stored caption versions for one image, with explicit job status."""
        if not re.fullmatch(r"[0-9a-fA-F]{64}", str(image_hash)):
            raise ValueError("无效图片哈希")
        params = _params(params, **kwargs)
        params.setdefault("status", "all")
        where, values = self._where(params)
        with self._connection() as conn:
            rows = conn.execute(f"""SELECT j.id job_id,j.status,j.author,j.model,j.mode,j.parent_model,j.created_at trained_at,s.image,s.source,
                                  s.caption_hash caption_sha256,c.body caption FROM samples s JOIN jobs j ON j.id=s.job_id
                                  JOIN captions c ON c.hash=s.caption_hash WHERE s.image_hash=? AND {where}
                                  ORDER BY j.created_at DESC""", [image_hash.lower()] + values).fetchall()
        return {"image_sha256": image_hash.lower(), "items": [dict(row) for row in rows], "total": len(rows)}

    def jobs(self, params=None, **kwargs):
        params = _params(params, **kwargs)
        params.setdefault("status", "all")
        where, values = self._where(params)
        with self._connection() as conn:
            rows = conn.execute(f"SELECT j.*,(SELECT COUNT(*) FROM samples s WHERE s.job_id=j.id) imported_images FROM jobs j WHERE {where} ORDER BY j.created_at DESC", values).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            for key in ("metadata_sig", "status_sig", "snapshot_sig"):
                item.pop(key, None)
            item["is_test"] = bool(item["is_test"])
            item["trained_at"] = item["created_at"]
            items.append(item)
        return {"items": items, "total": len(items)}

    def untranslated_terms(self, limit=None):
        _, en_to_zh = _load_multilingual_lexicon()
        with self._connection() as conn:
            rows = conn.execute("""
                SELECT t.normalized,t.text,t.kind,
                       COALESCE(COUNT(DISTINCT CASE WHEN j.is_test=0 AND j.status='completed' THEN s.image_hash END), 0) AS freq,
                       COALESCE(MAX(m.is_trigger), 0) AS always_trigger,
                       COALESCE(MIN(m.is_trigger), 1) AS min_trigger
                FROM terms t
                LEFT JOIN mentions m ON m.term_id=t.id
                LEFT JOIN samples s ON s.id=m.sample_id
                LEFT JOIN jobs j ON j.id=s.job_id
                LEFT JOIN term_translations tt ON tt.normalized=t.normalized
                WHERE tt.normalized IS NULL AND t.kind='tag'
                GROUP BY t.id
                ORDER BY freq DESC, t.normalized ASC
            """).fetchall()
        pending = []
        for row in rows:
            if not is_short_translatable_term(row["text"], row["kind"]):
                continue
            # Skip pure LoRA trigger tokens (never used as ordinary descriptive tags)
            if row["always_trigger"] == 1 and row["min_trigger"] == 1:
                continue
            norm_space = " ".join(str(row["normalized"]).replace("_", " ").split())
            if norm_space in en_to_zh:
                continue
            pending.append({"normalized": row["normalized"], "text": row["text"], "kind": row["kind"]})
            if limit is not None and len(pending) >= int(limit):
                break
        return pending

    def save_translations(self, rows, source="qwen", model=""):
        if not rows:
            return 0
        stamp = now_iso()
        payload = [
            (str(row["normalized"]), str(row["zh_text"]).strip(), str(source), str(model), stamp)
            for row in rows
            if row.get("normalized") and str(row.get("zh_text") or "").strip()
        ]
        if not payload:
            return 0
        with self._connection() as conn:
            conn.executemany(
                "INSERT INTO term_translations(normalized,zh_text,source,model,updated_at) VALUES(?,?,?,?,?) "
                "ON CONFLICT(normalized) DO UPDATE SET zh_text=excluded.zh_text,source=excluded.source,"
                "model=excluded.model,updated_at=excluded.updated_at",
                payload,
            )
        return len(payload)

    def translation_stats(self):
        _, en_to_zh = _load_multilingual_lexicon()
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT t.normalized, t.text, t.kind, tt.normalized AS db_norm "
                "FROM terms t LEFT JOIN term_translations tt ON tt.normalized=t.normalized "
                "WHERE t.kind='tag'"
            ).fetchall()
        total = 0
        translated = 0
        for row in rows:
            if not is_short_translatable_term(row["text"], row["kind"]):
                continue
            total += 1
            if row["db_norm"] is not None:
                translated += 1
            else:
                norm_space = " ".join(str(row["normalized"]).replace("_", " ").split())
                if norm_space in en_to_zh:
                    translated += 1
        return {"total": total, "translated": translated}

    def summary(self, params=None, **kwargs):
        params = _params(params, **kwargs)
        with self._connection() as conn:
            def counts(status):
                return dict(conn.execute("""SELECT COUNT(DISTINCT j.id) jobs,COUNT(DISTINCT s.image_hash) images,
                                           COUNT(DISTINCT m.term_id) terms,COUNT(DISTINCT s.id) captions
                                           FROM jobs j LEFT JOIN samples s ON s.job_id=j.id LEFT JOIN mentions m ON m.sample_id=s.id
                                           WHERE j.is_test=0 AND j.status=?""", (status,)).fetchone())
            completed, running = counts("completed"), counts("running")
            last = conn.execute("SELECT value FROM meta WHERE key='last_sync'").fetchone()
            result = conn.execute("SELECT value FROM meta WHERE key='last_result'").fetchone()
            errors = json.loads(result[0]).get("errors", []) if result else []
            warnings = [row[0] for row in conn.execute("SELECT id||'：'||warning FROM jobs WHERE warning<>''")]
            warnings.extend(f"{item.get('job_id','')}：{item.get('message','')}" for item in errors)
            authors = [row[0] for row in conn.execute("SELECT DISTINCT author FROM jobs WHERE is_test=0 ORDER BY author")]
            models = [row[0] for row in conn.execute("SELECT DISTINCT model FROM jobs WHERE is_test=0 ORDER BY created_at DESC")]
            status_counts = {row[0]: row[1] for row in conn.execute("SELECT status,COUNT(*) FROM jobs WHERE is_test=0 GROUP BY status")}
            test_count = conn.execute("SELECT COUNT(*) FROM jobs WHERE is_test=1").fetchone()[0]
            total_versions = conn.execute("SELECT COUNT(DISTINCT s.caption_hash) FROM samples s JOIN jobs j ON j.id=s.job_id WHERE j.is_test=0").fetchone()[0]
        return {"completed_jobs": completed["jobs"], "completed_images": completed["images"],
                "completed_terms": completed["terms"], "completed_captions": completed["captions"],
                "running_jobs": running["jobs"], "running_images": running["images"],
                "last_sync": last[0] if last else None, "authors": authors, "models": models,
                "warnings": warnings, "status_counts": status_counts, "excluded_test_jobs": test_count,
                "caption_versions": total_versions, "translation": self.translation_stats(),
                "db_path": str(self.db_path), "jobs_root": str(self.jobs_root)}

    def backup(self, path=None):
        destination = Path(path) if path else self.db_path.parent / "backups" / ("prompt-library-" + datetime.now(LOCAL_TZ).strftime("%Y%m%d_%H%M%S_%f") + ".sqlite")
        destination = destination.resolve()
        if destination == self.db_path or destination == self.jobs_root or self.jobs_root in destination.parents:
            raise ValueError("备份路径不能覆盖数据库或写入训练 jobs 目录")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError("备份文件已存在")
        temporary = destination.with_name("." + destination.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            with self._connection() as source:
                target = sqlite3.connect(temporary)
                try:
                    source.backup(target)
                    target.execute("PRAGMA journal_mode=DELETE")
                    if target.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                        raise sqlite3.DatabaseError("备份数据库完整性检查失败")
                finally:
                    target.close()
            if destination.exists():
                raise FileExistsError("备份文件已存在")
            temporary.rename(destination)
        finally:
            for suffix in ("", "-wal", "-shm", "-journal"):
                candidate = Path(str(temporary) + suffix)
                if candidate.exists():
                    candidate.unlink()
        return {"path": str(destination), "filename": destination.name, "size": destination.stat().st_size, "created_at": now_iso()}

    @contextmanager
    def stable_read(self):
        """Hold off this service's importer during a multi-page export."""
        with self._sync_lock:
            yield

    def export_rows(self, params=None, **kwargs):
        params = _params(params, **kwargs)
        params.update(page=1, page_size=200)
        items = []
        with self.stable_read():
            while True:
                result = self.terms(params)
                items.extend(result["items"])
                if len(items) >= result["total"]:
                    break
                params["page"] += 1
        return items
