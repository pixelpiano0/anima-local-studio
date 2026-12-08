"""Zero-dependency asset health checker, dry-run simulator & multi-mirror resumable SHA-256 downloader for Anima Local Studio."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "assets.manifest.json"
RUNTIME_DIR = PROJECT_ROOT / ".runtime"
SEVEN_ZIP_EXE = RUNTIME_DIR / "tools" / "7zr.exe"
SEVEN_ZIP_URL = "https://www.7-zip.org/a/7zr.exe"
SEVEN_ZIP_BYTES = 602624
SEVEN_ZIP_SHA256 = "256feca8e274e5da655e2a284fabafd9f554365eb164862089dacd4e8276d282"

NPM_7ZIP_TGZ_URL = "https://registry.npmmirror.com/7zip-bin/-/7zip-bin-5.2.0.tgz"
NPM_7ZA_MEMBER = "package/win/x64/7za.exe"
NPM_7ZA_SHA256 = "b0cfdeaf429f5cc53f85123dd8f5a5feb92c19d31aa34df257edf9a26be05f95"

# Curated 2026 active GitHub Release mirrors supporting HTTP 206 Range resume & binary passthrough
DEFAULT_GH_PROXIES: tuple[str, ...] = (
    "https://edgeone.gh-proxy.com",
    "https://gh-proxy.org",
    "https://gh-proxy.com",
    "https://hk.gh-proxy.com",
)

USER_AGENT = "AnimaLocalStudio-Setup/1.0"
CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming chunks for responsive low-speed failover detection
LOW_SPEED_FLOOR_BPS = 128 * 1024  # Auto-switch mirror if sustained < 128 KiB/s while backup mirrors remain
LOW_SPEED_WARMUP_SEC = 10.0
LOW_SPEED_WINDOW_SEC = 8.0

EXPECTED_MAGIC_BY_SUFFIX: dict[str, bytes] = {
    ".7z": b"7z\xbc\xaf\x27\x1c",
    ".zip": b"PK\x03\x04",
    ".whl": b"PK\x03\x04",
    ".exe": b"MZ",
}
TEXT_ASSET_SUFFIXES = {".csv", ".txt", ".json", ".yaml", ".yml"}


class _MirrorSwitchError(RuntimeError):
    """Raised when the current mirror returns invalid headers/magic or sustained ultra-low speed."""


def fmt_size(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "动态大小"
    val = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.2f} TiB"


def sha256_file(path: Path, label: str = "") -> str:
    total = path.stat().st_size
    done = 0
    h = hashlib.sha256()
    last_print = 0.0
    read_sz = 4 * 1024 * 1024
    with path.open("rb") as f:
        while True:
            chunk = f.read(read_sz)
            if not chunk:
                break
            h.update(chunk)
            done += len(chunk)
            now = time.monotonic()
            if label and total > 64 * 1024 * 1024 and (now - last_print >= 0.4 or done == total):
                pct = done * 100.0 / total if total else 100.0
                print(f"\r  [SHA-256 核验] {label}: {pct:5.1f}% ({fmt_size(done)} / {fmt_size(total)})", end="", flush=True)
                last_print = now
    if label and total > 64 * 1024 * 1024:
        print()
    return h.hexdigest()


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def detect_hf_base(mode: str) -> tuple[str, bool]:
    """Return (hf_base_url, use_cn_acceleration)."""
    if mode == "cn":
        print("[下载源策略] 已启用全链路国内加速：HuggingFace -> hf-mirror.com | GitHub Releases -> 多节点加速池自动竞速回退")
        return "https://hf-mirror.com", True
    if mode == "official":
        print("[下载源策略] 已指定纯官方直连源 (huggingface.co + github.com)")
        return "https://huggingface.co", False
    try:
        req = urllib.request.Request(
            "https://huggingface.co/api/models/SmilingWolf/wd-vit-tagger-v3",
            headers={"User-Agent": USER_AGENT},
        )
        with urllib.request.urlopen(req, timeout=3.5) as resp:
            if resp.status == 200:
                print("[网络探测] 直连 https://huggingface.co 响应正常，优先使用官方源（若 GitHub 直连低速将自动无缝切国内加速池）。")
                return "https://huggingface.co", False
    except Exception:
        pass
    print("[网络探测] 直连海外源超时或受限，已自动启用全链路国内加速（hf-mirror.com + GitHub 多节点加速池）！")
    return "https://hf-mirror.com", True


def _dedupe_urls(urls: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for u in urls:
        u_clean = u.strip()
        if u_clean and u_clean not in seen:
            seen.add(u_clean)
            out.append(u_clean)
    return out


def build_candidate_urls(
    asset: dict,
    *,
    hf_base: str,
    use_cn: bool,
    gh_proxy: str = "",
    mirror_mode: str = "auto",
) -> list[str]:
    """
    Build an ordered list of candidate download URLs for an asset across primary + fallback URLs,
    HuggingFace mirror, and verified GitHub Release proxy pool.
    """
    raw_urls = [asset["url"], *asset.get("fallback_urls", [])]
    custom_gh = gh_proxy.strip().rstrip("/")

    # In China mode (without an explicit custom --gh-proxy override), prefer HuggingFace/hf-mirror
    # fallback URLs ahead of GitHub Release URLs when an asset is mirrored on both (e.g. RealESRGAN).
    if use_cn and not custom_gh:
        hf_first = [u for u in raw_urls if u.startswith("https://huggingface.co/")]
        others = [u for u in raw_urls if not u.startswith("https://huggingface.co/")]
        raw_urls = hf_first + others

    primary_candidates: list[str] = []
    tail_fallbacks: list[str] = []

    for u in raw_urls:
        if u.startswith("https://huggingface.co/"):
            suffix = u[len("https://huggingface.co/"):]
            if hf_base != "https://huggingface.co":
                primary_candidates.append(f"{hf_base.rstrip('/')}/{suffix}")
                if mirror_mode != "official":
                    tail_fallbacks.append(u)
            else:
                primary_candidates.append(u)
                if mirror_mode == "auto":
                    tail_fallbacks.append(f"https://hf-mirror.com/{suffix}")
        elif u.startswith("https://github.com/"):
            if custom_gh:
                primary_candidates.append(f"{custom_gh}/{u}")
            if use_cn:
                for px in DEFAULT_GH_PROXIES:
                    primary_candidates.append(f"{px.rstrip('/')}/{u}")
                tail_fallbacks.append(u)
            elif mirror_mode == "official":
                primary_candidates.append(u)
            else:
                # auto mode where huggingface.co was reachable (e.g. overseas or split-tunnel proxy):
                # try direct GitHub first, but keep domestic GH proxies ready if direct GitHub crawls < 128 KiB/s!
                primary_candidates.append(u)
                for px in DEFAULT_GH_PROXIES:
                    tail_fallbacks.append(f"{px.rstrip('/')}/{u}")
        else:
            primary_candidates.append(u)

    return _dedupe_urls(primary_candidates + tail_fallbacks)


def file_matches_magic(path: Path) -> tuple[bool, str]:
    expected_magic = EXPECTED_MAGIC_BY_SUFFIX.get(path.suffix.lower())
    if not expected_magic:
        return True, ""
    try:
        with path.open("rb") as f:
            head = f.read(len(expected_magic))
        if head != expected_magic:
            return False, f"文件头魔数不匹配 ({head.hex()} != {expected_magic.hex()})"
        return True, ""
    except Exception as exc:
        return False, f"读取文件头失败 ({exc})"


def check_asset(asset: dict, *, verify_hash: bool = False) -> tuple[bool, str]:
    kind = asset["kind"]
    if kind == "file":
        target = PROJECT_ROOT / asset["target"]
        if not target.is_file():
            return False, "缺失"
        expected_bytes = asset.get("bytes")
        actual_bytes = target.stat().st_size
        if expected_bytes is not None and actual_bytes != expected_bytes:
            return False, f"大小不符 (当前 {fmt_size(actual_bytes)} != 期望 {fmt_size(expected_bytes)})"
        if verify_hash and asset.get("sha256"):
            digest = sha256_file(target, asset["id"])
            if digest.lower() != asset["sha256"].lower():
                return False, f"SHA-256 校验失败 ({digest[:12]}...)"
            return True, f"已就绪且哈希一致 ({fmt_size(actual_bytes)})"
        return True, f"已就绪 ({fmt_size(actual_bytes)})"
    else:
        ready_path = PROJECT_ROOT / asset["ready_check"]
        if ready_path.is_file():
            return True, f"已解压就绪 ({asset['ready_check']})"
        return False, "未解压/缺失"


def print_status_report(
    manifest: dict,
    *,
    verify_hash: bool = False,
    simulate_fresh: bool = False,
    simulated_ready_ids: set[str] | None = None,
    simulated_train_py: bool = False,
) -> bool:
    print("\n" + "=" * 78)
    if simulate_fresh and simulated_ready_ids is None:
        print(" Anima Local Studio — 环境与资产体检报告 [演练模拟：空白电脑首次克隆状态]")
    elif simulate_fresh and simulated_ready_ids is not None:
        print(" Anima Local Studio — 环境与资产体检报告 [演练模拟：所选套餐部署完成后状态]")
    else:
        print(" Anima Local Studio — 本地运行环境与模型资产体检报告")
    print("=" * 78)

    if simulate_fresh:
        train_py_ok = simulated_train_py
        comfy_py_ok = bool(simulated_ready_ids and "comfyui-portable" in simulated_ready_ids)
    else:
        train_py_ok = (PROJECT_ROOT / "Anima-Training" / "python" / "python.exe").is_file()
        comfy_py_ok = (PROJECT_ROOT / "ComfyUI-Local" / "ComfyUI_windows_portable" / "python_embeded" / "python.exe").is_file()

    print(f" [运行环境] 训练 Python (Anima-Training/python) : {'[OK] 已就绪' if train_py_ok else '[--] 未初始化'}")
    print(f" [运行环境] 生图 Python (ComfyUI python_embeded): {'[OK] 已就绪' if comfy_py_ok else '[--] 未解压'}")

    current_cat = ""
    all_core_ok = True
    full_ids = set(manifest["profiles"]["full"]["assets"])
    for asset in manifest["assets"]:
        cat = asset.get("category", "其他")
        if cat != current_cat:
            current_cat = cat
            print(f"\n --- {cat} ---")
        if simulate_fresh:
            if simulated_ready_ids and asset["id"] in simulated_ready_ids:
                ok = True
                size_note = fmt_size(asset.get("bytes"))
                detail = f"演练已就绪 ({size_note})"
            else:
                ok = False
                size_note = fmt_size(asset.get("bytes"))
                detail = f"待下载 ({size_note})"
        else:
            ok, detail = check_asset(asset, verify_hash=verify_hash)

        is_optional = asset["id"] not in full_ids
        tag = "[OK]" if ok else ("[可选]" if is_optional else "[缺失]")
        if not ok and not is_optional:
            all_core_ok = False
        print(f"  {tag:6s} {asset['id']:22s} | {asset['name']} -> {detail}")

    print("=" * 78 + "\n")
    return all_core_ok


def _expected_magic_for_asset(asset: dict) -> bytes | None:
    if asset["kind"] == "archive_7z":
        return EXPECTED_MAGIC_BY_SUFFIX[".7z"]
    if asset["kind"] == "archive_zip":
        return EXPECTED_MAGIC_BY_SUFFIX[".zip"]
    target_rel = asset.get("target", "")
    return EXPECTED_MAGIC_BY_SUFFIX.get(Path(target_rel).suffix.lower())


def probe_remote_url(url: str, expected_bytes: int | None, expected_magic: bytes | None = None) -> tuple[bool, str]:
    """Lightweight 16-byte Range probe verifying HTTP reachability, Content-Type & binary magic header (0 disk writes)."""
    end_byte = max(15, len(expected_magic) - 1) if expected_magic else 0
    headers = {"User-Agent": USER_AGENT, "Range": f"bytes=0-{end_byte}"}
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=7.5) as resp:
            status = getattr(resp, "status", 200)
            ct = (resp.headers.get("Content-Type") or "").lower()
            cr = resp.headers.get("Content-Range", "")
            cl = resp.headers.get("Content-Length", "")
            sample = resp.read(end_byte + 1)

            if "text/html" in ct:
                return False, f"拦截/错误页 (HTTP {status}, Content-Type=text/html)"
            if expected_magic and not sample.startswith(expected_magic):
                return False, f"二进制魔数不符 (首字节={sample[:6].hex()})"

            remote_total = None
            m = re.search(r"/(\d+)$", cr)
            if m:
                remote_total = int(m.group(1))
            elif status == 200 and cl.isdigit():
                remote_total = int(cl)

            if expected_bytes is not None and remote_total is not None:
                if remote_total == expected_bytes:
                    return True, f"HTTP {status} 连通 | 远端体积 {fmt_size(remote_total)} 与清单一致"
                return False, f"HTTP {status} 体积异常 | 远端 {remote_total} != 清单 {expected_bytes}"
            if remote_total is not None:
                return True, f"HTTP {status} 连通 | 远端体积 {fmt_size(remote_total)}"
            return True, f"HTTP {status} 连通"
    except Exception as exc:
        return False, f"探测超时或受限 ({exc.__class__.__name__}: {exc})"


def simulate_install_asset(
    asset: dict,
    *,
    hf_base: str,
    use_cn: bool,
    gh_proxy: str = "",
    mirror_mode: str = "auto",
) -> None:
    candidates = build_candidate_urls(asset, hf_base=hf_base, use_cn=use_cn, gh_proxy=gh_proxy, mirror_mode=mirror_mode)
    expected_magic = _expected_magic_for_asset(asset)
    kind = asset["kind"]
    total = asset.get("bytes") or (1960 * 1024 * 1024)
    print(f"[演练下载] {asset['name']} (候选源池: {len(candidates)} 个节点)")

    chosen_url = candidates[0]
    probe_msg = ""
    for idx, cand in enumerate(candidates):
        ok, msg = probe_remote_url(cand, asset.get("bytes"), expected_magic)
        if ok:
            chosen_url = cand
            prefix_tag = "首选直通" if idx == 0 else f"自动切源 #{idx + 1} 成功"
            probe_msg = f"[{prefix_tag}] {msg}"
            break
        print(f"  [候选源 #{idx + 1} 跳过] {cand} -> {msg}")
    if not probe_msg:
        probe_msg = "所有候选源当前网络探测受限"

    print(f"  命中下载源: {chosen_url}")
    print(f"  [直链实测] {probe_msg}（0 字节写入磁盘）")

    steps = [
        (0.18, "模拟高速拉取..."),
        (0.42, "模拟低速/抖动保护 (.part 断点)..."),
        (0.42, "模拟多节点 HTTP 206 无缝续传..."),
        (0.78, "模拟满速拉取..."),
        (1.00, "下载流结束"),
    ]
    for ratio, note in steps:
        done = int(total * ratio)
        pct = ratio * 100.0
        print(f"\r  [演练进度] {pct:5.1f}% | {fmt_size(done)} / {fmt_size(asset.get('bytes'))} | {note:<30s}", end="", flush=True)
        time.sleep(0.12)
    print()

    if asset.get("sha256"):
        print(f"  [演练校验] 流式核验 64 位 SHA-256 == {asset['sha256'][:16]}... [通过]")
    if kind == "file":
        print(f"  [演练落盘] 原子替换 .part -> {asset['target']}（未触碰本机真实文件）\n")
    elif kind == "archive_zip":
        print(f"  [演练解压] zipfile 自动剥离顶层目录解压至 -> {asset['extract_to']}")
        print(f"  [演练就绪] 校验入口文件 -> {asset['ready_check']}\n")
    elif kind == "archive_7z":
        print(f"  [演练解压] 自动调用 .runtime/tools/7zr.exe 解压至 -> {asset['extract_to']}")
        print(f"  [演练就绪] 校验入口文件 -> {asset['ready_check']}\n")


def _load_part_total(meta_path: Path) -> int | None:
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        val = data.get("total_bytes")
        return int(val) if isinstance(val, int) and val > 0 else None
    except Exception:
        return None


def _save_part_total(meta_path: Path, total_bytes: int | None) -> None:
    if not total_bytes or total_bytes <= 0:
        return
    try:
        meta_path.write_text(json.dumps({"total_bytes": int(total_bytes)}), encoding="utf-8")
    except Exception:
        pass


def download_with_resume(
    urls: list[str] | str,
    dest_file: Path,
    *,
    expected_bytes: int | None = None,
    min_valid_bytes: int | None = None,
    expected_sha256: str | None = None,
    title: str = "",
    max_rounds: int = 3,
) -> Path:
    candidate_urls = [urls] if isinstance(urls, str) else list(urls)
    if not candidate_urls:
        raise ValueError(f"未配置可用的下载源: {title or dest_file.name}")

    dest_file.parent.mkdir(parents=True, exist_ok=True)
    part_file = dest_file.with_name(dest_file.name + ".part")
    meta_file = dest_file.with_name(dest_file.name + ".part.meta.json")
    suffix_lower = dest_file.suffix.lower()
    expected_magic = EXPECTED_MAGIC_BY_SUFFIX.get(suffix_lower)
    is_text_asset = suffix_lower in TEXT_ASSET_SUFFIXES

    # Fast path if destination already exists and passes size + magic + SHA-256 verification
    if dest_file.is_file():
        sz = dest_file.stat().st_size
        size_ok = (expected_bytes is not None and sz == expected_bytes) or (
            expected_bytes is None and sz >= (min_valid_bytes or 1024)
        )
        magic_ok, magic_err = file_matches_magic(dest_file)
        if size_ok and magic_ok:
            if not expected_sha256 or sha256_file(dest_file, title or dest_file.name).lower() == expected_sha256.lower():
                print(f"[跳过] {title or dest_file.name} 已存在且完整性校验通过 ({fmt_size(sz)})。")
                return dest_file
        else:
            reason = magic_err if not magic_ok else f"当前体积 {fmt_size(sz)} 未达标"
            print(f"[重新拉取] 检测到本地缓存文件未完整或损坏 ({dest_file.name}: {reason})，准备重新拉取...")
            dest_file.unlink(missing_ok=True)

    # Build full attempt schedule across rounds & candidate mirrors
    attempt_plan: list[tuple[int, int, str, bool]] = []
    for r_idx in range(max_rounds):
        is_last_round = r_idx == (max_rounds - 1)
        for u_idx, u in enumerate(candidate_urls):
            has_more_alternatives = not (is_last_round and u_idx == len(candidate_urls) - 1)
            attempt_plan.append((r_idx + 1, u_idx + 1, u, has_more_alternatives))

    last_error: Exception | None = None
    completed_download = False

    for step_idx, (round_no, mirror_no, url, enable_low_speed_switch) in enumerate(attempt_plan, start=1):
        recorded_total = expected_bytes or _load_part_total(meta_file)
        existing = part_file.stat().st_size if part_file.is_file() else 0

        if existing > 0 and expected_magic:
            # Verify existing .part starts with valid binary magic before resuming on top of it
            magic_ok, _ = file_matches_magic(part_file)
            if not magic_ok and existing >= len(expected_magic):
                part_file.unlink(missing_ok=True)
                meta_file.unlink(missing_ok=True)
                existing = 0
                recorded_total = expected_bytes

        if recorded_total is not None and existing > recorded_total:
            part_file.unlink(missing_ok=True)
            existing = 0

        if recorded_total is not None and existing == recorded_total and existing > 0:
            completed_download = True
            break

        headers = {"User-Agent": USER_AGENT}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
            print(
                f"[断点续传] {title or dest_file.name} 从 {fmt_size(existing)} 继续 "
                f"(节点 {mirror_no}/{len(candidate_urls)}: {url})"
            )
        else:
            src_note = f" [节点 {mirror_no}/{len(candidate_urls)}]" if len(candidate_urls) > 1 else ""
            print(f"[开始下载]{src_note} {title or dest_file.name} -> {url}")

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=25) as resp:
                status = getattr(resp, "status", 200)
                ct = (resp.headers.get("Content-Type") or "").lower()
                if not is_text_asset and "text/html" in ct:
                    raise _MirrorSwitchError(f"节点返回 HTML 拦截页而非二进制数据 (HTTP {status}, Content-Type={ct})")

                cr = resp.headers.get("Content-Range", "")
                cl = resp.headers.get("Content-Length", "")
                remote_total: int | None = None
                m = re.search(r"/(\d+)$", cr)
                if m:
                    remote_total = int(m.group(1))
                elif status == 200 and cl.isdigit():
                    remote_total = int(cl)
                elif status == 206 and cl.isdigit():
                    remote_total = existing + int(cl)

                if expected_bytes is not None and remote_total is not None and remote_total != expected_bytes:
                    raise _MirrorSwitchError(f"远端声明体积不符 ({remote_total} != 期望 {expected_bytes})")

                # Guard floating `latest` releases (like ComfyUI): if upstream updated mid-resume, restart cleanly
                if (
                    expected_bytes is None
                    and existing > 0
                    and recorded_total is not None
                    and remote_total is not None
                    and remote_total != recorded_total
                ):
                    print("  [版本更新提示] 远端最新版压缩包体积已更新，自动重置旧断点重新拉取最新版...")
                    existing = 0
                    headers.pop("Range", None)
                    raise _MirrorSwitchError("上游 latest 发行包已更新，重置旧 .part")

                if existing > 0 and status == 200:
                    # Mirror ignored Range header and sent full stream from byte 0
                    existing = 0
                    mode = "wb"
                elif status == 206:
                    mode = "ab"
                else:
                    mode = "wb"
                    existing = 0

                total = remote_total or recorded_total
                if expected_bytes is None and total:
                    _save_part_total(meta_file, total)

                done = existing
                t0 = time.monotonic()
                win_t = t0
                win_bytes = done
                last_ui = 0.0
                checked_first_chunk = existing > 0

                with part_file.open(mode) as out:
                    while True:
                        chunk = resp.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        if not checked_first_chunk:
                            checked_first_chunk = True
                            if expected_magic and len(chunk) >= len(expected_magic) and not chunk.startswith(expected_magic):
                                raise _MirrorSwitchError(
                                    f"首包二进制文件头校验未通过 ({chunk[:6].hex()} != {expected_magic.hex()})"
                                )
                            if not is_text_asset and chunk.lstrip()[:15].lower().startswith((b"<!doctype html", b"<html")):
                                raise _MirrorSwitchError("首包检测到 HTML 错误网页内容")

                        out.write(chunk)
                        done += len(chunk)
                        now = time.monotonic()

                        if now - last_ui >= 0.35 or (total and done >= total):
                            elapsed = max(0.001, now - t0)
                            speed = (done - existing) / elapsed
                            if total:
                                pct = min(100.0, done * 100.0 / total)
                                eta = int((total - done) / speed) if speed > 1024 else -1
                                eta_str = f"{eta // 60}m{eta % 60:02d}s" if eta >= 0 else "--"
                                print(
                                    f"\r  进度: {pct:5.1f}% | {fmt_size(done)} / {fmt_size(total)} | "
                                    f"{fmt_size(int(speed))}/s | 剩余 {eta_str}   ",
                                    end="",
                                    flush=True,
                                )
                            else:
                                print(f"\r  已下载: {fmt_size(done)} | {fmt_size(int(speed))}/s   ", end="", flush=True)
                            last_ui = now

                        # Low-speed watchdog: if current mirror crawls (< 128 KiB/s) after warmup and other mirrors exist,
                        # flush current .part bytes and seamlessly hop to the next mirror via HTTP 206 Range!
                        if enable_low_speed_switch and (now - t0) >= LOW_SPEED_WARMUP_SEC and (now - win_t) >= LOW_SPEED_WINDOW_SEC:
                            win_speed = (done - win_bytes) / max(0.001, now - win_t)
                            win_t = now
                            win_bytes = done
                            if win_speed < LOW_SPEED_FLOOR_BPS:
                                out.flush()
                                raise _MirrorSwitchError(
                                    f"当前节点持续低速 ({fmt_size(int(win_speed))}/s < {fmt_size(LOW_SPEED_FLOOR_BPS)}/s)，已保存断点并自动切换下一加速节点"
                                )
                print()

            final_target_bytes = expected_bytes or _load_part_total(meta_file)
            cur_sz = part_file.stat().st_size if part_file.is_file() else 0
            if final_target_bytes is not None and cur_sz < final_target_bytes:
                raise RuntimeError(f"连接提前关闭 (已下 {fmt_size(cur_sz)} / 应下 {fmt_size(final_target_bytes)})")
            if min_valid_bytes is not None and cur_sz < min_valid_bytes:
                raise _MirrorSwitchError(f"返回文件体积异常偏小 ({fmt_size(cur_sz)} < {fmt_size(min_valid_bytes)})")

            completed_download = True
            break

        except _MirrorSwitchError as exc:
            print()
            last_error = exc
            if "重置旧 .part" in str(exc):
                part_file.unlink(missing_ok=True)
                meta_file.unlink(missing_ok=True)
            print(f"  [自动切源] {exc}")
            continue
        except urllib.error.HTTPError as exc:
            print()
            last_error = exc
            if exc.code == 416:
                target_b = expected_bytes or _load_part_total(meta_file)
                if target_b and part_file.is_file() and part_file.stat().st_size == target_b:
                    completed_download = True
                    break
                part_file.unlink(missing_ok=True)
                meta_file.unlink(missing_ok=True)
            if step_idx < len(attempt_plan):
                print(f"  [节点异常] HTTP {exc.code} ({exc.reason})，自动切换下一候选源...")
                time.sleep(0.8)
        except Exception as exc:
            print()
            last_error = exc
            if step_idx < len(attempt_plan):
                print(f"  [网络波动] {exc}，已保留 .part 断点进度，自动切换下一候选源续传...")
                time.sleep(1.0)

    if not completed_download or not part_file.is_file():
        raise RuntimeError(f"所有候选源均未能完成下载 ({title or dest_file.name}): {last_error}")

    actual_size = part_file.stat().st_size
    if expected_bytes is not None and actual_size != expected_bytes:
        raise RuntimeError(
            f"文件体积校验未通过 ({dest_file.name}): 实际 {actual_size} 字节 != 期望 {expected_bytes} 字节（已保留 .part 供续传）"
        )
    if min_valid_bytes is not None and actual_size < min_valid_bytes:
        raise RuntimeError(f"文件体积异常 ({dest_file.name}): 实际 {fmt_size(actual_size)} 小于最低阈值 {fmt_size(min_valid_bytes)}")

    magic_ok, magic_err = file_matches_magic(part_file)
    if not magic_ok:
        part_file.unlink(missing_ok=True)
        meta_file.unlink(missing_ok=True)
        raise RuntimeError(f"文件头完整性校验失败 ({dest_file.name}): {magic_err}，已清理异常缓存。")

    if expected_sha256:
        digest = sha256_file(part_file, dest_file.name)
        if digest.lower() != expected_sha256.lower():
            part_file.unlink(missing_ok=True)
            meta_file.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 哈希核验失败 ({dest_file.name}): 实际 {digest} != 期望 {expected_sha256}，已清理损坏缓存。"
            )
        print(f"  [校验通过] SHA-256 = {digest[:16]}...")

    os.replace(part_file, dest_file)
    meta_file.unlink(missing_ok=True)
    return dest_file


def _install_7za_from_npmmirror() -> Path:
    print(f"[开始下载] 7-Zip 独立解压工具 (国内阿里云镜像) -> {NPM_7ZIP_TGZ_URL}")
    req = urllib.request.Request(NPM_7ZIP_TGZ_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        tgz_bytes = resp.read()
    with tarfile.open(fileobj=io.BytesIO(tgz_bytes), mode="r:gz") as tf:
        extracted = tf.extractfile(NPM_7ZA_MEMBER)
        if extracted is None:
            raise RuntimeError(f"未在镜像包中找到 {NPM_7ZA_MEMBER}")
        exe_bytes = extracted.read()
    digest = hashlib.sha256(exe_bytes).hexdigest().lower()
    if digest != NPM_7ZA_SHA256:
        raise RuntimeError(f"7za.exe SHA-256 校验失败: {digest} != {NPM_7ZA_SHA256}")
    SEVEN_ZIP_EXE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SEVEN_ZIP_EXE.with_suffix(".exe.part")
    tmp.write_bytes(exe_bytes)
    os.replace(tmp, SEVEN_ZIP_EXE)
    print(f"  [校验通过] 7-Zip 解压组件已就绪 (SHA-256 = {digest[:16]}...)")
    return SEVEN_ZIP_EXE


def _install_7zr_from_official() -> Path:
    return download_with_resume(
        [SEVEN_ZIP_URL],
        SEVEN_ZIP_EXE,
        expected_bytes=SEVEN_ZIP_BYTES,
        expected_sha256=SEVEN_ZIP_SHA256,
        title="7-Zip 独立解压工具 (7zr.exe)",
        max_rounds=2,
    )


def ensure_7zr(*, use_cn: bool = False) -> Path:
    if SEVEN_ZIP_EXE.is_file() and SEVEN_ZIP_EXE.stat().st_size > 200_000:
        return SEVEN_ZIP_EXE
    local_copy = PROJECT_ROOT / "ComfyUI-Local" / "downloads" / "7zr.exe"
    if local_copy.is_file() and local_copy.stat().st_size > 200_000:
        SEVEN_ZIP_EXE.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_copy, SEVEN_ZIP_EXE)
        return SEVEN_ZIP_EXE

    installers = (_install_7za_from_npmmirror, _install_7zr_from_official) if use_cn else (
        _install_7zr_from_official,
        _install_7za_from_npmmirror,
    )
    last_err: Exception | None = None
    for fn in installers:
        try:
            return fn()
        except Exception as exc:
            last_err = exc
            print(f"  [切换备用源] 拉取 7-Zip 解压工具遇到问题 ({exc})，自动尝试备用源...")
    raise RuntimeError(f"无法获取 7-Zip 解压组件: {last_err}")


def seed_bundled_comfy_workflows(*, dry_run: bool = False) -> None:
    """Auto-install bundled ComfyUI-Local/Anima-*.json workflows into ComfyUI sidebar and pin v1.2 Studio."""
    comfy_local = PROJECT_ROOT / "ComfyUI-Local"
    bundled = sorted(comfy_local.glob("Anima-*.json"))
    if not bundled:
        return
    if dry_run:
        names = ", ".join(p.name for p in bundled)
        print(f"[演练预装工作流] 自动将仓库自带的 {len(bundled)} 套工作流 ({names}) 装入 ComfyUI 左侧菜单，并将 Anima-Turbo-v1.2-Studio.json 收藏置顶。\n")
        return

    comfy_app = comfy_local / "ComfyUI_windows_portable" / "ComfyUI"
    if not comfy_app.is_dir():
        return
    user_default = comfy_app / "user" / "default"
    wf_dir = user_default / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for src in bundled:
        dst = wf_dir / src.name
        if not dst.is_file():
            shutil.copy2(src, dst)
            copied += 1

    # Pin Anima-Turbo-v1.2-Studio.json to top of ComfyUI sidebar Favorites on fresh install
    index_file = wf_dir / ".index.json"
    if not index_file.is_file():
        index_file.write_text(
            json.dumps({"favorites": ["workflows/Anima-Turbo-v1.2-Studio.json"]}, ensure_ascii=False),
            encoding="utf-8",
        )

    # Default fresh ComfyUI install to Simplified Chinese UI and skip generic SD1.5 onboarding modal
    settings_file = user_default / "comfy.settings.json"
    if not settings_file.is_file():
        settings_file.write_text(
            json.dumps({"Comfy.Locale": "zh", "Comfy.TutorialCompleted": True}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if copied > 0:
        print(f"[内置工作流预装] 已自动向 ComfyUI 左侧工作流菜单装入 {copied} 套自带工作流（主力置顶: Anima-Turbo-v1.2-Studio.json）。")


def install_asset(
    asset: dict,
    *,
    hf_base: str,
    use_cn: bool,
    gh_proxy: str = "",
    mirror_mode: str = "auto",
    keep_archives: bool = False,
) -> None:
    ok, detail = check_asset(asset, verify_hash=False)
    if ok:
        print(f"[已就绪] {asset['name']} ({detail})")
        return

    candidates = build_candidate_urls(
        asset,
        hf_base=hf_base,
        use_cn=use_cn,
        gh_proxy=gh_proxy,
        mirror_mode=mirror_mode,
    )
    kind = asset["kind"]

    if kind == "file":
        target = PROJECT_ROOT / asset["target"]
        download_with_resume(
            candidates,
            target,
            expected_bytes=asset.get("bytes"),
            expected_sha256=asset.get("sha256"),
            title=asset["name"],
        )
        print(f"[部署完成] {asset['name']} -> {asset['target']}\n")
        return

    archive_path = PROJECT_ROOT / asset["archive_cache"]
    # ComfyUI portable .7z has dynamic size (`bytes: null`), enforce >= 200 MiB sanity floor so truncated copies never pass
    min_archive_bytes = (200 * 1024 * 1024) if (asset["id"] == "comfyui-portable" and asset.get("bytes") is None) else None
    download_with_resume(
        candidates,
        archive_path,
        expected_bytes=asset.get("bytes"),
        min_valid_bytes=min_archive_bytes,
        expected_sha256=asset.get("sha256"),
        title=asset["name"],
    )
    extract_dir = PROJECT_ROOT / asset["extract_to"]
    extract_dir.mkdir(parents=True, exist_ok=True)

    if kind == "archive_zip":
        print(f"  [正在解压 ZIP] {archive_path.name} -> {asset['extract_to']} ...")
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                parts = Path(member.filename).parts
                if not parts or member.is_dir():
                    continue
                rel_parts = parts[1:] if len(parts) > 1 and parts[0].lower().startswith("llama-") else parts
                out_path = extract_dir.joinpath(*rel_parts)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, out_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    elif kind == "archive_7z":
        seven_zip = ensure_7zr(use_cn=use_cn)
        print(f"  [正在解压 7Z] {archive_path.name} -> {asset['extract_to']} (包体较大，请耐心等待 1~3 分钟)...")
        res = subprocess.run([str(seven_zip), "x", str(archive_path), f"-o{extract_dir}", "-y"], check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"7zr 解压失败 (退出码 {res.returncode}): {archive_path}。若该压缩包为您手动放入，请确认已 100% 下载完整后再试。"
            )
    else:
        raise ValueError(f"未知的资产类型: {kind}")

    ok_after, _ = check_asset(asset, verify_hash=False)
    if not ok_after:
        raise RuntimeError(f"解压完成但未找到预期入口文件: {asset.get('ready_check')}")

    if not keep_archives:
        archive_path.unlink(missing_ok=True)
    print(f"[解压就绪] {asset['name']}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Anima Local Studio 模型与运行包一键体检/多源断点续传工具")
    parser.add_argument("--check", action="store_true", help="仅检查本地环境与模型就绪状态")
    parser.add_argument("--verify-hash", action="store_true", help="检查时对已有大文件计算完整 SHA-256")
    parser.add_argument("--dry-run", action="store_true", help="无损演练模式：真实探测直链可用性并模拟下载/校验/解压，0 字节写盘")
    parser.add_argument("--simulate-fresh", action="store_true", help="演练时将本机视为空白新电脑展示首次部署全过程")
    parser.add_argument("--profile", choices=["turbo", "base", "train", "full", "full-plus-8b"], help="按预设套餐一键补齐缺失资产")
    parser.add_argument("--asset", nargs="+", help="按资产 ID 指定下载（例如 anima-turbo-v1.2）")
    parser.add_argument("--hf-mirror", choices=["auto", "official", "cn"], default="auto", help="镜像源策略（cn 启用全链路国内加速，auto 自动探测并低速切源）")
    parser.add_argument("--gh-proxy", default="", help="可选的自定义最高优先级 GitHub 加速前缀（例如 https://edgeone.gh-proxy.com）")
    parser.add_argument("--keep-archives", action="store_true", help="解压后保留 .zip / .7z 压缩包缓存")
    args = parser.parse_args()

    manifest = load_manifest()
    by_id = {item["id"]: item for item in manifest["assets"]}

    if args.check or (not args.profile and not args.asset):
        print_status_report(manifest, verify_hash=args.verify_hash, simulate_fresh=args.simulate_fresh)
        return 0

    selected_ids: list[str] = []
    if args.profile:
        selected_ids.extend(manifest["profiles"][args.profile]["assets"])
    if args.asset:
        for aid in args.asset:
            if aid not in by_id:
                print(f"[错误] 未知的资产 ID: {aid}。可选值: {', '.join(by_id)}", file=sys.stderr)
                return 2
            if aid not in selected_ids:
                selected_ids.append(aid)

    hf_base, use_cn = detect_hf_base(args.hf_mirror)
    try:
        if args.dry_run:
            known_bytes = sum((by_id[aid].get("bytes") or 0) for aid in selected_ids)
            has_comfy = "comfyui-portable" in selected_ids
            extra_note = " + ComfyUI 便携包 (~1.96 GiB)" if has_comfy else ""
            print(f"\n[演练计划] 共选中 {len(selected_ids)} 项外部资产，已知模型权重合计 {fmt_size(known_bytes)}{extra_note}\n")
            for aid in selected_ids:
                simulate_install_asset(
                    by_id[aid],
                    hf_base=hf_base,
                    use_cn=use_cn,
                    gh_proxy=args.gh_proxy,
                    mirror_mode=args.hf_mirror,
                )
            if has_comfy:
                seed_bundled_comfy_workflows(dry_run=True)
            sim_train_py = bool(args.profile and manifest["profiles"][args.profile].get("requires_training_python"))
            print_status_report(
                manifest,
                verify_hash=False,
                simulate_fresh=args.simulate_fresh,
                simulated_ready_ids=set(selected_ids),
                simulated_train_py=sim_train_py,
            )
            return 0

        for aid in selected_ids:
            install_asset(
                by_id[aid],
                hf_base=hf_base,
                use_cn=use_cn,
                gh_proxy=args.gh_proxy,
                mirror_mode=args.hf_mirror,
                keep_archives=args.keep_archives,
            )
        seed_bundled_comfy_workflows(dry_run=False)
    except KeyboardInterrupt:
        print("\n[已暂停] 用户中断操作。真实下载模式下已下进度保存在 .part 文件中，下次运行自动断点续传。")
        return 130
    except Exception as exc:
        print(f"\n[部署失败] {exc}", file=sys.stderr)
        return 1

    print_status_report(manifest, verify_hash=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
