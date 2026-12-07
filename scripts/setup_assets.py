"""Zero-dependency asset health checker, dry-run simulator & resumable SHA-256 downloader for Anima Local Studio."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "assets.manifest.json"
RUNTIME_DIR = PROJECT_ROOT / ".runtime"
SEVEN_ZIP_EXE = RUNTIME_DIR / "tools" / "7zr.exe"
SEVEN_ZIP_URL = "https://www.7-zip.org/a/7zr.exe"
USER_AGENT = "AnimaLocalStudio-Setup/1.0"
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB streaming chunks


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
    with path.open("rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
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


def detect_hf_base(mode: str) -> str:
    if mode == "cn":
        print("[下载源策略] 已指定国内镜像源 https://hf-mirror.com")
        return "https://hf-mirror.com"
    if mode == "official":
        print("[下载源策略] 已指定官方源 https://huggingface.co")
        return "https://huggingface.co"
    try:
        req = urllib.request.Request("https://huggingface.co/api/models/SmilingWolf/wd-vit-tagger-v3", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            if resp.status == 200:
                print("[网络探测] 直连 https://huggingface.co 响应正常，使用官方源。")
                return "https://huggingface.co"
    except Exception:
        pass
    print("[网络探测] 直连 huggingface.co 超时或受限，自动切换至国内镜像 https://hf-mirror.com")
    return "https://hf-mirror.com"


def rewrite_url(url: str, hf_base: str, gh_proxy: str = "") -> str:
    if url.startswith("https://huggingface.co/") and hf_base != "https://huggingface.co":
        return hf_base.rstrip("/") + "/" + url[len("https://huggingface.co/"):]
    if gh_proxy and url.startswith("https://github.com/"):
        return gh_proxy.rstrip("/") + "/" + url
    return url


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


def probe_remote_url(url: str, expected_bytes: int | None) -> str:
    """Lightweight 1-byte Range/HEAD probe to verify real link availability with 0 disk writes."""
    headers = {"User-Agent": USER_AGENT, "Range": "bytes=0-0"}
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            status = getattr(resp, "status", 200)
            cr = resp.headers.get("Content-Range", "")
            cl = resp.headers.get("Content-Length", "")
            remote_total = None
            m = re.search(r"/(\d+)$", cr)
            if m:
                remote_total = int(m.group(1))
            elif status == 200 and cl.isdigit():
                remote_total = int(cl)
            # Read at most 1 byte so socket closes cleanly
            resp.read(1)
            if expected_bytes is not None and remote_total is not None:
                if remote_total == expected_bytes:
                    return f"HTTP {status} 连通 | 远端体积 {fmt_size(remote_total)} 与清单一致"
                return f"HTTP {status} 警告 | 远端体积 {remote_total} != 清单 {expected_bytes}"
            if remote_total is not None:
                return f"HTTP {status} 连通 | 远端体积 {fmt_size(remote_total)}"
            return f"HTTP {status} 连通"
    except Exception as exc:
        return f"网络探测超时/受限 ({exc.__class__.__name__}: {exc})"


def simulate_install_asset(asset: dict, *, hf_base: str, gh_proxy: str = "") -> None:
    url = rewrite_url(asset["url"], hf_base, gh_proxy)
    kind = asset["kind"]
    total = asset.get("bytes") or (1650 * 1024 * 1024)
    print(f"[演练下载] {asset['name']}")
    print(f"  目标直链: {url}")
    probe_msg = probe_remote_url(url, asset.get("bytes"))
    print(f"  [直链实测] {probe_msg}（0 字节写入磁盘）")

    # Realistic fast-forward progress simulation including .part resume checkpoint
    steps = [
        (0.18, "模拟常规拉取..."),
        (0.42, "模拟网络抖动断点 (.part 缓存保护)..."),
        (0.42, "模拟 HTTP 206 Range 断点续传恢复..."),
        (0.76, "模拟高速拉取..."),
        (1.00, "下载流结束"),
    ]
    for ratio, note in steps:
        done = int(total * ratio)
        pct = ratio * 100.0
        print(f"\r  [演练进度] {pct:5.1f}% | {fmt_size(done)} / {fmt_size(asset.get('bytes'))} | {note:<28s}", end="", flush=True)
        time.sleep(0.14)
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


def download_with_resume(
    url: str,
    dest_file: Path,
    *,
    expected_bytes: int | None = None,
    expected_sha256: str | None = None,
    title: str = "",
    max_retries: int = 4,
) -> Path:
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    part_file = dest_file.with_name(dest_file.name + ".part")

    # Fast path if destination already exists and passes verification
    if dest_file.is_file():
        sz = dest_file.stat().st_size
        if expected_bytes is None or sz == expected_bytes:
            if not expected_sha256 or sha256_file(dest_file, title or dest_file.name).lower() == expected_sha256.lower():
                print(f"[跳过] {title or dest_file.name} 已存在且校验通过。")
                return dest_file

    for attempt in range(1, max_retries + 1):
        existing = part_file.stat().st_size if part_file.is_file() else 0
        if expected_bytes is not None and existing > expected_bytes:
            part_file.unlink(missing_ok=True)
            existing = 0

        if expected_bytes is not None and existing == expected_bytes and existing > 0:
            break

        headers = {"User-Agent": USER_AGENT}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
            print(f"[断点续传] {title or dest_file.name} 从 {fmt_size(existing)} 处继续下载 (尝试 {attempt}/{max_retries})...")
        else:
            print(f"[开始下载] {title or dest_file.name} -> {url}")

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=35) as resp:
                status = getattr(resp, "status", 200)
                if existing > 0 and status == 200:
                    existing = 0
                    mode = "wb"
                elif status == 206:
                    mode = "ab"
                else:
                    mode = "wb"
                    existing = 0

                content_len = resp.headers.get("Content-Length")
                total = (existing + int(content_len)) if content_len and content_len.isdigit() else expected_bytes
                done = existing
                t0 = time.monotonic()
                last_ui = 0.0

                with part_file.open(mode) as out:
                    while True:
                        chunk = resp.read(CHUNK_SIZE)
                        if not chunk:
                            break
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
                print()
            break
        except urllib.error.HTTPError as exc:
            print()
            if exc.code == 416:
                if expected_bytes and part_file.is_file() and part_file.stat().st_size == expected_bytes:
                    break
                part_file.unlink(missing_ok=True)
            if attempt >= max_retries:
                raise RuntimeError(f"下载失败 ({title or dest_file.name}): HTTP {exc.code} {exc.reason}") from exc
            wait_s = min(12, 2 ** attempt)
            print(f"  [重试] HTTP {exc.code}，等待 {wait_s} 秒后重试...")
            time.sleep(wait_s)
        except Exception as exc:
            print()
            if attempt >= max_retries:
                raise RuntimeError(f"下载中断 ({title or dest_file.name}): {exc}") from exc
            wait_s = min(12, 2 ** attempt)
            print(f"  [网络波动] {exc}，已保留断点进度，{wait_s} 秒后自动续传...")
            time.sleep(wait_s)

    if not part_file.is_file():
        raise RuntimeError(f"未生成下载文件: {part_file}")

    actual_size = part_file.stat().st_size
    if expected_bytes is not None and actual_size != expected_bytes:
        raise RuntimeError(
            f"文件体积校验未通过 ({dest_file.name}): 实际 {actual_size} 字节 != 期望 {expected_bytes} 字节（已保留 .part 供续传）"
        )

    if expected_sha256:
        digest = sha256_file(part_file, dest_file.name)
        if digest.lower() != expected_sha256.lower():
            bad_path = part_file.with_suffix(".corrupt")
            part_file.replace(bad_path)
            bad_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 哈希核验失败 ({dest_file.name}): 实际 {digest} != 期望 {expected_sha256}，已清理损坏缓存。"
            )
        print(f"  [校验通过] SHA-256 = {digest[:16]}...")

    os.replace(part_file, dest_file)
    return dest_file


def ensure_7zr() -> Path:
    if SEVEN_ZIP_EXE.is_file():
        return SEVEN_ZIP_EXE
    local_copy = PROJECT_ROOT / "ComfyUI-Local" / "downloads" / "7zr.exe"
    if local_copy.is_file():
        SEVEN_ZIP_EXE.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_copy, SEVEN_ZIP_EXE)
        return SEVEN_ZIP_EXE
    return download_with_resume(SEVEN_ZIP_URL, SEVEN_ZIP_EXE, expected_bytes=602624, title="7-Zip 独立解压工具 (7zr.exe)")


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


def install_asset(asset: dict, *, hf_base: str, gh_proxy: str = "", keep_archives: bool = False) -> None:
    ok, detail = check_asset(asset, verify_hash=False)
    if ok:
        print(f"[已就绪] {asset['name']} ({detail})")
        return

    url = rewrite_url(asset["url"], hf_base, gh_proxy)
    kind = asset["kind"]

    if kind == "file":
        target = PROJECT_ROOT / asset["target"]
        download_with_resume(
            url,
            target,
            expected_bytes=asset.get("bytes"),
            expected_sha256=asset.get("sha256"),
            title=asset["name"],
        )
        print(f"[部署完成] {asset['name']} -> {asset['target']}\n")
        return

    archive_path = PROJECT_ROOT / asset["archive_cache"]
    download_with_resume(
        url,
        archive_path,
        expected_bytes=asset.get("bytes"),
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
        seven_zip = ensure_7zr()
        print(f"  [正在解压 7Z] {archive_path.name} -> {asset['extract_to']} (包体较大，请耐心等待 1~3 分钟)...")
        res = subprocess.run([str(seven_zip), "x", str(archive_path), f"-o{extract_dir}", "-y"], check=False)
        if res.returncode != 0:
            raise RuntimeError(f"7zr 解压失败 (退出码 {res.returncode}): {archive_path}")
    else:
        raise ValueError(f"未知的资产类型: {kind}")

    ok_after, _ = check_asset(asset, verify_hash=False)
    if not ok_after:
        raise RuntimeError(f"解压完成但未找到预期入口文件: {asset.get('ready_check')}")

    if not keep_archives:
        archive_path.unlink(missing_ok=True)
    print(f"[解压就绪] {asset['name']}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Anima Local Studio 模型与运行包一键体检/断点续传工具")
    parser.add_argument("--check", action="store_true", help="仅检查本地环境与模型就绪状态")
    parser.add_argument("--verify-hash", action="store_true", help="检查时对已有大文件计算完整 SHA-256")
    parser.add_argument("--dry-run", action="store_true", help="无损演练模式：真实探测直链可用性并模拟下载/校验/解压，0 字节写盘")
    parser.add_argument("--simulate-fresh", action="store_true", help="演练时将本机视为空白新电脑展示首次部署全过程")
    parser.add_argument("--profile", choices=["turbo", "base", "train", "full", "full-plus-8b"], help="按预设套餐一键补齐缺失资产")
    parser.add_argument("--asset", nargs="+", help="按资产 ID 指定下载（例如 anima-turbo-v1.2）")
    parser.add_argument("--hf-mirror", choices=["auto", "official", "cn"], default="auto", help="HuggingFace 源策略（默认 auto 自动探测切换 hf-mirror.com）")
    parser.add_argument("--gh-proxy", default="", help="可选的 GitHub 下载加速前缀（例如 https://ghfast.top）")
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

    hf_base = detect_hf_base(args.hf_mirror)
    try:
        if args.dry_run:
            known_bytes = sum((by_id[aid].get("bytes") or 0) for aid in selected_ids)
            has_comfy = "comfyui-portable" in selected_ids
            extra_note = " + ComfyUI 便携包 (~1.6 GiB)" if has_comfy else ""
            print(f"\n[演练计划] 共选中 {len(selected_ids)} 项外部资产，已知模型权重合计 {fmt_size(known_bytes)}{extra_note}\n")
            for aid in selected_ids:
                simulate_install_asset(by_id[aid], hf_base=hf_base, gh_proxy=args.gh_proxy)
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
            install_asset(by_id[aid], hf_base=hf_base, gh_proxy=args.gh_proxy, keep_archives=args.keep_archives)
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
