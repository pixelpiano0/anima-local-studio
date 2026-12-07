"""Read-only inventory of current caption pairs and historical frozen job files.

Reads private captions in memory only. Reports hashes, paths, states and risk
codes; never exports caption bodies, model notes or pictures. Outputs must be
outside the source and frozen roots. No source/registry writes or model loading.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import caption_guard

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
UNVERIFIED_CODES = {"evidence_missing", "evidence_invalid", "legacy_unverified", "origin_unverified", "guard_unapproved"}


def now():
    return datetime.now(timezone.utc).isoformat()


def sig(path):
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def digest(path):
    before = sig(path)
    with path.open("rb") as handle:
        value = hashlib.file_digest(handle, "sha256").hexdigest()
    after = sig(path)
    return {"sha256": value, "size": after["size"], "mtime_ns": after["mtime_ns"], "stable_during_hash": before == after}


def codes(guard):
    return sorted({row["code"] for row in guard.get("blocking_reasons", [])
                   if isinstance(row, dict) and isinstance(row.get("code"), str)})


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def compare_baseline(previous, current):
    old = {row["path"].casefold(): row for row in previous["files"]}
    new = {row["path"].casefold(): row for row in current["files"]}
    changed = [{"path": new[key]["path"], "kind": new[key]["kind"],
                "before_sha256": old[key]["sha256"], "after_sha256": new[key]["sha256"]}
               for key in sorted(old.keys() & new.keys()) if old[key]["sha256"] != new[key]["sha256"]]
    added = [{"path": new[key]["path"], "kind": new[key]["kind"]} for key in sorted(new.keys() - old.keys())]
    missing = [{"path": old[key]["path"], "kind": old[key]["kind"]} for key in sorted(old.keys() - new.keys())]
    unstable = [row["path"] for row in current["files"] if not row["stable_during_hash"]]
    return {"compared_at": now(), "previous_created_at": previous.get("created_at"),
            "unchanged_content": not changed and not added and not missing and not unstable,
            "common_count": len(old.keys() & new.keys()), "changed_count": len(changed),
            "added_count": len(added), "missing_count": len(missing), "unstable_count": len(unstable),
            "changed": changed, "added": added, "missing": missing, "unstable": unstable}


def run(args):
    roots = [Path(value).resolve(strict=True) for value in args.roots]
    frozen = Path(args.frozen_root).resolve(strict=True) if args.frozen_root else None
    reviews_path = Path(args.reviews).resolve(strict=True)
    output = Path(args.output).resolve()
    for protected in roots + ([frozen] if frozen else []):
        if output == protected or output.is_relative_to(protected):
            raise ValueError("报告输出位置不能位于素材或历史任务目录内。")
    output.mkdir(parents=True, exist_ok=True)
    if not output.is_dir():
        raise ValueError("报告输出目录无效。")
    reviews_raw = reviews_path.read_bytes()
    reviews = json.loads(reviews_raw.decode("utf-8-sig"))
    if not isinstance(reviews, dict):
        raise ValueError("复核记录不是对象。")
    helper_path = Path(caption_guard.__file__)
    policy_file = digest(helper_path)
    created = now()
    baseline = {"created_at": created, "scope": "current image/TXT pairs plus frozen job files; content-only comparison",
        "roots": [str(path) for path in roots], "frozen_root": str(frozen) if frozen else None,
        "guard_version": caption_guard.GUARD_VERSION, "guard_module_sha256": policy_file["sha256"],
        "reviews_path": str(reviews_path), "reviews_raw_sha256": hashlib.sha256(reviews_raw).hexdigest(), "files": []}
    inventory, errors, roots_summary = [], [], []
    engines, statuses, reasons, known_codes = Counter(), Counter(), Counter(), Counter()
    seen_files = set()

    def add_file(path, kind):
        key = str(path).casefold()
        if key not in seen_files:
            baseline["files"].append({"path": str(path), "kind": kind, **digest(path)})
            seen_files.add(key)

    for root in roots:
        images = sorted((path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS), key=lambda path: str(path).casefold())
        paired = [path for path in images if path.with_suffix(".txt").is_file()]
        roots_summary.append({"path": str(root), "image_count": len(images), "paired_count": len(paired), "without_caption_count": len(images) - len(paired)})
        for image in paired:
            source = image.with_suffix(".txt")
            item_id = hashlib.sha256(str(image).encode("utf-8")).hexdigest()[:24]
            metadata = reviews.get(item_id, {})
            metadata = metadata if isinstance(metadata, dict) else {}
            row = {"image_path": str(image), "caption_path": str(source), "image_id": item_id,
                   "has_ai_history": bool(metadata.get("ai_caption")),
                   "review_engine": str(metadata.get("ai_review_engine", ""))[:240],
                   "has_pending_proposal": isinstance(metadata.get("ai_proposal"), dict),
                   "legacy_attention_count": len(metadata.get("ai_attention_flags", [])) if isinstance(metadata.get("ai_attention_flags"), list) else 0}
            try:
                image_digest = digest(image)
                before = {"size": image_digest["size"], "mtime_ns": image_digest["mtime_ns"], "sha256": image_digest["sha256"]}
                raw = source.read_bytes()
                text = raw.decode("utf-8-sig")
                active = caption_guard.admission_for_caption(text, before, metadata)
                ready, admission_reasons = caption_guard.validate_guard(active, text, before)
                active_codes = codes(active)
                existing_guard = metadata.get("caption_guard")
                bound_guard = (isinstance(existing_guard, dict) and existing_guard.get("caption_sha256") == caption_guard.caption_sha256(text)
                               and existing_guard.get("image_signature") == before)
                historical_known = codes(existing_guard) if bound_guard else []
                semantic = sorted(set(active_codes) - UNVERIFIED_CODES)
                row.update(status=active["status"], train_ready=bool(ready), risk_codes=active_codes,
                    known_bound_risk_codes=sorted(set(historical_known) - UNVERIFIED_CODES),
                    admission_codes=codes({"blocking_reasons": admission_reasons}), semantic_risk_codes=semantic,
                    raw_caption_sha256=hashlib.sha256(raw).hexdigest(), logical_caption_sha256=caption_guard.caption_sha256(text),
                    caption_bytes=len(raw), has_utf8_bom=raw.startswith(b"\xef\xbb\xbf"), crlf_count=raw.count(b"\r\n"),
                    legacy_manual_binding=bool(metadata.get("reviewed_hash") == caption_guard.caption_sha256(text) and metadata.get("reviewed_image") == before),
                    source_stable_during_assessment=image_digest["stable_during_hash"] and
                        {"size": before["size"], "mtime_ns": before["mtime_ns"]} == sig(image) and raw == source.read_bytes())
                statuses[row["status"]] += 1; reasons.update(active_codes); known_codes.update(row["known_bound_risk_codes"])
                if row["has_ai_history"]: engines[row["review_engine"] or "missing_engine"] += 1
                add_file(source, "current_caption")
                add_file(image, "current_image")
            except (OSError, UnicodeError, ValueError, TypeError) as error:
                row.update(status="read_error", train_ready=False, risk_codes=["audit_read_error"])
                errors.append({"path": str(image), "error_type": type(error).__name__})
                statuses["read_error"] += 1
            inventory.append(row)
    frozen_count = 0
    if frozen:
        frozen_files = []
        for job_dir in sorted(path for path in frozen.iterdir() if path.is_dir()):
            dataset = job_dir / "dataset"
            if not dataset.is_dir(): continue
            frozen_files.extend(path for path in dataset.rglob("*") if path.is_file())
            frozen_files.extend(path for name in ("snapshot.json", "request.json", "training.json", "dataset.toml") if (path := job_dir / name).is_file())
        for path in frozen_files:
            try:
                add_file(path, "frozen_job_file"); frozen_count += 1
            except OSError as error:
                errors.append({"path": str(path), "error_type": type(error).__name__})
    baseline["files"].sort(key=lambda row: row["path"].casefold())
    policy_stable = digest(helper_path)["sha256"] == policy_file["sha256"]
    metadata_stable = reviews_path.read_bytes() == reviews_raw
    summary = {"created_at": created, "finished_at": now(), "guard_version": caption_guard.GUARD_VERSION,
        "guard_module_stable": policy_stable, "reviews_stable_during_audit": metadata_stable,
        "roots": roots_summary, "current_pairs": len(inventory), "registry_records": len(reviews),
        "status_counts": dict(statuses), "train_ready_count": sum(row["train_ready"] for row in inventory),
        "pending_proposal_count": sum(row["has_pending_proposal"] for row in inventory),
        "ai_history_count": sum(row["has_ai_history"] for row in inventory),
        "legacy_attention_image_count": sum(bool(row["legacy_attention_count"]) for row in inventory),
        "semantic_risk_image_count": sum(bool(row.get("semantic_risk_codes")) for row in inventory),
        "known_bound_risk_image_count": sum(bool(row.get("known_bound_risk_codes")) for row in inventory),
        "risk_code_counts": dict(reasons), "known_bound_risk_code_counts": dict(known_codes), "active_engine_counts": dict(engines),
        "baseline_file_count": len(baseline["files"]), "baseline_frozen_file_count": frozen_count,
        "baseline_bytes_hashed": sum(row["size"] for row in baseline["files"]),
        "unstable_hash_count": sum(not row["stable_during_hash"] for row in baseline["files"]),
        "unstable_source_count": sum(row.get("source_stable_during_assessment") is False for row in inventory),
        "errors": errors,
        "interpretation": "未验证表示缺少当前准入记录，不表示已污染；旧AI提醒是待核查线索，不能当作事实错误。规则无法替代逐图视觉判断。"}
    write_json(output / "baseline.json", baseline)
    write_json(output / "risk-inventory.json", {"summary": summary, "images": inventory})
    write_json(output / "summary.json", summary)
    comparison = None
    if args.compare:
        comparison = compare_baseline(json.loads(Path(args.compare).read_bytes().decode("utf-8-sig")), baseline)
        write_json(output / "comparison.json", comparison)
    lines = ["训练素材只读风险盘点", f"生成时间：{created}", f"规则版本：{caption_guard.GUARD_VERSION}",
        summary["interpretation"], "本报告不含图片、描述正文、模型说明；仅包含计数、路径、哈希和风险码。", "",
        f"当前图片/TXT 配对：{len(inventory)}；有旧AI历史：{summary['ai_history_count']}；有效准入：{summary['train_ready_count']}",
        f"状态计数：{json.dumps(summary['status_counts'], ensure_ascii=False)}",
        f"规则发现语义风险：{summary['semantic_risk_image_count']} 张；原记录中绑定当前内容的已知风险：{summary['known_bound_risk_image_count']} 张。",
        f"旧模型曾给出提醒：{summary['legacy_attention_image_count']} 张，此计数不能等同实际错误。",
        f"状态/风险码计数：{json.dumps(summary['risk_code_counts'], ensure_ascii=False)}",
        f"基线：{len(baseline['files'])} 个文件，其中历史冻结任务文件 {frozen_count} 个；SHA256 覆盖 {summary['baseline_bytes_hashed']} 字节。",
        f"审计期间图片/描述变化：{summary['unstable_source_count']}；hash期间变化：{summary['unstable_hash_count']}；读取错误：{len(errors)}。",
        f"复核记录审计期间保持一致：{metadata_stable}；规则文件保持一致：{policy_stable}。", "",
        "范围：source 和 test 中目前具有 TXT 的图片配对；未配对图片仅计数。历史 jobs 的 dataset 文件和对应清单/请求/训练配置全部只读计算哈希。",
        "baseline.json 用于部署前后内容比较；image-reviews.json 的哈希单独记录，不作为不得变化的素材文件。",
        "risk-inventory.json 列出每张图的路径、状态和风险码，适合后续只筛查待验证项；不自动重写任何 TXT。"]
    if comparison:
        lines.extend(["", f"与旧基线比较：内容完全一致={comparison['unchanged_content']}；改变={comparison['changed_count']}；新增={comparison['added_count']}；缺失={comparison['missing_count']}。"])
    (output / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "current_pairs": len(inventory), "status_counts": summary["status_counts"],
        "baseline_files": len(baseline["files"]), "frozen_files": frozen_count, "errors": len(errors),
        "stable": policy_stable and metadata_stable and not summary["unstable_hash_count"] and not summary["unstable_source_count"],
        "comparison": {key: value for key, value in comparison.items() if not isinstance(value, list)} if comparison else None}, ensure_ascii=False))
    return 0 if not errors and policy_stable and metadata_stable and not summary["unstable_hash_count"] and not summary["unstable_source_count"] else 2


def main():
    _training_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", default=[str(_training_root / "source")])
    parser.add_argument("--reviews", default=str(Path(__file__).resolve().parent / "image-reviews.json"))
    parser.add_argument("--frozen-root", default=str(Path(__file__).resolve().parent / "jobs"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--compare")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
