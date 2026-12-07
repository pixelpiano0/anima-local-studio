"""Isolated caption / training worker for the local Anima training interface."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback

# The embedded Python's ._pth omits the directory of an invoked script.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training_engine import TRAINING_ROOT, IMAGE_EXTENSIONS, atomic_bytes, resume_job, sha256, train, write_json
from filename_tags import build_filename_tag_context, candidate_tagger_keys, normalize_tag_key
from caption_guard import assess_caption


TAGGER_DIR = TRAINING_ROOT / "cache" / "wd-vit-tagger-v3"
MODEL_SHA256 = "35f23693620b668f4d53fd3c62bf65e40af739bc52c7eb0fbc49258b58d065b6"
TAGS_SHA256 = "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217"
TAGGER_MODEL_ID = "wd-vit-tagger-v3:" + MODEL_SHA256[:12]

# Keep only non-visual site rating/meta noise and severe non-consensual/explicit-act
# labels out of captions; factual age, body/physique, nudity and clothing tags pass through.
EXCLUDED_TAGS = {
    "nsfw", "sex", "sexual", "sexually_suggestive", "suggestive", "explicit", "erotic", "erotica", "lewd",
    "fetish", "futanari", "ahegao", "penetration", "cum", "semen", "ejaculation", "erection",
    "masturbation", "orgasm", "pussy", "vagina", "vulva", "penis", "testicles", "anus",
    "rape", "bestiality", "incest",
}
EXCLUDED_WORDS = {
    "nsfw", "pussy", "vagina", "vulva", "penis", "cum", "semen", "ejaculation",
    "masturbation", "orgasm", "erection", "anus", "anal", "rape", "bestiality", "incest",
}


class StatusWriter:
    def __init__(self, job_dir):
        self.path = job_dir / "status.json"
        self.state = {"status": "running", "progress": 0, "message": "启动任务…", "log_tail": []}

    def __call__(self, **values):
        self.state.update(values)
        self.state["progress"] = max(0, min(100, int(self.state.get("progress", 0))))
        self.state["log_tail"] = [str(line)[-500:] for line in self.state.get("log_tail", [])][-40:]
        write_json(self.path, self.state)


def allowed_tag(name):
    lowered = name.casefold()
    return lowered not in EXCLUDED_TAGS and not (set(re.split(r"[_\s()\-/]+", lowered)) & EXCLUDED_WORDS)


def prepare_tagger_rgb(image):
    """Orient an image and render transparent pixels over the tagger's white matte."""
    from PIL import Image, ImageOps

    oriented = ImageOps.exif_transpose(image)
    if any(band.upper() == "A" for band in oriented.getbands()) or "transparency" in oriented.info:
        rgba = oriented.convert("RGBA")
        matte = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(matte, rgba).convert("RGB")
    return oriented.convert("RGB")


def select_tagger_scored(rows, scores, filename_candidates=None, limit=64):
    """Keep original visual scores; a filename match never raises confidence."""
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("自动描述候选数上限无效。")
    candidate_keys = candidate_tagger_keys(filename_candidates or [])
    selected = []
    for tag, score in zip(rows, scores):
        if tag["category"] != "0" or not allowed_tag(tag["name"]):
            continue
        value = float(score)
        hinted = bool(candidate_keys) and normalize_tag_key(tag["name"]) in candidate_keys
        if value >= 0.35 or (hinted and value >= 0.20):
            selected.append({"tag": tag["name"].replace("_", " "), "score": value,
                             "category": "0", "filename_supported": hinted})
    selected.sort(key=lambda entry: -entry["score"])
    return selected[:limit]


def select_tagger_tags(rows, scores, filename_candidates=None):
    """Source labels can promote a known visual tag, but still need image evidence."""
    return [entry["tag"] for entry in select_tagger_scored(rows, scores, filename_candidates, limit=40)]


def prioritize_filename_tags(visual_tags, filename_candidates, trigger=""):
    """Put only image-supported filename matches first, in source candidate order."""
    trigger_key = normalize_tag_key(trigger)
    visual, by_key = [], {}
    for tag in visual_tags:
        key = normalize_tag_key(tag)
        if key and key != trigger_key and key not in by_key:
            by_key[key] = tag
            visual.append((key, tag))
    confirmed, used = [], set()
    for candidate in filename_candidates or []:
        for key in candidate_tagger_keys([candidate]):
            if key in by_key and key not in used:
                confirmed.append(by_key[key])
                used.add(key)
    remaining = [tag for key, tag in visual if key not in used]
    return confirmed + remaining, confirmed


def load_tagger(report):
    model_path, tags_path = TAGGER_DIR / "model.onnx", TAGGER_DIR / "selected_tags.csv"
    report(progress=1, message="校验本地自动描述模型…")
    for path, expected in ((model_path, MODEL_SHA256), (tags_path, TAGS_SHA256)):
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"自动描述组件缺失或校验失败：{path.name}。未修改描述。")
    extra_tools = TRAINING_ROOT / "cache" / "caption-tools"
    if extra_tools.is_dir() and str(extra_tools) not in sys.path:
        sys.path.append(str(extra_tools))
    import numpy as np
    import onnxruntime as ort
    from PIL import Image
    with tags_path.open(encoding="utf-8-sig", newline="") as handle:
        tags = list(csv.DictReader(handle))
    if not tags or any("name" not in tag or "category" not in tag for tag in tags):
        raise ValueError("自动描述标签表格式无效。")
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(5, max(1, (os.cpu_count() or 2) - 1))
    options.inter_op_num_threads = 1
    report(progress=2, message="载入本地自动描述模型（CPU）…")
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    height = model_input.shape[1]
    if not isinstance(height, int) or not 32 <= height <= 2048:
        raise ValueError("自动描述模型输入尺寸无效。")

    def infer_scores(path):
        with Image.open(path) as image:
            image = prepare_tagger_rgb(image)
            dimension = max(image.size)
            square = Image.new("RGB", (dimension, dimension), "white")
            square.paste(image, ((dimension - image.width) // 2, (dimension - image.height) // 2))
            pixels = np.ascontiguousarray(np.asarray(square.resize((height, height), Image.Resampling.BICUBIC),
                                                     dtype=np.float32)[:, :, ::-1][None, ...])
        scores = session.run(None, {model_input.name: pixels})[0][0]
        if len(scores) != len(tags) or not np.isfinite(scores).all():
            raise ValueError("自动描述模型输出与标签表不匹配，或输出数值无效。")
        return scores

    def predict(path, filename_candidates=None):
        scores = infer_scores(path)
        return select_tagger_tags(tags, scores, filename_candidates)

    def predict_details(path, filename_candidates=None):
        started = time.perf_counter()
        scores = infer_scores(path)
        scored = select_tagger_scored(tags, scores, filename_candidates, limit=64)
        return {"tags": [entry["tag"] for entry in scored[:40]], "scored_tags": scored,
                "model_id": TAGGER_MODEL_ID, "elapsed_seconds": round(time.perf_counter() - started, 6)}

    predict.predict_details = predict_details
    return predict


def caption(request, report):
    images, trigger = request["images"], request["trigger"]
    overwrite, generated, skipped = bool(request.get("overwrite", False)), 0, 0
    log = []
    result_dir = Path(request["job_dir"]) / "ai_reviews"
    result_dir.mkdir(exist_ok=True)
    filename_records = []
    def has_caption(path):
        return path.is_file() and bool(path.read_text(encoding="utf-8-sig").strip())

    pending = [item for item in images if overwrite or not has_caption(Path(item["path"]).with_suffix(".txt"))]
    if not pending:
        report(status="completed", progress=100, message="已有描述全部保留，无需自动描述。",
               processed=0, skipped=len(images))
        return
    predict = load_tagger(report)
    for index, item in enumerate(images, 1):
        path = Path(item["path"])
        caption_path = path.with_suffix(".txt")
        if has_caption(caption_path) and not overwrite:
            skipped += 1
        else:
            original = caption_path.read_bytes() if caption_path.exists() else b""
            stat = path.stat()
            signature = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                         "sha256": sha256(path)}
            source_hash = hashlib.sha256(original).hexdigest()
            if (item.get("source_caption_hash", source_hash) != source_hash or
                    item.get("image_signature", signature) != signature):
                raise ValueError(f"{path.name} 已变化，请重新读取后生成建议。")
            enabled = request.get("use_filename_tags", True) is True
            context = item.get("filename_tag_context")
            if not enabled or not isinstance(context, dict) or context.get("enabled") is not True:
                context = build_filename_tag_context(path, enabled)
            tags = predict(path, context["tags"]) if context["tags"] else predict(path)
            confirmed_filename_tags = []
            if enabled:
                tags, confirmed_filename_tags = prioritize_filename_tags(tags, context["tags"], trigger)
            filename_records.append({"id": item.get("id", str(index)), "image": path.name,
                                     "filename_tag_context": context,
                                     "filename_tags_considered": len(context["tags"]),
                                     "filename_tags_confirmed": confirmed_filename_tags})
            text = ", ".join([trigger] + tags) + "\n"
            current = path.stat()
            if ({"size": current.st_size, "mtime_ns": current.st_mtime_ns,
                 "sha256": sha256(path)} != signature or
                    (caption_path.read_bytes() if caption_path.exists() else b"") != original):
                raise ValueError(f"{path.name} 在识别期间已变化，未保存过期建议。")
            image_id = str(item.get("id", index))
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", image_id):
                raise ValueError("图片标识无效。")
            engine = "wd-fast-proposal-v1:" + TAGGER_MODEL_ID
            result = {"id": image_id, "caption": text,
                      "original_caption": original.decode("utf-8-sig"),
                      "source_caption_hash": source_hash, "image_signature": signature,
                      "error": "", "notes": "快速标签建议尚无独立视觉复核；请复核或逐张确认后采纳。",
                      "review_engine": engine, "review_quality": "fast", "caption_model": "wd_tagger",
                      "filename_tag_context": context, "filename_tags_considered": len(context["tags"]),
                      "filename_tags_confirmed": confirmed_filename_tags, "evidence": None}
            result["caption_guard"] = assess_caption(text, signature, engine=engine, origin="fast_tagger")
            write_json(result_dir / (image_id + ".json"), result)
            generated += 1
            log.append(f"已生成建议：{path.name} · {len(tags)} 个标签 · 训练描述尚未改动")
            if context["tags"]:
                log.append(f"参考来源标签 {len(context['tags'])} 条，补充词仍须通过图片评分校验。")
        report(progress=3 + int(96 * index / len(images)), message=f"自动描述 {index}/{len(images)} · 已生成 {generated} 张",
               processed=generated, skipped=skipped, log_tail=log[-35:])
    write_json(Path(request["job_dir"]) / "filename_tags.json", filename_records)
    report(status="completed", progress=100, message=f"建议完成：{generated} 张待采纳，保留已有描述 {skipped} 张。",
           processed=generated, skipped=skipped, log_tail=log[-35:])


def validate_request(request):
    if request.get("type") not in {"caption", "train", "resume_train"}:
        raise ValueError("未知的任务类型。")
    if "use_filename_tags" in request and type(request["use_filename_tags"]) is not bool:
        raise ValueError("文件名标签选项必须为开启或关闭。")
    trigger = request.get("trigger", "")
    if not isinstance(trigger, str) or not trigger.strip() or len(trigger) > 120 or any(c in trigger for c in ",\r\n\x00"):
        raise ValueError("触发词不能为空，且不能包含逗号、换行或控制字符。")
    request["trigger"] = trigger.strip()
    if not isinstance(request.get("old_trigger", ""), str):
        raise ValueError("原触发词格式无效。")
    if not isinstance(request.get("old_triggers", []), list) or any(not isinstance(value, str) for value in request.get("old_triggers", [])):
        raise ValueError("历史触发词格式无效。")
    if request.get("type") == "resume_train":
        source_job = request.get("recovery_source_job", "")
        if not isinstance(source_job, str) or not source_job:
            raise ValueError("缺少需要恢复的原任务编号。")
        return request
    images = request.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError("请先选择至少一张图片。")
    dataset = Path(request["dataset"]).resolve(strict=True)
    if not dataset.is_dir():
        raise ValueError("图片文件夹不存在。")
    seen = set()
    for item in images:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise ValueError("图片清单格式无效。")
        path = Path(item["path"]).resolve(strict=True)
        if not path.is_relative_to(dataset) or not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError("图片路径超出所选文件夹，或格式无效。")
        if path in seen:
            raise ValueError("图片清单包含重复路径。")
        seen.add(path)
        item["path"] = str(path)
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    args = parser.parse_args()
    report = None
    try:
        request = json.loads(args.request.read_text(encoding="utf-8-sig"))
        job_dir = Path(request["job_dir"]).resolve(strict=True)
        if not job_dir.is_dir():
            raise ValueError("任务目录不存在。")
        report = StatusWriter(job_dir)
        report()
        validate_request(request)
        if request["type"] == "caption":
            caption(request, report)
        elif request["type"] == "resume_train":
            resume_job(request, report)
        else:
            train(request, report)
        return 0
    except Exception as exc:
        details = traceback.format_exc()
        print(details, file=sys.stderr, flush=True)
        if report is not None:
            tail = report.state.get("log_tail", []) + details.splitlines()[-12:]
            report(status="failed", message=str(exc), log_tail=tail)
        return 1


if __name__ == "__main__":
    sys.exit(main())
