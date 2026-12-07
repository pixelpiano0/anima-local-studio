"""Pure caption admission rules. A machine pass is a rule check, not visual truth.

No images, caption files or model runtimes are opened by this module. An explicit
human approval remains distinct from a machine pass and is bound to exact inputs.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import re


GUARD_VERSION = "caption-guard-v3"
POLICY_VERSION = GUARD_VERSION
EVIDENCE_VERSION = "blind-evidence-v1"
VISIBILITY_FIELDS = ("hands", "wrists", "fingers", "forearms", "legs", "seat_contact")
POSE_FIELDS = ("sitting", "arms_crossed", "sleeves_past_wrists", "sleeves_past_fingers")
ACTION_FIELDS = ("arms_raised", "holding_object", "holding_hood", "touching_object", "hand_placement",
                 "standing", "kneeling", "lying", "walking", "running", "crouching", "leaning",
                 "pointing", "reaching", "hugging")
PART_FIELDS = ("hood_outer", "hood_lining", "collar", "sleeve_cuff")
VISIBILITY_VALUES = {"visible", "not_visible", "uncertain"}
POSE_VALUES = {"supported", "unsupported", "uncertain"}
_UNVERIFIED_CODES = {"evidence_missing", "evidence_invalid", "legacy_unverified", "origin_unverified", "image_content_unverified"}
CLOTHING_PARTS = ("shirt", "jacket", "dress", "skirt", "pants", "shorts", "sleeves", "coat", "sweater", "blouse",
                  "hoodie", "vest", "kimono", "uniform", "socks", "stockings", "boots", "shoes", "gloves")
_CANDIDATE_CONFLICT_CODES = {"candidate_hair_length_conflict", "candidate_hair_color_conflict", "candidate_eye_color_conflict", "candidate_mouth_conflict"}
_CANDIDATE_CONFLICT_CODES.update("candidate_clothing_color_" + part + "_conflict" for part in CLOTHING_PARTS)
_ALWAYS_BLOCK = {"caption_empty", "caption_invalid", "image_signature_invalid"}
_COLOR_WORDS = "black|white|gray|grey|silver|red|blue|green|yellow|orange|purple|pink|brown|beige|cream|ivory|lavender|violet|navy"
_COLOR = rf"(?:(?:light|dark|pale|deep)\s+)?(?:{_COLOR_WORDS})"
_COLOR_LIST = rf"{_COLOR}(?:\s*(?:and|/|&)\s*{_COLOR})?"
_OUTER_COLOR = re.compile(rf"\b({_COLOR_LIST})\s+(?:(?:ghost|animal|bunny|face-print|ghost-themed)\s+)?(?:(?:outer|exterior)\s+)?hood\b(?!\s+(?:lining|interior|inside))", re.I)
_OUTER_PREDICATE = re.compile(rf"\b(?:outer\s+)?hood\s+(?:is|looks|appears)\s+({_COLOR_LIST})\b", re.I)
_LINING_COLOR = re.compile(rf"\b({_COLOR_LIST})\s+(?:hood\s+lining|inner\s+hood|hood\s+interior)\b|\b(?:hood\s+lining|inner\s+hood|hood\s+interior|inside\s+of\s+the\s+hood)\s+(?:is|looks|appears)\s+({_COLOR_LIST})\b", re.I)
_RUFFLED_COLLAR = re.compile(r"\b(?:ruffled|frilled|frilly)\s+(?:(?:white|black|gray|grey|lace)\s+)?(?:collar|neckline)\b|\b(?:collar|neckline)\s+(?:is|has|with)\s+(?:(?:a|white|black|gray|grey)\s+){0,2}(?:ruffles|frills|ruffled|frilled)\b", re.I)
_GARMENT_PARTS = {
    "hood": re.compile(r"\bhood(?:ed)?\b", re.I),
    "collar": re.compile(r"\b(?:collar|neckline)\b", re.I),
    "dress": re.compile(r"\bdress\b", re.I),
    "sleeve": re.compile(r"\bsleeves?\b", re.I),
}
_POSE_PATTERNS = {
    "sitting": re.compile(r"\b(?:sitting|seated|sits)\b", re.I),
    "arms_crossed": re.compile(r"\b(?:arms?\s+(?:are\s+)?(?:crossed|folded)|(?:crossed|folded)\s+(?:arms?|forearms?)|crossing\s+(?:(?:her|his|their|the)\s+)?arms)\b", re.I),
    "sleeves_past_wrists": re.compile(r"\bsleeves?\s+(?:past|beyond|over|covering)\s+(?:(?:her|his|the)\s+)?(?:wrists?|hands?)\b", re.I),
    "sleeves_past_fingers": re.compile(r"\bsleeves?\s+(?:past|beyond|over|covering)\s+(?:(?:her|his|the)\s+)?(?:fingers?|fingertips?)\b", re.I),
}
_ACTION_PATTERNS = {
    "arms_raised": re.compile(r"\b(?:(?:arms?|hands?)\s+(?:are\s+)?(?:raised|lifted|up|above)|(?:raising|raised|lifting|lifted)\s+(?:(?:her|his|their|both|one)\s+){0,2}(?:arms?|hands?))\b", re.I),
    "holding_object": re.compile(r"\b(?:holding|holds|carrying|carries|gripping|grasping|clutching)\b", re.I),
    "holding_hood": re.compile(r"\b(?:holding|holds|gripping|grasping|clutching)\s+(?:(?:a|an|the|her|his|their|own|white|black|gray|grey)\s+){0,4}hood\b", re.I),
    "touching_object": re.compile(r"\b(?:touching|touches|stroking|caressing)\b", re.I),
    "hand_placement": re.compile(r"\b(?:hands?|palms?|fingers?)\s+(?:(?:are|is|resting|placed|rests?)\s+){0,2}(?:on|over|behind|under|against|beside)\b", re.I),
    "standing": re.compile(r"\b(?:standing|stands)\b", re.I),
    "kneeling": re.compile(r"\b(?:kneeling|kneels)\b", re.I),
    "lying": re.compile(r"\b(?:lying|reclining|lies)\b", re.I),
    "walking": re.compile(r"\b(?:walking|walks)\b", re.I),
    "running": re.compile(r"\b(?:running|runs)\b", re.I),
    "crouching": re.compile(r"\b(?:crouching|squatting|crouches|squats)\b", re.I),
    "leaning": re.compile(r"\b(?:leaning|leans|bending|bends)\b", re.I),
    "pointing": re.compile(r"\b(?:pointing|points)\b", re.I),
    "reaching": re.compile(r"\b(?:reaching|reaches)\b", re.I),
    "hugging": re.compile(r"\b(?:hugging|embracing|hugs|embraces)\b", re.I),
}
_ACTION_LABELS = {"arms_raised": "抬手或抬臂", "holding_object": "手持物体", "holding_hood": "手持兜帽",
                  "touching_object": "接触物体", "hand_placement": "手部摆放位置", "standing": "站姿",
                  "kneeling": "跪姿", "lying": "躺姿", "walking": "行走", "running": "跑动",
                  "crouching": "蹲姿", "leaning": "倾身动作", "pointing": "手指指向", "reaching": "伸手动作",
                  "hugging": "拥抱动作"}


def caption_sha256(caption):
    return hashlib.sha256(caption.encode("utf-8")).hexdigest()


def _now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def _reason(code, message):
    return {"code": code, "message": message}


def _unique_reasons(reasons):
    result, seen = [], set()
    for reason in reasons:
        if isinstance(reason, dict) and isinstance(reason.get("code"), str) and reason["code"] not in seen:
            result.append({"code": reason["code"], "message": str(reason.get("message", reason["code"]))[:500]})
            seen.add(reason["code"])
    return result


def _signature_ok(signature):
    if not isinstance(signature, dict) or not {"size", "mtime_ns"} <= set(signature):
        return False
    if len(signature) > 16:
        return False
    if any(type(signature[key]) is not int or signature[key] < 0 for key in ("size", "mtime_ns")):
        return False
    if "sha256" in signature and (not isinstance(signature["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", signature["sha256"])):
        return False
    try:
        encoded = json.dumps(signature, allow_nan=False)
    except (ValueError, TypeError):
        return False
    return len(encoded) <= 4096


def _evidence_validation(evidence):
    if not isinstance(evidence, dict):
        return False, "缺少独立看图事实记录"
    if evidence.get("version") != EVIDENCE_VERSION or evidence.get("blind") is not True:
        return False, "事实记录不是当前版本的独立看图结果"
    visibility, pose, parts = (evidence.get(name) for name in ("visibility", "pose", "parts"))
    if not isinstance(visibility, dict) or any(not isinstance(visibility.get(key), str) or visibility[key] not in VISIBILITY_VALUES for key in VISIBILITY_FIELDS):
        return False, "可见性事实记录不完整或格式无效"
    if not isinstance(pose, dict) or any(not isinstance(pose.get(key), str) or pose[key] not in POSE_VALUES for key in POSE_FIELDS):
        return False, "动作支持记录不完整或格式无效"
    actions = evidence.get("actions", {})
    if not isinstance(actions, dict) or any(key not in ACTION_FIELDS or not isinstance(value, str) or value not in POSE_VALUES for key, value in actions.items()):
        return False, "一般动作记录格式无效"
    objects = evidence.get("held_objects", [])
    if not isinstance(objects, list) or len(objects) > 24 or any(not isinstance(value, str) or not value.strip() or len(value) > 120 or "\x00" in value for value in objects):
        return False, "可见接触物体记录格式无效"
    conflicts = evidence.get("candidate_conflicts", [])
    if (not isinstance(conflicts, list) or len(conflicts) > 16 or any(not isinstance(row, dict) or
            not isinstance(row.get("code"), str) or row["code"] not in _CANDIDATE_CONFLICT_CODES or not isinstance(row.get("message"), str) or
            not row["message"].strip() or len(row["message"]) > 500 for row in conflicts)):
        return False, "候选引擎分歧记录格式无效"
    for optional in ("torso", "head"):
        if optional in visibility and (not isinstance(visibility[optional], str) or visibility[optional] not in VISIBILITY_VALUES):
            return False, "可见性事实记录格式无效"
    if not isinstance(parts, dict):
        return False, "衣物部件事实记录缺失"
    for name in PART_FIELDS:
        part = parts.get(name)
        if not isinstance(part, dict) or not isinstance(part.get("present"), str) or part["present"] not in VISIBILITY_VALUES:
            return False, "衣物部件可见性记录不完整或格式无效"
        for field in ("color", "pattern", "structure"):
            if field in part and (not isinstance(part[field], str) or len(part[field]) > 240 or "\x00" in part[field]):
                return False, "衣物部件属性格式无效"
    try:
        if len(json.dumps(evidence, ensure_ascii=False, allow_nan=False)) > 24000:
            return False, "事实记录过长"
    except (ValueError, TypeError):
        return False, "事实记录包含不可保存的值"
    return True, ""


def evidence_is_valid(evidence):
    return _evidence_validation(evidence)[0]


def _normal(text):
    return " ".join(text.casefold().replace("_", " ").split())


def _colors(text):
    """Coarse palette comparisons; do not mistake pattern colors for base color."""
    if not isinstance(text, str):
        return set()
    text = re.split(r"\b(?:with|featuring|pattern|print|markings?)\b", _normal(text), 1)[0]
    chinese = {"白": "white", "黑": "black", "灰": "gray", "银": "silver", "銀": "silver", "红": "red", "紅": "red", "蓝": "blue", "藍": "blue", "绿": "green", "綠": "green", "紫": "purple", "粉": "pink", "棕": "brown"}
    values = {name for char, name in chinese.items() if char in text}
    for match in re.finditer(rf"\b({_COLOR})\b", text):
        value = match.group(1)
        if value in {"dark gray", "dark grey"}:
            values.update({"gray", "black"})
        elif value in {"light gray", "light grey", "silver"}:
            values.update({"gray", "white"})
        else:
            value = re.sub(r"^(?:light|dark|pale|deep)\s+", "", value)
            values.add({"grey": "gray", "ivory": "white", "cream": "white", "navy": "blue", "lavender": "purple", "violet": "purple"}.get(value, value))
    rgb = re.search(r"#([0-9a-f]{6})\b", text)
    if rgb:
        triplet = [int(rgb.group(1)[i:i + 2], 16) for i in (0, 2, 4)]
    else:
        rgb = re.search(r"rgb\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)", text)
        triplet = [int(rgb.group(i)) for i in (1, 2, 3)] if rgb else None
    if triplet and all(0 <= value <= 255 for value in triplet):
        lo, hi = min(triplet), max(triplet)
        if hi < 60:
            values.add("black")
        elif lo > 210:
            values.add("white")
        elif hi - lo < 35:
            values.add("gray")
        else:
            palette = {"red": (220, 40, 40), "green": (40, 160, 50), "blue": (50, 70, 210),
                       "yellow": (230, 220, 40), "orange": (240, 140, 30), "purple": (140, 60, 180),
                       "pink": (240, 130, 170), "brown": (130, 80, 40)}
            values.add(min(palette, key=lambda key: sum((a - b) ** 2 for a, b in zip(triplet, palette[key]))))
    return values


def _hood_claims(clause):
    claims = []
    for pattern, part in ((_OUTER_COLOR, "hood_outer"), (_OUTER_PREDICATE, "hood_outer"), (_LINING_COLOR, "hood_lining")):
        for match in pattern.finditer(clause):
            text = next((value for value in match.groups() if value), "")
            if text:
                target = part
                if pattern is _OUTER_PREDICATE and re.match(r"\s+(?:inside|internally|on (?:the|its) inside)\b", clause[match.end():], re.I):
                    target = "hood_lining"
                claims.append((target, _colors(text)))
    if re.search(r"\bhood\b", clause, re.I):
        for match in re.finditer(rf"\b({_COLOR_LIST})\s+lining\b", clause, re.I):
            claims.append(("hood_lining", _colors(match.group(1))))
    return claims


def _positive_pose(clause, name):
    for match in _POSE_PATTERNS[name].finditer(clause):
        before = clause[max(0, match.start() - 18):match.start()]
        if re.search(r"\b(?:not|without|never)\s+(?:visibly\s+)?$", before):
            continue
        return True
    return False


def _positive_action(clause, pattern):
    for match in pattern.finditer(clause):
        before = clause[max(0, match.start() - 24):match.start()]
        if re.search(r"\b(?:not|without|never|no)\s+(?:visibly\s+)?$", before):
            continue
        return True
    return False


def _held_object_matches(clause, objects):
    def clean(text):
        text = re.sub(r"\b(?:a|an|the|her|his|their|its|own|both|one|white|black|gray|grey)\b", " ", _normal(text))
        return " ".join(text.split())
    def garment_fabric(text):
        # Only an explicit lower-garment fabric/hem relation is synonymous here.
        # A flower near a dress, a dress ribbon, hood or phone is a different
        # object; merely mentioning a dress later in the clause cannot match.
        return bool(re.fullmatch(r"(?:(?:dress|skirt)(?:'s)?\s+(?:hem|fabric|cloth|material)|"
                                 r"(?:hem|fabric|cloth|material)\s+(?:of\s+)?(?:dress|skirt))", text))
    matches = list(re.finditer(r"\b(?:holding|holds|carrying|carries|gripping|grasping|clutching)\s+", clause))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(clause)
        target = re.split(r"\b(?:while|with|in front|beside|behind|against)\b|[.;]", clause[match.end():end], 1)[0]
        target = clean(target)
        if not target:
            return False
        matched = False
        for obj in objects:
            key = clean(obj)
            if (key and (re.search(r"(?<![a-z])" + re.escape(key) + r"(?![a-z])", target) or
                         re.search(r"(?<![a-z])" + re.escape(target) + r"(?![a-z])", key)) or
                    garment_fabric(target) and garment_fabric(key)):
                matched = True
                break
        if not matched:
            return False
    return True


def _action_reasons(clauses, evidence):
    visibility, actions = evidence["visibility"], evidence.get("actions", {})
    reasons = []
    lower_body = {"standing", "kneeling", "lying", "walking", "running", "crouching"}
    hands = {"holding_object", "holding_hood", "touching_object", "hand_placement", "pointing"}
    for name, pattern in _ACTION_PATTERNS.items():
        matching = [clause for clause in clauses if _positive_action(clause, pattern)]
        if not matching:
            continue
        label = _ACTION_LABELS[name]
        if actions.get(name) != "supported":
            reasons.append(_reason("action_" + name + "_unverified", label + "没有独立看图事实支持"))
            continue
        if name in lower_body:
            enough = visibility["legs"] == "visible" or (name == "lying" and visibility["seat_contact"] == "visible")
        elif name in hands:
            enough = visibility["hands"] == "visible" or (name == "pointing" and visibility["fingers"] == "visible")
        elif name == "leaning":
            enough = visibility.get("torso") == "visible"
        else:
            enough = visibility["forearms"] == "visible"
        if not enough:
            reasons.append(_reason("action_" + name + "_visibility", label + "超出当前可见范围"))
        if name == "holding_object" and any(not _held_object_matches(clause, evidence.get("held_objects", [])) for clause in matching):
            reasons.append(_reason("action_held_object_unverified", "所描述的手持物体不在独立可见接触物体记录中"))
    return reasons


def _duplicate_risks(clauses):
    facts = Counter()
    for clause in clauses:
        # Hierarchical tags (dress/white dress) and short modifiers are legitimate.
        if len(re.findall(r"[a-z]+", clause)) < 8:
            continue
        clause_facts = set()
        for part, colors in _hood_claims(clause):
            for color in colors:
                clause_facts.add((part, "color", color))
        if _RUFFLED_COLLAR.search(clause):
            clause_facts.add(("collar", "structure", "ruffled"))
        for part, noun in (("dress", "dress"), ("sleeve", "sleeves?")):
            for match in re.finditer(rf"\b({_COLOR_LIST})\s+{noun}\b|\b{noun}\s+is\s+({_COLOR_LIST})\b", clause):
                for color in _colors(next(value for value in match.groups() if value)):
                    clause_facts.add((part, "color", color))
        facts.update(clause_facts)
    repeated = [fact for fact, count in facts.items() if count >= 3]
    if repeated:
        return [_reason("repeated_garment_fact", "多条长句反复重述同一衣物部件属性，请合并后核对")]
    return []


def _assess_reasons(caption, image_signature, evidence):
    reasons, warnings = [], []
    if not isinstance(caption, str) or "\x00" in caption or len(caption) > 65536:
        return [_reason("caption_invalid", "描述类型、长度或控制字符无效")], warnings, False
    if not caption.strip():
        reasons.append(_reason("caption_empty", "图片描述为空"))
    if not _signature_ok(image_signature):
        reasons.append(_reason("image_signature_invalid", "缺少有效的当前图片签名"))
    elif "sha256" not in image_signature:
        reasons.append(_reason("image_content_unverified", "图片检查记录缺少完整内容校验，请重新审核"))
    clauses = [_normal(part) for part in re.split(r"[,，\n\r]+", caption) if part.strip()]
    reasons.extend(_duplicate_risks(clauses))
    # A failed fact extraction cannot erase deterministic WD/VLM disagreements
    # collected separately after the blind observation. Incomplete evidence will
    # still be rejected below, and never grants a machine pass.
    conflicts = evidence.get("candidate_conflicts", []) if isinstance(evidence, dict) else []
    if isinstance(conflicts, list) and len(conflicts) <= 16:
        reasons.extend(row for row in conflicts if isinstance(row, dict) and isinstance(row.get("code"), str) and
                       row["code"] in _CANDIDATE_CONFLICT_CODES and isinstance(row.get("message"), str) and len(row["message"]) <= 500)
    valid_evidence, message = _evidence_validation(evidence)
    if not valid_evidence:
        reasons.append(_reason("evidence_missing" if evidence is None else "evidence_invalid", message))
        return _unique_reasons(reasons), warnings, False
    visibility, pose, parts = (evidence[name] for name in ("visibility", "pose", "parts"))
    reasons.extend(_action_reasons(clauses, evidence))
    for name, label in (("sitting", "坐姿"), ("arms_crossed", "双臂交叉"),
                        ("sleeves_past_wrists", "袖子盖过手腕"), ("sleeves_past_fingers", "袖子盖过手指")):
        if not any(_positive_pose(clause, name) for clause in clauses):
            continue
        if pose[name] != "supported":
            reasons.append(_reason("pose_" + name + "_unverified", label + "缺少独立图像支持"))
            continue
        if name == "sitting":
            enough = visibility["legs"] == "visible" or visibility["seat_contact"] == "visible"
        elif name == "arms_crossed":
            enough = visibility["forearms"] == "visible"
        else:
            # Covered fingers need not be visible themselves. The coverage
            # relation still needs a supported pose plus an identifiable cuff/hand.
            enough = any(visibility[key] == "visible" for key in ("hands", "wrists", "fingers")) or parts["sleeve_cuff"]["present"] == "visible"
        if not enough:
            reasons.append(_reason("pose_" + name + "_visibility", label + "超出当前可见范围"))
    for clause in clauses:
        if (re.search(r"\bhood(?:ed)?\b", clause) and not re.search(r"\b(?:lining|inner|inside|interior)\b", clause)
                and parts["hood_outer"]["present"] != "visible"):
            reasons.append(_reason("hood_outer_not_visible", "兜帽外层在独立事实表中不可确认"))
        if (re.search(r"\b(?:collar|neckline)\b", clause) and not _RUFFLED_COLLAR.search(clause)
                and parts["collar"]["present"] != "visible"):
            reasons.append(_reason("collar_not_visible", "领口部件在独立事实表中不可确认"))
        for name, colors in _hood_claims(clause):
            part = parts[name]
            title = "兜帽外层" if name == "hood_outer" else "兜帽内衬"
            if part["present"] != "visible":
                reasons.append(_reason(name + "_not_visible", title + "在独立事实表中不可确认"))
                continue
            actual = _colors(part.get("color", ""))
            if not actual:
                reasons.append(_reason(name + "_color_unverified", title + "颜色尚未确认"))
            elif colors and colors.isdisjoint(actual):
                reasons.append(_reason(name + "_color_conflict", title + "颜色与独立图像事实不一致"))
        if _RUFFLED_COLLAR.search(clause):
            collar = parts["collar"]
            structure = _normal(collar.get("structure", ""))
            if collar["present"] != "visible":
                message = "褶边领口没有可见依据"
                if re.search(r"ruffl|frill|褶|荷叶|荷葉", parts["sleeve_cuff"].get("structure", ""), re.I):
                    message += "；袖口褶边不能作为领口依据"
                reasons.append(_reason("ruffled_collar_unverified", message))
            elif not re.search(r"ruffl|frill|褶|荷叶|荷葉", structure):
                code = "ruffled_collar_unverified" if structure in {"", "unknown", "uncertain", "not visible"} else "collar_structure_conflict"
                reasons.append(_reason(code, "褶边领口与独立部件结构记录不符或未确认"))
    return _unique_reasons(reasons), warnings, True


def assess_caption(caption, image_signature, evidence=None, engine="", origin="unknown"):
    reasons, warnings, valid_evidence = _assess_reasons(caption, image_signature, evidence)
    semantic = [reason for reason in reasons if reason["code"] not in _UNVERIFIED_CODES]
    status = "needs_review" if semantic else "passed" if valid_evidence and not reasons else "unverified"
    return {"version": GUARD_VERSION, "status": status, "blocking_reasons": reasons,
            "warnings": warnings, "caption_sha256": caption_sha256(caption) if isinstance(caption, str) else "",
            "image_signature": deepcopy(image_signature) if isinstance(image_signature, dict) else None,
            "review_engine": str(engine or "")[:240], "origin": str(origin or "unknown")[:80],
            "checked_at": _now(), "evidence": deepcopy(evidence) if valid_evidence else None}


def _binding_reasons(guard, caption, image_signature):
    if not isinstance(guard, dict):
        return [_reason("guard_missing", "没有有效的描述安全检查记录")]
    reasons = []
    if guard.get("version") != GUARD_VERSION:
        reasons.append(_reason("guard_policy_mismatch", "描述安全检查版本已过期"))
    if not isinstance(caption, str) or not caption.strip() or "\x00" in caption:
        reasons.append(_reason("caption_empty" if isinstance(caption, str) and not caption.strip() else "caption_invalid", "当前描述为空或无效"))
    elif guard.get("caption_sha256") != caption_sha256(caption):
        reasons.append(_reason("caption_changed", "描述在检查后发生变化，请重新检查或确认"))
    if not _signature_ok(image_signature) or not _signature_ok(guard.get("image_signature")):
        reasons.append(_reason("image_signature_invalid", "当前图片签名无效"))
    elif guard["image_signature"] != image_signature:
        reasons.append(_reason("image_changed", "图片在检查后发生变化，请重新检查或确认"))
    return reasons


def _semantic_reasons(guard, caption, image_signature):
    recomputed = assess_caption(caption, image_signature, guard.get("evidence"),
                               guard.get("review_engine", ""), guard.get("origin", "unknown"))
    stored = guard.get("blocking_reasons", [])
    if not isinstance(stored, list) or any(not isinstance(reason, dict) or not isinstance(reason.get("code"), str) for reason in stored):
        stored = [_reason("guard_risks_invalid", "安全检查风险列表无效")]
    return _unique_reasons([reason for reason in stored + recomputed["blocking_reasons"]
                            if isinstance(reason, dict) and reason.get("code") not in _UNVERIFIED_CODES])


def _acknowledged(guard, caption, image_signature):
    ack = guard.get("manual_ack")
    if isinstance(ack, dict):
        if (ack.get("caption_sha256") != caption_sha256(caption) or
                ack.get("image_signature") != image_signature or ack.get("policy_version") != GUARD_VERSION):
            return set()
        codes = ack.get("risk_codes", [])
    else:
        # Backwards-compatible names for callers that already keep the binding
        # in this exact guard object. manual_ack is the preferred explicit form.
        codes = guard.get("ackriskcodes", guard.get("acknowledged_risk_codes", guard.get("acknowledged_risks", [])))
    if not isinstance(codes, (list, tuple, set)):
        return set()
    return {item if isinstance(item, str) else item.get("code") for item in codes
            if isinstance(item, str) or isinstance(item, dict) and isinstance(item.get("code"), str)}


def validate_guard(guard, caption, image_signature):
    reasons = _binding_reasons(guard, caption, image_signature)
    if reasons:
        return False, reasons
    semantic = _semantic_reasons(guard, caption, image_signature)
    if any(reason["code"] in _ALWAYS_BLOCK for reason in semantic):
        return False, semantic
    status = guard.get("status")
    if status == "user_accepted":
        acceptance = guard.get("user_acceptance")
        if (not isinstance(acceptance, dict) or acceptance.get("mode") != "bulk" or
                acceptance.get("explicit_accept") is not True or
                acceptance.get("policy_version") != GUARD_VERSION or
                acceptance.get("caption_sha256") != caption_sha256(caption) or
                acceptance.get("image_signature") != image_signature or
                not re.fullmatch(r"[0-9a-f]{64}", str(image_signature.get("sha256", ""))) or
                not re.fullmatch(r"[0-9a-f]{64}", str(acceptance.get("source_caption_hash", ""))) or
                not re.fullmatch(r"[0-9a-f]{64}", str(acceptance.get("proposal_sha256", ""))) or
                not isinstance(acceptance.get("batch_id"), str) or not acceptance["batch_id"] or
                not isinstance(acceptance.get("accepted_at"), str) or not acceptance["accepted_at"]):
            return False, [_reason("user_acceptance_invalid", "批量采纳记录缺失或与当前图片、描述、规则不一致")]
        acknowledged = acceptance.get("risk_codes")
        if not isinstance(acknowledged, list) or any(not isinstance(code, str) for code in acknowledged):
            return False, [_reason("user_acceptance_invalid", "批量采纳风险记录无效")]
        missing = [reason for reason in semantic if reason["code"] not in acknowledged]
        return not missing, missing
    if status == "human_verified":
        missing = [reason for reason in semantic if reason["code"] not in _acknowledged(guard, caption, image_signature)]
        return (not missing), missing
    if status != "passed":
        reasons = semantic or list(guard.get("blocking_reasons", []))
        return False, _unique_reasons(reasons + [_reason("guard_unapproved", "描述还有未处理的审核风险或尚未确认")])
    if not evidence_is_valid(guard.get("evidence")):
        return False, [_reason("evidence_invalid", "机器通过记录缺少有效的独立看图事实")]
    if "sha256" not in image_signature:
        return False, [_reason("image_content_unverified", "机器通过记录缺少图片完整内容校验")]
    return (not semantic), semantic


def admission_for_caption(caption, image_signature, metadata):
    metadata = metadata if isinstance(metadata, dict) else {}
    current = metadata.get("caption_guard")
    if validate_guard(current, caption, image_signature)[0]:
        return deepcopy(current)
    def image_matches(previous):
        if previous == image_signature:
            return True
        return (_signature_ok(previous) and set(previous) == {"size", "mtime_ns"} and
                _signature_ok(image_signature) and "sha256" in image_signature and
                all(previous[key] == image_signature[key] for key in ("size", "mtime_ns")))
    exact_bound = (isinstance(current, dict) and isinstance(caption, str) and
                   current.get("caption_sha256") == caption_sha256(caption) and
                   _signature_ok(image_signature) and current.get("image_signature") == image_signature)
    current_bound = (isinstance(current, dict) and isinstance(caption, str) and
                     current.get("caption_sha256") == caption_sha256(caption) and image_matches(current.get("image_signature")))
    # Old policy results cannot pass validation directly. Their same-input known
    # risks remain relevant, however, and cannot be erased by a legacy review flag.
    # A past machine policy may not have collected newly required risk checks.
    # Reusing its evidence to mint a current machine pass would silently upgrade
    # an unchecked caption. Explicit old human confirmations are handled below.
    evidence = current.get("evidence") if exact_bound and current.get("version") == GUARD_VERSION else None
    engine = (current.get("review_engine") if current_bound else None) or metadata.get("ai_review_engine", "")
    origin = "ai" if metadata.get("ai_caption") else "unknown"
    assessed = assess_caption(caption, image_signature, evidence=evidence, engine=engine, origin=origin)
    reviewed = (isinstance(caption, str) and caption.strip() and _signature_ok(image_signature) and
                metadata.get("reviewed_hash") == caption_sha256(caption) and image_matches(metadata.get("reviewed_image")))
    if reviewed:
        semantic = _semantic_reasons(current if current_bound else assessed, caption, image_signature)
        human = deepcopy(assessed)
        human.update(status="human_verified", origin="human", blocking_reasons=semantic)
        if current_bound and isinstance(current.get("manual_ack"), dict):
            human["manual_ack"] = deepcopy(current["manual_ack"])
        # Existing explicit acknowledgements can be stored separately by a UI,
        # but they must carry their own current content/image/version binding.
        elif isinstance(metadata.get("caption_guard_ack"), dict):
            human["manual_ack"] = deepcopy(metadata["caption_guard_ack"])
        if validate_guard(human, caption, image_signature)[0]:
            return human
        assessed.update(status="needs_review", blocking_reasons=semantic)
        return assessed
    if current_bound:
        assessed["blocking_reasons"] = _unique_reasons(assessed["blocking_reasons"] + _semantic_reasons(current, caption, image_signature))
        if any(reason["code"] not in _UNVERIFIED_CODES for reason in assessed["blocking_reasons"]):
            assessed["status"] = "needs_review"
    if assessed["status"] == "unverified":
        code = "legacy_unverified" if origin == "ai" else "origin_unverified"
        assessed["blocking_reasons"] = _unique_reasons(assessed["blocking_reasons"] + [_reason(code, "旧版 AI 描述尚未通过当前检查或人工确认" if origin == "ai" else "描述缺少当前有效的审核或人工确认记录")])
    return assessed
