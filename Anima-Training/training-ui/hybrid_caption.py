"""Pure, bounded composition rules for visually verified hybrid captions.

This module does not infer attributes, load models, or open images. WD scores are
candidate evidence for a subsequent visual check, never instructions to append a
tag. The merger only receives strings already approved by the caption parser.
"""
from __future__ import annotations

import math
import re
import unicodedata

HYBRID_VERSION = "hybrid-caption-v1"
MAX_CHARACTER_TAGS = 20
MAX_CANDIDATES = 32
MAX_INPUT_CHARACTERS = 2048

_COLORS = "black|white|silver|gray|grey|brown|blonde|blond|red|orange|yellow|green|blue|purple|pink|aqua|teal|violet|hazel|amber|gold|golden"
_COLOR_RE = {
    "hair_color": re.compile(r"\b(" + _COLORS + r")(?:\s*(?:and|/)\s*(" + _COLORS + r"))?\s+hair\b"),
    "eye_color": re.compile(r"\b(" + _COLORS + r")(?:\s*(?:and|/)\s*(" + _COLORS + r"))?\s+eyes?\b"),
}
_COLOR_ADJECTIVE_RE = {
    "hair_color": re.compile(r"\b(" + _COLORS + r")[- ]haired\b"),
    "eye_color": re.compile(r"\b(" + _COLORS + r")[- ]eyed\b"),
}
_COLOR_PREDICATE_RE = {
    "hair_color": re.compile(r"\bhair (?:is|looks|appears)\s+(?:dark\s+|light\s+)?(" + _COLORS + r")\b"),
    "eye_color": re.compile(r"\beyes? (?:are|is|look|looks|appear|appears)\s+(?:dark\s+|light\s+)?(" + _COLORS + r")\b"),
}
_LENGTH_RE = re.compile(r"\b(very long|absurdly long|long|medium|short|shoulder[- ]length|chin[- ]length)\s+hair\b")
_COUNT_RE = re.compile(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|a|an)\s*(\+)?\s*(girls?|boys?|women|woman|men|man|persons?|people|characters?)\b")
_NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                 "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_SUBJECT_RE = re.compile(r"\b(girl|woman|female|boy|man|male|person|character|subject|figure)\b")
_SPATIAL_BEFORE = re.compile(r"\b(left|right|first|second|foreground|background|front|rear)\s+(girl|woman|female|boy|man|male|person|character|subject|figure)\b")
_SPATIAL_AFTER = re.compile(r"\b(girl|woman|female|boy|man|male|person|character|subject|figure)\s+(?:on|at|in|to)\s+(?:the\s+)?(left|right|foreground|background|front|rear)\b")
_EYES_HIDDEN = re.compile(r"\b(?:closed eyes|eyes (?:are )?closed|both eyes (?:are )?closed|eyes (?:are )?(?:hidden|covered|obscured|not visible)|(?:hidden|covered|obscured|unseen) eyes|eye colou?r (?:is )?(?:unclear|unknown|not visible)|blindfold(?:ed)?|hair over (?:both )?eyes)\b")
_ACTION_RE = re.compile(r"\b(?:standing|sitting|seated|kneeling|lying|walking|running|crouching|leaning|holding|carrying|touching|embracing|hugging|reaching|raising|raised|lifting|resting|bending|turning|placing|crossing|straddling|looking|facing|pointing|gripping|hand|hands|arms?|legs?)\b")
_FRAMING_RE = re.compile(r"\b(?:full body|upper body|lower body|portrait|close[- ]up|cowboy shot|wide shot|medium shot|cropped|from (?:above|below|behind|side)|side view|front view|back view|profile|camera|viewpoint|perspective|overhead|foreshortening)\b")
_SCENE_RE = re.compile(r"\b(?:indoors|outdoors|interior|exterior|background|foreground|room|bedroom|garden|forest|beach|street|city|park|sky|window|curtain|sunlight|sunset|sunrise|night|daytime|lighting|light|shadow|lit|bokeh|rain|snow)\b")
_CLOTHING_RE = re.compile(r"\b(?:dress|shirt|blouse|skirt|coat|jacket|sweater|cardigan|uniform|pants|trousers|shorts|stockings|thighhighs|pantyhose|socks|boots|shoes|gloves|sleeves|vest|scarf|tie|belt|kimono|yukata|cape|hoodie|overalls|apron|outfit|clothing|wearing|clothes|swimsuit|bikini|micro bikini|swimwear|underwear|lingerie|bra|panties|thong|g-string|leotard|bodysuit|bodystocking|corset|camisole|nightgown|negligee|garter|garters|garter belt|pantyshot)\b")
_ACCESSORY_RE = re.compile(r"\b(?:ribbon|bow|hair ornament|hairclip|hair clip|hairpin|headband|hairband|hat|cap|earrings?|glasses|sunglasses|necklace|bracelet|choker|tiara|crown|hair flower|hair rings)\b")
_HAIR_STYLE_RE = re.compile(r"\b(?:hair|bangs|ponytail|twintails|braids?|braided|hair bun|bun hair|ahoge|sidelocks|hime cut|bob cut|pixie cut)\b")
_APPEARANCE_RE = re.compile(r"\b(?:blush|smile|smiling|freckles|mole|pointy ears|animal ears|cat ears|fox ears|tail|eyelashes|eyes|eyebrows|heterochromia|expression|breasts?|large breasts|medium breasts|small breasts|huge breasts|gigantic breasts|flat chest|chest|cleavage|underboob|sideboob|cameltoe|navel|midriff|hips|thighs|ass|buttocks|butt|nipples?|areolae?|nude|naked|nudity|topless|bottomless|pregnant|pregnancy|lactation|breastfeeding|muscular|slender|curvy|petite|plump|loli|shota|child|children|toddler|baby|infant|teen|teenage|schoolgirl|schoolboy|elderly|mature (?:female|male|woman|man)|young (?:girl|boy|woman|man)|old (?:woman|man)|aged (?:down|up))\b")

_GROUP_ORDER = {"count": 0, "hair_length": 10, "hair_style": 11, "hair_color": 12,
                "eye_color": 13, "appearance": 20, "accessories": 30,
                "clothing": 40, "pose_action": 50, "framing": 60,
                "environment": 70, "other": 80}
_CORE_GROUPS = {"count", "hair_length", "hair_style", "hair_color", "eye_color", "appearance", "accessories", "clothing"}


def _key(value):
    text = unicodedata.normalize("NFKC", value).casefold().replace("_", " ")
    return " ".join(text.split()).strip(" ,")


def _color(value):
    return {"grey": "gray", "blond": "blonde", "golden": "gold"}.get(value, value)


def _canonical_short(text):
    key = _key(text)
    exact = _COUNT_RE.fullmatch(key)
    if exact:
        number, plus, subject = exact.groups()
        number = _NUMBER_WORDS.get(number, number)
        singular = "girl" if subject in {"girl", "girls", "woman", "women"} else "boy" if subject in {"boy", "boys", "man", "men"} else "person"
        suffix = "s" if str(number) != "1" or plus else ""
        return f"{number}{plus or ''}{singular}{suffix}"
    if len(key.split()) <= 5:
        key = re.sub(r"\bblond\b", "blonde", key)
        key = re.sub(r"\bgrey\b", "gray", key)
        return key
    return " ".join(text.strip().split())


def _counts(text):
    # "a woman holding ..." describes one member, not the total number of women.
    # Only an independent count tag may participate in exclusive count checks.
    match = _COUNT_RE.fullmatch(_key(text))
    if not match:
        return []
    number, plus, subject = match.groups()
    number = int(_NUMBER_WORDS.get(number, number))
    group = "female" if subject in {"girl", "girls", "woman", "women"} else "male" if subject in {"boy", "boys", "man", "men"} else "total"
    return [(group, number, bool(plus))]


def _minimum_people_from_clause(text):
    # A numeric plural clause can establish multiplicity, but never overrides a
    # total count or treats an indefinite "a woman" as a global count.
    return max((int(_NUMBER_WORDS.get(match.group(1), match.group(1)))
                for match in _COUNT_RE.finditer(_key(text))), default=0)


def _clearly_single_person(values):
    """Only strip a subject when independent count evidence establishes one person."""
    clean = [value for value in values if isinstance(value, str)]
    counts = [item for value in clean for item in _counts(value)]
    has_single = any(_key(value) == "solo" for value in clean) or any(number == 1 and not plus for _, number, plus in counts)
    if not has_single or any(number != 1 or plus for _, number, plus in counts):
        return False
    genders = {group for group, _, _ in counts if group in {"female", "male"}}
    genders.update(scope for value in clean if (scope := _scope(value)) in {"female", "male"})
    if len(genders) > 1:
        return False
    return not any(_minimum_people_from_clause(value) >= 2 or re.search(
        r"\b(?:another|other|multiple|several) (?:girls?|women|woman|boys?|men|man|people|persons?|characters?)\b", _key(value)
    ) for value in clean)


def _canonical_single_feature(text):
    """Collapse only a complete, simple one-person attribute sentence.

    This is not a general paraphraser: action/relationship clauses and detailed
    clothing descriptions remain intact even when they were put in the wrong
    model output section.
    """
    key = _key(text).rstrip(".").strip()
    subject = r"(?:(?:(?:the|a|an)\s+)?(?:woman|girl|man|boy|person|character|subject|figure)|she|he)"
    if re.fullmatch(subject + r" (?:is smiling|smiles)", key):
        return "smile"
    match = re.fullmatch(subject + r" has (.+)", key)
    if match:
        trait = re.sub(r"^(?:a|an)\s+", "", match.group(1))
        if re.fullmatch(r"blush(?: on (?:(?:her|his|their|the) )?cheeks)?", trait):
            return "blush"
        if (len(trait.split()) <= 5 and not re.search(r"\b(?:with|and|or|while|that|which)\b", trait)
                and not _ACTION_RE.search(trait) and _group(trait) in {
                    "hair_length", "hair_style", "hair_color", "eye_color", "appearance", "accessories"}):
            return trait
    match = re.fullmatch(subject + r" is wearing (.+)", key)
    if match:
        clothing = re.sub(r"^(?:a|an)\s+", "", match.group(1))
        if (len(clothing.split()) <= 5 and not re.search(r"\b(?:with|and|or|while|that|which)\b", clothing)
                and not _ACTION_RE.search(clothing) and _group(clothing) in {"clothing", "accessories"}):
            return clothing
    return text


def _core_clause(text, group):
    """Core is an atomic attribute, not every sentence mentioning that attribute."""
    if group not in _CORE_GROUPS:
        return False
    compact = _canonical_single_feature(text)
    if compact != text:
        # Used for classification only: a multi-person subject remains in text.
        return _core_clause(compact, _group(compact))
    key = _key(text)
    if len(key.split()) <= 5 and not re.search(
        r"\b(?:with|in|on|at|of|to|whose|while|wearing|has|have|is|are)\b", key
    ):
        return True
    # Explicit subject attribution is retained for multi-person atomic traits.
    # Longer clothing, placement, and multi-attribute relationships stay detail.
    scoped = re.fullmatch(
        r"(?:(?:the|a|an) )?(?:(?:left|right|first|second|foreground|background) )?"
        r"(?:woman|girl|man|boy|person|character|subject|figure) (?:with|has) (.+)", key)
    return bool(scoped and len(key.split()) <= 9 and _core_clause(scoped.group(1), _group(scoped.group(1))))


def _positive_detail_attributes(text):
    """Recover explicit adjacent hair/eye facts, never guesses or object attributes."""
    key = _key(text)
    if re.search(r"\b(?:not|no|without|neither|uncertain|unclear|unknown|possibly|perhaps|maybe|might|could|seems?|appears?|hidden|covered|obscured|if|whether)\b|\?", key):
        return []
    # Stop before actions/held objects or clothes: a black-haired doll being held
    # by the girl is not evidence of the girl's hair color.
    boundary = _ACTION_RE.search(key)
    prefix = key[:boundary.start()] if boundary else key
    prefix = re.split(r"\b(?:wearing|dressed)\b", prefix, maxsplit=1)[0]
    subject = re.search(r"\b(?:girl|woman|boy|man|person|character|subject|figure)\s+(?:with|has|whose)\s+(.+)", prefix)
    if not subject:
        return []
    attributes = re.split(r"\bwith\b", subject.group(1), maxsplit=1)[0]
    if re.search(r"\w['’]s\b", attributes):
        return []
    features = _features(attributes)
    result = []
    if "hair_length" in features:
        result.extend(match.group(0) for match in _LENGTH_RE.finditer(attributes))
    for feature, noun in (("hair_color", "hair"), ("eye_color", "eyes")):
        if feature not in features:
            continue
        # Deliberately restrict promotion to explicit '<color> hair/eyes'.
        # More complex predicates remain in the original detailed clause.
        values = {_color(value) for match in _COLOR_RE[feature].finditer(attributes) for value in match.groups() if value}
        result.extend(value + " " + noun for value in sorted(values))
    return result


def _group(text):
    key = _key(text)
    if key in {"solo", "no humans", "no people"} or _COUNT_RE.fullmatch(key):
        return "count"
    # Relationship-bearing phrases stay intact and are not moved to character
    # attributes just because they mention hair, eyes, or clothing.
    if _ACTION_RE.search(key):
        return "pose_action"
    if _FRAMING_RE.search(key):
        return "framing"
    if _COLOR_RE["hair_color"].search(key):
        return "hair_color"
    if _COLOR_RE["eye_color"].search(key):
        return "eye_color"
    if _LENGTH_RE.search(key):
        return "hair_length"
    if _ACCESSORY_RE.search(key):
        return "accessories"
    if _HAIR_STYLE_RE.search(key):
        return "hair_style"
    if _CLOTHING_RE.search(key):
        return "clothing"
    if _SCENE_RE.search(key):
        return "environment"
    if _APPEARANCE_RE.search(key):
        return "appearance"
    return "other"


def _scope(text):
    key = _key(text)
    def subject_group(subject):
        return "female" if subject in {"girl", "woman", "female"} else "male" if subject in {"boy", "man", "male"} else "person"
    match = _SPATIAL_BEFORE.search(key)
    if match:
        return match.group(1) + ":" + subject_group(match.group(2))
    match = _SPATIAL_AFTER.search(key)
    if match:
        return match.group(2) + ":" + subject_group(match.group(1))
    match = _SUBJECT_RE.search(key)
    if match:
        return subject_group(match.group(1))
    if re.search(r"\b(?:she|her)\b", key):
        return "female"
    if re.search(r"\b(?:he|his)\b", key):
        return "male"
    return None


def _features(text):
    key = _key(text)
    found = {}
    for group, regex in _COLOR_RE.items():
        values = {_color(value) for match in regex.finditer(key) for value in match.groups() if value}
        values.update(_color(match.group(1)) for match in _COLOR_ADJECTIVE_RE[group].finditer(key))
        values.update(_color(match.group(1)) for match in _COLOR_PREDICATE_RE[group].finditer(key))
        if values:
            found[group] = values
    lengths = set()
    for match in _LENGTH_RE.finditer(key):
        value = match.group(1)
        lengths.add("long" if "long" in value else "short" if value == "short" or "chin" in value else "medium")
    if lengths:
        found["hair_length"] = lengths
    return found


def build_visual_candidates(scored_rows, max_candidates=MAX_CANDIDATES, max_input_chars=MAX_INPUT_CHARACTERS):
    """Bound WD visual candidates; raw visual scores below .35 never enter here."""
    if not isinstance(scored_rows, (list, tuple)):
        raise ValueError("scored_rows must be a list of WD score dictionaries")
    limit = max(1, min(MAX_CANDIDATES, int(max_candidates)))
    character_limit = max(1, min(MAX_INPUT_CHARACTERS, int(max_input_chars)))
    candidates = {}
    for row in scored_rows:
        if not isinstance(row, dict) or str(row.get("category", "0")) != "0":
            continue
        tag = row.get("tag", row.get("name"))
        score = row.get("visual_score", row.get("score"))
        if not isinstance(tag, str) or len(tag) > 120 or any(ord(char) < 32 for char in tag):
            continue
        if type(score) not in {int, float} or not math.isfinite(score) or not 0.35 <= score <= 1:
            continue
        tag = _canonical_short(tag)
        group = _group(tag)
        if not tag or group not in _CORE_GROUPS:
            continue
        high = 0.75 if group in {"count", "eye_color"} else 0.65
        candidate = {"tag": tag, "score": round(float(score), 6), "group": group,
                     "confidence": "high" if score >= high else "candidate"}
        previous = candidates.get(_key(tag))
        if previous is None or previous["score"] < candidate["score"]:
            candidates[_key(tag)] = candidate
    candidates = list(candidates.values())
    candidates.sort(key=lambda item: (-item["score"], _GROUP_ORDER[item["group"]], item["tag"]))
    bounded, used = [], 0
    for item in candidates:
        cost = len(item["tag"])
        if len(bounded) >= limit:
            break
        if used + cost > character_limit:
            continue
        bounded.append(item)
        used += cost
    # Present candidates in logical order; selection itself prioritizes evidence.
    bounded.sort(key=lambda item: (_GROUP_ORDER[item["group"]], -item["score"], item["tag"]))
    return {"version": HYBRID_VERSION, "source": "wd_visual", "candidates": bounded,
            "warnings": [], "input_characters": used}


def merge_hybrid(character_tags, detail_phrases, trigger, max_tags=60, *, filename_tags=None):
    """Order confirmed clauses and conservatively omit unresolved contradictions.

    Rejected clauses are retained verbatim in audit records. In particular, this
    function never strips a hair/eye substring out of an action sentence and
    silently changes the sentence's meaning.
    """
    if not isinstance(trigger, str) or not trigger.strip() or len(trigger) > 120 or any(ord(char) < 32 or char == "," for char in trigger):
        raise ValueError("trigger must be a nonempty single tag")
    if filename_tags is None:
        filename_tags = []
    if not isinstance(character_tags, (list, tuple)) or not isinstance(detail_phrases, (list, tuple)) or not isinstance(filename_tags, (list, tuple)):
        raise ValueError("character_tags and detail_phrases must be lists")
    limit = max(1, min(100, int(max_tags)))
    trigger = trigger.strip()
    single_person = _clearly_single_person(list(filename_tags) + list(character_tags) + list(detail_phrases))
    entries, rejected, flags, seen = [], [], [], {_key(trigger)}
    # Visually confirmed filename labels have placement/dedup priority, never
    # factual priority. All following conflict rules still see every source.
    for source, values in (("filename", filename_tags), ("character", character_tags), ("detail", detail_phrases)):
        for value in values:
            if not isinstance(value, str) or len(value) > 512 or any(ord(char) < 32 for char in value):
                raise ValueError("caption clauses must be bounded clean strings")
            text = " ".join(value.strip().split())
            key = _key(text)
            if not key:
                continue
            if key in seen:
                rejected.append({"text": text, "source": source, "reason": "duplicate"})
                continue
            seen.add(key)
            canonical = _canonical_short(_canonical_single_feature(text) if single_person else text)
            canonical_key = _key(canonical)
            if canonical_key != key and canonical_key in seen:
                rejected.append({"text": text, "source": source, "reason": "duplicate"})
                continue
            seen.add(canonical_key)
            group = _group(canonical)
            entries.append({"text": canonical, "source": source, "group": group,
                            "is_core": _core_clause(canonical, group),
                            "scope": _scope(canonical), "features": _features(canonical),
                            "counts": _counts(canonical), "index": len(entries)})

    # A detail already affirming a one-person attribute may supply a stable short
    # tag without another model call. The relationship-bearing original remains.
    if single_person:
        for original in list(entries):
            if original["source"] == "filename" or original["is_core"]:
                continue
            for value in _positive_detail_attributes(original["text"]):
                canonical = _canonical_short(value)
                if _key(canonical) in seen:
                    continue
                seen.add(_key(canonical))
                group = _group(canonical)
                entries.append({"text": canonical, "source": "derived", "group": group,
                                "is_core": True, "scope": None, "features": _features(canonical),
                                "counts": [], "index": len(entries)})

    dropped = set()
    def drop(entry, reason, flag):
        if entry["index"] not in dropped:
            dropped.add(entry["index"])
            rejected.append({"text": entry["text"], "source": entry["source"], "reason": reason})
        if flag and flag not in flags:
            flags.append(flag)

    count_groups = {}
    for entry in entries:
        for group, value, plus in entry["counts"]:
            count_groups.setdefault(group, []).append((entry, value, plus))
    for group, records in count_groups.items():
        lower = max(value for _, value, _ in records)
        upper = min((value for _, value, plus in records if not plus), default=math.inf)
        if lower > upper:
            for entry, _, _ in records:
                drop(entry, "count_conflict", "人物数量标签冲突")
    female = max((value for _, value, _ in count_groups.get("female", [])), default=0)
    male = max((value for _, value, _ in count_groups.get("male", [])), default=0)
    total_records = count_groups.get("total", [])
    if total_records and female + male > min((value for _, value, plus in total_records if not plus), default=math.inf):
        for records in count_groups.values():
            for entry, _, _ in records:
                drop(entry, "total_count_conflict", "人物总数与分类人数冲突")
    minimum_people = max([female + male] + [value for _, value, _ in total_records] +
                         [_minimum_people_from_clause(entry["text"]) for entry in entries])
    scoped_genders = {entry["scope"] for entry in entries if entry["scope"] in {"female", "male"}}
    if scoped_genders == {"female", "male"}:
        minimum_people = max(minimum_people, 2)
    multiple = minimum_people >= 2
    if multiple:
        for entry in entries:
            if _key(entry["text"]) == "solo":
                drop(entry, "solo_with_multiple_people", "单人与多人标签冲突")
            personal_feature = (bool(entry["features"]) or entry["group"] == "hair_style" or
                                _EYES_HIDDEN.search(_key(entry["text"])) or "heterochromia" in _key(entry["text"]))
            if personal_feature and entry["scope"] is None:
                drop(entry, "unscoped_multiple_people_attribute", "多人特征缺少归属，已省略")

    def effective_scope(entry):
        return entry["scope"] if multiple else "single"

    hidden_scopes = {effective_scope(entry) for entry in entries if entry["index"] not in dropped and _EYES_HIDDEN.search(_key(entry["text"]))}
    for entry in entries:
        if "eye_color" in entry["features"] and effective_scope(entry) in hidden_scopes:
            drop(entry, "eye_color_not_visible", "眼睛不可见，已省略瞳色")

    by_feature = {}
    for entry in entries:
        if entry["index"] in dropped:
            continue
        for feature, values in entry["features"].items():
            by_feature.setdefault((effective_scope(entry), feature), []).append((entry, values))
    for (scope, feature), records in by_feature.items():
        values = set().union(*(value for _, value in records))
        if len(values) < 2:
            continue
        same_scope = [entry for entry in entries if entry["index"] not in dropped and effective_scope(entry) == scope]
        words = " | ".join(_key(entry["text"]) for entry in same_scope)
        exception = (feature == "hair_color" and bool(re.search(r"multicolou?red hair|two[- ]tone hair|split[- ]colou?r hair|gradient hair|hair highlights?\b|hair streaks?\b|hair fading|hair with .{0,24}(?:highlights?|streaks?)\b", words))) or (feature == "eye_color" and "heterochromia" in words)
        # A single explicitly connected dual-color clause is itself evidence of
        # two-tone hair/eyes, rather than two competing flat colors.
        exception = exception or (feature in {"hair_color", "eye_color"} and any(len(value) > 1 for _, value in records))
        if not exception:
            flag = {"hair_color": "发色标签冲突", "eye_color": "瞳色标签冲突", "hair_length": "发长标签冲突"}[feature]
            for entry, _ in records:
                drop(entry, feature + "_conflict", flag)

    def order(entry):
        if entry["source"] == "filename":
            return (0, 0, entry["index"])
        return (1 if entry["is_core"] else 2, _GROUP_ORDER[entry["group"]], entry["index"])
    surviving = sorted((entry for entry in entries if entry["index"] not in dropped), key=order)
    core = [entry for entry in surviving if entry["source"] != "filename" and entry["is_core"]]
    for entry in core[MAX_CHARACTER_TAGS:]:
        drop(entry, "character_budget", "人物特征超过数量限制，已截取")
    surviving = [entry for entry in surviving if entry["index"] not in dropped]
    for entry in surviving[limit:]:
        drop(entry, "caption_budget", "描述超过数量限制，已截取")
    surviving = [entry for entry in surviving if entry["index"] not in dropped]
    final_filename = [entry["text"] for entry in surviving if entry["source"] == "filename"]
    final_core = [entry["text"] for entry in surviving if entry["source"] != "filename" and entry["is_core"]]
    final_details = [entry["text"] for entry in surviving if entry["source"] != "filename" and not entry["is_core"]]
    return {"version": HYBRID_VERSION, "caption": ", ".join([trigger] + [entry["text"] for entry in surviving]),
            "filename_tags": final_filename, "filename_tags_confirmed": list(final_filename),
            "character_tags": final_core, "detail_phrases": final_details,
            "derived_character_tags": [entry["text"] for entry in surviving if entry["source"] == "derived"],
            "attention_flags": flags, "rejected": rejected, "multiple_people": multiple}
