"""Versioned local visual-review profiles shared by the UI and GPU worker."""

FAST_ENGINE_VERSION = "2026-11-25-blind-source-audit-guard-v3"
REVIEW_ENGINE_VERSION = "2026-11-25-blind-hybrid-source-audit-guard-v3-wd35f23693"
REVIEW_QUALITIES = ("fast", "detailed")

_PROFILES = {
    "fast": {"max_pixels": 512 * 512, "thumbnail_edge": 1024,
             "max_new_tokens": 384, "max_tags": 40, "batch_size": 32},
    "detailed": {"max_pixels": 1024 * 1024, "thumbnail_edge": 2048,
                 "max_new_tokens": 768, "max_tags": 60, "batch_size": 4},
}


def get_review_profile(quality="fast"):
    """Return an independent profile; unknown qualities are never silently downgraded."""
    if not isinstance(quality, str) or quality not in REVIEW_QUALITIES:
        raise ValueError("描述精度请选择快速或精细。")
    version = REVIEW_ENGINE_VERSION if quality == "detailed" else FAST_ENGINE_VERSION
    return {"quality": quality, "engine_id": version + ":" + quality,
            **_PROFILES[quality]}
