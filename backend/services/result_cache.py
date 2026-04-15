# backend/services/result_cache.py
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from core.config import settings


def _cache_root() -> Path:
    d = settings.RESULTS_DIR / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_file_path(cache_key: str) -> Path:
    return _cache_root() / f"{cache_key}.json"


def build_cache_key(sha256_hex: str, lang: str) -> str:
    fast = int(bool(settings.FAST_OCR))
    mode = settings.EXTRACTION_MODE
    llm_enabled = int(bool(settings.LLM_FALLBACK_ENABLED))
    return f"{sha256_hex}_{lang}_{fast}_{mode}_{llm_enabled}"


def get_cached(sha256_hex: str, lang: str) -> Optional[Dict[str, Any]]:
    if not settings.CACHE_ENABLED:
        return None
    p = cache_file_path(build_cache_key(sha256_hex, lang))
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        p.unlink(missing_ok=True)
        return None
    try:
        saved_s = raw.get("saved_at")
        if saved_s:
            saved = datetime.fromisoformat(saved_s)
            if saved.tzinfo is None:
                saved = saved.replace(tzinfo=timezone.utc)
            age = datetime.now(timezone.utc) - saved
            if age > timedelta(days=settings.CACHE_TTL_DAYS):
                p.unlink(missing_ok=True)
                return None
    except (TypeError, ValueError):
        return None
    return raw


def put_cached(sha256_hex: str, lang: str, payload: Dict[str, Any]) -> None:
    if not settings.CACHE_ENABLED:
        return
    payload = {**payload, "saved_at": datetime.now(timezone.utc).isoformat()}
    p = cache_file_path(build_cache_key(sha256_hex, lang))
    p.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")


def clear_all_cache() -> int:
    n = 0
    root = _cache_root()
    for p in root.glob("*.json"):
        try:
            p.unlink()
            n += 1
        except OSError:
            pass
    return n
