# backend/services/redaction.py
"""Redact sensitive fields from API payloads for logs and Streamlit display."""
from __future__ import annotations

import copy
import re
from typing import Any, Dict


def _mask_digits(s: str, keep_last: int = 4) -> str:
    d = re.sub(r"\D", "", s)
    if len(d) <= keep_last:
        return "****"
    return "*" * max(0, len(d) - keep_last) + d[-keep_last:]


def redact_job_dict(job: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deep copy with id numbers masked in results[].extracted."""
    out = copy.deepcopy(job)
    for r in out.get("results") or []:
        ex = r.get("extracted")
        if not isinstance(ex, dict):
            continue
        nid = ex.get("id_number")
        if nid and isinstance(nid, str) and len(nid) > 4:
            ex["id_number"] = _mask_digits(nid)
        lr = r.get("llm_reasoning")
        if lr:
            r["llm_reasoning"] = "[redacted]"
    return out
