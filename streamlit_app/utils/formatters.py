from __future__ import annotations

import copy
import re
from typing import Any, Dict


DOC_TYPE_LABELS: dict[str, str] = {
    "aadhaar": "Aadhaar Card",
    "pan": "PAN Card",
    "driving_licence": "Driving Licence",
    "passport": "Passport",
    "voter_id": "Voter ID (EPIC)",
    "electricity_bill": "Electricity Bill",
    "marksheet_10": "Class 10 Marksheet",
    "marksheet_12": "Class 12 Marksheet",
    "bank_passbook": "Bank Passbook",
    "unknown": "Unknown",
}


def format_doc_type_label(dt: str | None) -> str:
    if not dt:
        return "Unknown"
    key = str(dt).strip().lower()
    return DOC_TYPE_LABELS.get(key, str(dt).replace("_", " ").title())


def format_gender_display(raw: str | None) -> str:
    if not raw:
        return "—"
    s = str(raw).strip()
    low = s.lower()
    if low in ("m", "male", "पुरुष"):
        return "Male"
    if low in ("f", "female", "महिला"):
        return "Female"
    if low in ("t", "transgender", "trans"):
        return "Transgender"
    return s


def _mask_digits(s: str, keep_last: int = 4) -> str:
    d = re.sub(r"\D", "", s)
    if len(d) <= keep_last:
        return "****"
    return "*" * max(0, len(d) - keep_last) + d[-keep_last:]


def redact_job_dict(job: Dict[str, Any]) -> Dict[str, Any]:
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
