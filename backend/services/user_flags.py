# backend/services/user_flags.py
"""Canonical user-facing risk labels (non-technical). Internal signals map here."""
from __future__ import annotations

from typing import Iterable, List, Set

FLAG_DUPLICATE_DOCUMENT = "Duplicate Document"
FLAG_NAME_MISMATCH = "Name Mismatch"
FLAG_DOB_MISMATCH = "DOB Mismatch"
FLAG_LOW_CONFIDENCE = "Low Confidence"
FLAG_POOR_IMAGE_QUALITY = "Poor image quality"
FLAG_POSSIBLE_TAMPERING = "Possible Tampering"
FLAG_UNDER_18 = "Under 18"
FLAG_INCONCLUSIVE = "Inconclusive"
FLAG_MISSING_ROLL_NUMBER = "Missing Roll Number"
FLAG_INVALID_IFSC = "Invalid IFSC"
FLAG_MISSING_ACCOUNT_NAME = "Missing Account Holder Name"


def risk_lines_to_user_flags(hard: Iterable[str], soft: Iterable[str]) -> List[str]:
    """Map internal HARD:/SOFT: lines to canonical user flag strings."""
    seen: Set[str] = set()
    out: List[str] = []

    def add(label: str) -> None:
        if label and label not in seen:
            seen.add(label)
            out.append(label)

    joined_h = " ".join(hard).lower()
    joined_s = " ".join(soft).lower()

    for line in hard:
        sl = line.lower()
        if "name mismatch" in sl:
            add(FLAG_NAME_MISMATCH)
        if "dob mismatch" in sl:
            add(FLAG_DOB_MISMATCH)
        if ("checksum" in sl and ("fail" in sl or "invalid" in sl)) or (
            "verhoeff" in sl and "fail" in sl
        ):
            add(FLAG_INCONCLUSIVE)
        if "format" in sl and ("invalid" in sl or "must be" in sl or "expected" in sl):
            add(FLAG_INCONCLUSIVE)
        if "roll number" in sl and ("missing" in sl or "invalid" in sl):
            add(FLAG_MISSING_ROLL_NUMBER)
        if "ifsc" in sl and ("invalid" in sl or "missing" in sl):
            add(FLAG_INVALID_IFSC)
        if "account holder name" in sl and "missing" in sl:
            add(FLAG_MISSING_ACCOUNT_NAME)

    if "cross-document" in joined_h and "mismatch" in joined_h:
        if "name" in joined_h or "partial match" in joined_h:
            add(FLAG_NAME_MISMATCH)
        if "dob" in joined_h:
            add(FLAG_DOB_MISMATCH)
        if "name" not in joined_h and "dob" not in joined_h:
            add(FLAG_NAME_MISMATCH)

    for line in soft:
        sl = line.lower()
        if "manipulation" in sl or "tamper" in sl or "alignment inconsistency" in sl:
            add(FLAG_POSSIBLE_TAMPERING)
        if "poor image or capture" in sl or "poor capture" in sl:
            add(FLAG_POOR_IMAGE_QUALITY)
        elif "low ocr confidence" in sl:
            add(FLAG_LOW_CONFIDENCE)

    if "under 18" in joined_s or "implies under 18" in joined_s:
        add(FLAG_UNDER_18)
    if "very young age" in joined_s:
        add(FLAG_UNDER_18)

    return out


def merge_user_flags(*flag_lists: Iterable[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for fl in flag_lists:
        for f in fl:
            if f not in seen:
                seen.add(f)
                out.append(f)
    return out
