# backend/services/match_quality.py
"""
Job-level match tier (High / Medium / Low) from same-person score and user-facing flags.

Rules (documented):
- Inconclusive or strong mismatch/tampering caps tier.
- High: score >= 78, no hard mismatch flags, not inconclusive.
- Medium: score >= 52 or only soft warnings.
- Low: otherwise.
"""
from __future__ import annotations

from typing import List

from services.user_flags import (
    FLAG_DOB_MISMATCH,
    FLAG_INCONCLUSIVE,
    FLAG_LOW_CONFIDENCE,
    FLAG_NAME_MISMATCH,
    FLAG_POSSIBLE_TAMPERING,
)

HIGH_SCORE = 78.0
MEDIUM_SCORE = 52.0


def compute_match_quality(
    same_person_score: float | None,
    user_flags: List[str],
    job_has_fatal_error: bool = False,
    single_doc_mode: bool = False,
) -> tuple[str, str]:
    """
    Returns (tier_one_of High|Medium|Low, short reason code for debugging).
    """
    if job_has_fatal_error:
        return "Low", "job_error"

    flags_l = {f.strip() for f in user_flags}

    if FLAG_INCONCLUSIVE in flags_l:
        return "Low", "inconclusive"

    if single_doc_mode:
        if flags_l & {FLAG_NAME_MISMATCH, FLAG_DOB_MISMATCH, FLAG_POSSIBLE_TAMPERING}:
            return "Low", "single_doc_flags"
        if FLAG_LOW_CONFIDENCE in flags_l:
            return "Medium", "single_doc_low_conf"
        return "High", "single_doc_clean"

    demote = bool(
        flags_l & {FLAG_NAME_MISMATCH, FLAG_DOB_MISMATCH, FLAG_POSSIBLE_TAMPERING}
    )

    score = same_person_score if same_person_score is not None else 0.0

    if demote:
        if score >= HIGH_SCORE and FLAG_POSSIBLE_TAMPERING in flags_l:
            return "Medium", "tampering_caps_high"
        if FLAG_NAME_MISMATCH in flags_l or FLAG_DOB_MISMATCH in flags_l:
            return "Low" if score < MEDIUM_SCORE else "Medium", "field_mismatch"

    if score >= HIGH_SCORE and not demote:
        return "High", "score_and_flags"
    if score >= MEDIUM_SCORE:
        return "Medium", "score_mid"
    return "Low", "score_low"
