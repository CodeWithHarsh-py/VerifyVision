# backend/services/field_confidence.py
from __future__ import annotations
from typing import Dict, Optional

from core.config import settings
from models.schemas import (
    ExtractedData, ValidationResult, FieldConfidence, DocType,
)
from models.schemas import FileResult


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def build_field_confidence(
    extracted: ExtractedData,
    validation: ValidationResult,
    ocr_conf: float,
    file_result: Optional[FileResult],
    extraction_source: str,
) -> Dict[str, FieldConfidence]:
    """Heuristic per-field confidence for API + dashboard."""
    low_blocks_ratio = 0.0
    if file_result and file_result.pages:
        pg = file_result.pages[-1]
        n = len(pg.blocks)
        if n:
            low_blocks_ratio = pg.low_conf_blocks / max(n, 1)

    ocr_quality = _clip01(ocr_conf * (1.0 - 0.35 * low_blocks_ratio))

    out: Dict[str, FieldConfidence] = {}

    # Name
    if extracted.name:
        conf = _clip01(0.55 + 0.35 * ocr_quality)
        status = "ok" if conf >= settings.FIELD_CONFIDENCE_THRESHOLD else "low_confidence"
        out["name"] = FieldConfidence(
            status=status, confidence=conf, reason="Extracted via label/heuristics",
            source=extraction_source, value_normalized=extracted.name,
        )
    else:
        out["name"] = FieldConfidence(
            status="missing", confidence=0.0, reason="Name not found in OCR",
            source=extraction_source,
        )

    # DOB
    if extracted.dob:
        conf = _clip01(0.5 + 0.4 * ocr_quality)
        if validation.logical_valid is False:
            conf = min(conf, 0.35)
            st = "invalid"
            reason = validation.logical_message or "DOB failed logical validation"
        elif validation.logical_valid is True:
            st = "ok" if conf >= settings.FIELD_CONFIDENCE_THRESHOLD else "low_confidence"
            reason = validation.logical_message or "DOB extracted"
        else:
            st = "ambiguous" if conf >= settings.FIELD_CONFIDENCE_THRESHOLD else "low_confidence"
            reason = validation.logical_message or "DOB extracted; logical check inconclusive"
        out["dob"] = FieldConfidence(
            status=st, confidence=conf, reason=reason,
            source=extraction_source, value_normalized=extracted.dob,
        )
    else:
        out["dob"] = FieldConfidence(
            status="missing", confidence=0.0, reason="DOB not found",
            source=extraction_source,
        )

    # ID
    if extracted.id_masked:
        out["id_number"] = FieldConfidence(
            status="ambiguous",
            confidence=_clip01(0.45 + 0.2 * ocr_quality),
            reason="Masked Aadhaar — only last 4 digits visible",
            source=extraction_source,
            value_normalized=f"XXXX XXXX {extracted.id_last4 or '****'}",
        )
    elif extracted.id_number:
        fmt_ok = validation.format_valid
        chk_ok = validation.checksum_valid
        conf = _clip01(0.5 + 0.45 * ocr_quality)
        if fmt_ok is False:
            conf = min(conf, 0.3)
            st = "invalid"
            reason = validation.format_message
        elif chk_ok is False:
            conf = min(conf, 0.25)
            st = "invalid"
            reason = validation.checksum_message
        elif fmt_ok is True and (chk_ok is None or chk_ok is True):
            st = "ok" if conf >= settings.FIELD_CONFIDENCE_THRESHOLD else "low_confidence"
            reason = "ID format/checksum consistent with extracted type"
        else:
            st = "ambiguous"
            reason = validation.format_message or "ID extracted"
        out["id_number"] = FieldConfidence(
            status=st, confidence=conf, reason=reason,
            source=extraction_source, value_normalized=extracted.id_number,
        )
    else:
        out["id_number"] = FieldConfidence(
            status="missing", confidence=0.0,
            reason="ID number not extracted",
            source=extraction_source,
        )

    # Gender
    if extracted.gender:
        out["gender"] = FieldConfidence(
            status="ok", confidence=_clip01(0.55 + 0.3 * ocr_quality),
            reason="Gender extracted", source=extraction_source,
            value_normalized=extracted.gender,
        )
    else:
        out["gender"] = FieldConfidence(
            status="missing", confidence=0.0, reason="Gender not found",
            source=extraction_source,
        )

    # Address
    if extracted.address:
        out["address"] = FieldConfidence(
            status="ok" if ocr_quality >= settings.FIELD_CONFIDENCE_THRESHOLD else "low_confidence",
            confidence=_clip01(0.45 + 0.35 * ocr_quality),
            reason="Address block via keyword/neighbors",
            source=extraction_source,
            value_normalized=extracted.address[:300],
        )
    else:
        out["address"] = FieldConfidence(
            status="missing", confidence=0.0, reason="Address not extracted",
            source=extraction_source,
        )

    return out


def needs_llm_fallback(
    extracted: ExtractedData,
    field_map: Dict[str, FieldConfidence],
    validation: ValidationResult,
    ocr_conf: float,
    word_count: int,
) -> bool:
    """
    LLM only when hybrid mode needs it: unknown doc type, missing critical fields,
    or weak OCR *and* shaky critical-field confidence. Avoid calling LLM solely because
    checksum/format failed (rules cannot be fixed by LLM on the same OCR).
    """
    if settings.EXTRACTION_MODE == "rules_only":
        return False
    if not settings.LLM_FALLBACK_ENABLED:
        return False

    if extracted.doc_type == DocType.UNKNOWN:
        return True

    # Aadhaar "Name" label is often missing; prefer a fast rule-only extraction and
    # only call LLM when holder name is still missing (avoid extra address/id/dob work).
    if extracted.doc_type == DocType.AADHAAR:
        return not (extracted.name and str(extracted.name).strip())

    weak_ocr = ocr_conf < settings.OCR_WEAK_CONF or word_count < settings.OCR_MIN_WORDS

    critical = ("name", "id_number", "dob")
    for k in critical:
        fc = field_map.get(k)
        if not fc or fc.status == "missing":
            return True

    if weak_ocr:
        for k in critical:
            fc = field_map.get(k)
            if fc and fc.confidence < settings.FIELD_CONFIDENCE_THRESHOLD:
                return True

    return False
