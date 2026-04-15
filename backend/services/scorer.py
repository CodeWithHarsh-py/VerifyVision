# backend/services/scorer.py
import logging
from typing import List, Optional, Dict

from models.schemas import (
    ForensicsFlags, ValidationResult, ExtractedData,
    FraudScore, Verdict, DocType, AdvancedForensicsResult, RiskSignals,
    FieldConfidence,
)
from core.config import settings

log = logging.getLogger("verify.scorer")


def _clamp(v: int, lo=0, hi=100) -> int:
    return max(lo, min(hi, v))


def build_risk_signals(
    validation: ValidationResult,
    forensics: ForensicsFlags,
    adv_forensics: Optional[AdvancedForensicsResult],
    ocr_conf: float,
    multi_doc_mismatch: bool,
    aadhaar_soft_flags: List[str],
    word_count: Optional[int] = None,
) -> RiskSignals:
    hard: List[str] = []
    soft: List[str] = []

    if validation.checksum_valid is False:
        hard.append("HARD: ID checksum failed (Verhoeff)")
    if validation.format_valid is False:
        hard.append(f"HARD: ID format invalid — {validation.format_message}")
    if validation.logical_valid is False:
        hard.append(f"HARD: Logical validation — {validation.logical_message}")

    if forensics.alignment_inconsistent:
        soft.append(
            f"SOFT: Text alignment inconsistency (angle std={forensics.alignment_variance:.2f}°)",
        )
    if forensics.font_inconsistent:
        soft.append("SOFT: Font-size inconsistency in critical text lines")
    if forensics.is_screenshot:
        soft.append("SOFT: Possible screenshot — verify original document")
    if forensics.is_compressed:
        soft.append("SOFT: Heavy compression artifacts")
    if forensics.is_tampered:
        soft.append("SOFT: Low border variance — possible edge tamper")
    if adv_forensics and adv_forensics.is_manipulated:
        soft.append("SOFT: Multiple image manipulation heuristics triggered")
    elif adv_forensics and adv_forensics.clone_overlaps_critical_field:
        soft.append("SOFT: Clone-like regions overlap critical fields")

    weak_words = (
        word_count is not None and word_count < settings.OCR_MIN_WORDS
    )
    if weak_words or ocr_conf < settings.OCR_WEAK_CONF:
        soft.append(
            "SOFT: Poor image or capture — low OCR confidence or very few words; retake recommended",
        )

    if multi_doc_mismatch:
        hard.append("HARD: Cross-document field mismatch")

    for fl in aadhaar_soft_flags:
        if fl.startswith("SOFT:"):
            soft.append(fl)
        else:
            soft.append(fl)

    return RiskSignals(hard=hard, soft=soft)


def _field_conf_penalty_factor(
    field_confidence: Optional[Dict[str, FieldConfidence]],
    ocr_conf: float,
) -> float:
    """Down-weight mismatch penalties when OCR / name confidence is weak (noise vs fraud)."""
    if not field_confidence:
        return 1.0
    name_fc = field_confidence.get("name")
    dob_fc = field_confidence.get("dob")
    t = settings.FIELD_CONFIDENCE_THRESHOLD
    fac = 1.0
    if name_fc and name_fc.confidence < t:
        fac *= 0.55 + 0.45 * max(0.0, name_fc.confidence)
    if dob_fc and dob_fc.confidence < t:
        fac *= 0.65 + 0.35 * max(0.0, dob_fc.confidence)
    if ocr_conf < settings.OCR_WEAK_CONF:
        fac *= 0.75
    return max(0.35, min(1.0, fac))


def compute_fraud_score(
    extracted: ExtractedData,
    forensics: ForensicsFlags,
    validation: ValidationResult,
    ocr_conf: float,
    extra_flags: List[str] = None,
    adv_forensics: Optional[AdvancedForensicsResult] = None,
    multi_doc_penalty: bool = False,
    field_confidence: Optional[Dict[str, FieldConfidence]] = None,
) -> FraudScore:
    extra_flags = extra_flags or []
    score = 0
    reasons: List[str] = []
    breakdown: Dict[str, int] = {}

    def penalize(key: str, pts: int, msg: str):
        nonlocal score
        score += pts
        breakdown[key] = breakdown.get(key, 0) + pts
        reasons.append(msg)

    needs_review = False

    if validation.checksum_valid is False:
        penalize("checksum_fail", settings.FRAUD_CHECKSUM_FAIL, "ID checksum failed — verify authenticity")

    if validation.format_valid is False:
        penalize("format_fail", min(50, settings.FRAUD_CHECKSUM_FAIL // 2),
                 f"ID format issue: {validation.format_message}")

    if validation.logical_valid is False:
        penalize("logical_dob", settings.FRAUD_LOGICAL_DOB,
                 f"Logical validation: {validation.logical_message}")
        needs_review = True

    if extracted.id_masked and extracted.doc_type == DocType.AADHAAR:
        reasons.append(
            f"FLAG: Masked Aadhaar — full number hidden (last4={extracted.id_last4 or 'n/a'})",
        )
        # Do not apply checksum penalty when masked (already N/A)

    if forensics.is_screenshot:
        penalize("screenshot", settings.FRAUD_SCREENSHOT, "Screenshot-like uniformity detected")

    if forensics.is_tampered:
        penalize("edge_tamper", settings.FRAUD_TAMPER, "Possible edge/border tampering")

    if forensics.is_blurry:
        penalize("blur", settings.FRAUD_BLUR, f"Blur signal (score={forensics.blur_score})")

    if forensics.is_compressed:
        penalize("compression", settings.FRAUD_COMPRESSION, "Heavy compression / recompression")

    if forensics.alignment_inconsistent:
        penalize("alignment", settings.FRAUD_ALIGN_INCONSIST,
                 "Inconsistent text alignment — possible paste/edit")
    if forensics.font_inconsistent:
        penalize("font_inconsistent", settings.FRAUD_ALIGN_INCONSIST,
                 "Font inconsistency in critical fields")

    if ocr_conf < 0.50:
        penalize("low_ocr_conf", settings.FRAUD_LOW_CONF,
                 f"Low OCR confidence ({ocr_conf*100:.0f}%)")

    missing = []
    is_marksheet = extracted.doc_type in (DocType.MARKSHEET_10, DocType.MARKSHEET_12)
    is_passbook = extracted.doc_type == DocType.BANK_PASSBOOK
    if not extracted.name:
        missing.append("name")
    if not extracted.dob and not is_marksheet:
        missing.append("DOB")
    if is_marksheet:
        if not (extracted.id_number or extracted.raw_fields.get("roll_number")):
            missing.append("roll number")
    elif is_passbook:
        if not (extracted.raw_fields.get("ifsc") or ""):
            missing.append("IFSC")
        if not (extracted.raw_fields.get("account_holder_name") or extracted.name):
            missing.append("account holder name")
    elif not extracted.id_number and not extracted.id_masked:
        missing.append("ID number")
    if missing:
        penalize("missing_fields", settings.FRAUD_FIELD_MISSING * len(missing),
                 f"Missing fields: {', '.join(missing)}")
        needs_review = True

    if extracted.doc_type == DocType.UNKNOWN:
        penalize("unknown_doc", 20, "Document type not identified")
        needs_review = True

    if adv_forensics and adv_forensics.is_manipulated:
        pts = min(60, adv_forensics.manipulation_score)
        penalize("manipulation_detected", pts, "Image manipulation signals")
        for flag in adv_forensics.manipulation_flags[:3]:
            reasons.append(f"FLAG: {flag}")
    elif adv_forensics and adv_forensics.edit_software:
        penalize("edit_software", 30, f"EXIF/editor hint: {adv_forensics.edit_software}")

    if multi_doc_penalty:
        md_pts = int(
            round(settings.FRAUD_MULTIDOC_MISMATCH * _field_conf_penalty_factor(
                field_confidence, ocr_conf,
            ))
        )
        penalize("multidoc_mismatch", md_pts,
                 "Cross-document mismatch on name/DOB/address")

    for flag in extra_flags:
        if "POSSIBLE_FAKE" in flag:
            penalize("llm_flagged", 30, f"LLM flag: {flag}")
            break

    score = _clamp(score)

    if validation.checksum_valid is False:
        verdict = Verdict.FAKE
    elif needs_review:
        verdict = Verdict.INCONCLUSIVE if score < 45 else Verdict.LIKELY_FAKE
    elif score <= 20:
        verdict = Verdict.REAL
    elif score <= 55:
        verdict = Verdict.LIKELY_FAKE
    else:
        verdict = Verdict.FAKE

    if not reasons:
        reasons.append("No strong risk flags — review optional")

    log.info("Fraud: %s/100 → %s | %s reason(s)", score, verdict, len(reasons))
    return FraudScore(score=score, verdict=verdict, reasons=reasons, breakdown=breakdown)
