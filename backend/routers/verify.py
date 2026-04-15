# backend/routers/verify.py
import asyncio
import io
import re
import uuid
import time
import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Callable

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Header
from PIL import Image
from pydantic import BaseModel, Field

from core.config import settings
from models.schemas import (
    VerifyJob, VerificationResult, JobStatus,
    ExtractedData, ForensicsFlags, ValidationResult,
    FraudScore, DocType, AdvancedForensicsResult,
    StepTimingsMs, Verdict,
)
from services.blur_gate import check_blur
from services.ocr_engine import ocr_file, pdf_to_images
from services.llm_extractor import extract_with_llm, check_ollama, DEFAULT_MODEL
from services.forensics import run_forensics
from services.advanced_forensics import run_advanced_forensics, detect_font_inconsistency
from services.doc_validator import run_validation, validate_aadhaar
from services.scorer import compute_fraud_score, build_risk_signals
from services.vector_match import semantic_compare
from services.extractor import (
    extract_fields,
    merge_missing_from_raw_transcript,
    detect_doc_type,
    extract_pan_number,
    extract_aadhaar_number,
)
from services.field_confidence import build_field_confidence, needs_llm_fallback
from services.alignment_signal import alignment_metrics
from services import job_store
from services.image_fingerprint import sha256_bytes
from services import result_cache as result_cache_svc
from services import user_flags as user_flags_svc
from services.match_quality import compute_match_quality
from services import ux_messages as ux_messages_svc

log = logging.getLogger("verify.router")
router = APIRouter(prefix="/api/verify", tags=["verify"])
_jobs: Dict[str, VerifyJob] = {}


class PrecheckFileResult(BaseModel):
    filename: str
    precheck_ok: bool = False
    doc_type_guess: DocType = DocType.UNKNOWN
    reason: str = ""
    id_signals: Dict[str, str] = Field(default_factory=dict)


class PrecheckResponse(BaseModel):
    all_ok: bool
    at_least_one_ok: bool = False
    ui_block_reasons: List[str] = Field(default_factory=list)
    results: List[PrecheckFileResult] = Field(default_factory=list)


def _emit(job: VerifyJob, msg: str, level: str = "info"):
    job.logs.append({"level": level, "message": msg,
                     "ts": datetime.now().strftime("%H:%M:%S")})


def _build_adv_forensics(raw: dict) -> AdvancedForensicsResult:
    return AdvancedForensicsResult(
        ela_suspicious=raw.get("ela", {}).get("is_suspicious", False),
        clone_suspicious=raw.get("clone", {}).get("is_suspicious", False),
        noise_suspicious=raw.get("noise", {}).get("is_suspicious", False),
        fft_suspicious=raw.get("fft", {}).get("is_suspicious", False),
        exif_suspicious=raw.get("exif", {}).get("is_suspicious", False),
        edit_software=raw.get("exif", {}).get("edit_software", None),
        manipulation_flags=raw.get("manipulation_flags", []),
        manipulation_score=raw.get("manipulation_score", 0),
        is_manipulated=raw.get("is_manipulated", False),
        clone_overlaps_critical_field=raw.get("clone_overlaps_critical_field", False),
    )


def _aadhaar_soft_from_validation(val: ValidationResult) -> List[str]:
    out: List[str] = []
    for n in val.structure_notes:
        if "SOFT:" in n or "repetitive" in n.lower() or "sequential" in n.lower():
            out.append(n)
    return out


def _llm_gap_fields(extracted: ExtractedData) -> set[str]:
    """Logical fields still missing after rule extraction; LLM request is scoped to these."""
    g: set[str] = set()
    # Aadhaar name extraction: the common failure mode is missing holder name
    # when "Name:" label is absent. Keep the LLM payload minimal and fast.
    if extracted.doc_type == DocType.AADHAAR:
        if not (extracted.name and str(extracted.name).strip()):
            return {"name"}
        return set()

    if extracted.doc_type == DocType.UNKNOWN:
        g.add("doc_type")
    if not (extracted.name and str(extracted.name).strip()):
        g.add("name")
    if not (extracted.dob and str(extracted.dob).strip()):
        g.add("dob")
    if not (extracted.gender and str(extracted.gender).strip()):
        g.add("gender")
    adr = extracted.address or (extracted.raw_fields or {}).get("address")
    if not adr:
        g.add("address")
    if not (extracted.raw_fields or {}).get("father_name"):
        g.add("father_name")
    if not extracted.id_number and not extracted.id_masked:
        g.add("id")
    return g


def _merge_llm_into_extracted(
    base: ExtractedData,
    llm_ex: ExtractedData,
    ocr_text: str,
) -> ExtractedData:
    """Prefer rule-based ID/checksum-friendly fields; fill gaps from LLM."""
    name = base.name or llm_ex.name
    dob = base.dob or llm_ex.dob
    gender = base.gender or llm_ex.gender
    address = base.address or getattr(llm_ex, "address", None) or llm_ex.raw_fields.get("address")

    doc_type = base.doc_type if base.doc_type != DocType.UNKNOWN else llm_ex.doc_type

    id_number = base.id_number or llm_ex.id_number
    id_last4 = base.id_last4 or llm_ex.id_last4
    id_masked = base.id_masked or llm_ex.id_masked

    raw = dict(base.raw_fields)
    for k, v in llm_ex.raw_fields.items():
        raw.setdefault(k, v)
    if name:
        raw["name"] = name
    if dob:
        raw["dob"] = dob
    if gender:
        raw["gender"] = gender
    if address:
        raw["address"] = address
    if id_masked:
        raw["id_last4"] = id_last4 or ""
    elif id_number:
        raw["id_number"] = id_number

    return ExtractedData(
        doc_type=doc_type,
        name=name,
        dob=dob,
        gender=gender,
        id_number=id_number,
        id_last4=id_last4,
        id_masked=id_masked,
        address=address,
        raw_fields=raw,
    )


ALLOWED_UPLOAD_EXT = {".jpg", ".jpeg", ".png", ".webp", ".pdf"}

_STRICT_ID_TYPES = frozenset({
    DocType.AADHAAR, DocType.PAN, DocType.DRIVING_LICENCE,
    DocType.PASSPORT, DocType.VOTER_ID,
})
_SECONDARY_DOC_TYPES = frozenset({DocType.MARKSHEET_10, DocType.MARKSHEET_12, DocType.BANK_PASSBOOK})


def _dbg_log(location: str, message: str, data: Dict, hypothesis_id: str, run_id: str = "pre-fix") -> None:
    log_path = Path(__file__).resolve().parents[2] / "debug-d67cb8.log"
    payload = {
        "sessionId": "d67cb8",
        "runId": run_id,
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data,
        "timestamp": int(time.time() * 1000),
    }
    try:
        with open(log_path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(payload, ensure_ascii=True) + "\n")
    except Exception:
        pass


def _should_lighten_forensics(val: ValidationResult, ext: ExtractedData) -> bool:
    """Skip expensive forensics when ID validation already failed hard."""
    if ext.doc_type == DocType.UNKNOWN or ext.doc_type == DocType.ELECTRICITY_BILL:
        return False
    if ext.doc_type in _STRICT_ID_TYPES:
        if val.checksum_valid is False:
            return True
        if val.format_valid is False:
            return True
    return False


def _invalid_file_stub(filename: str, message: str) -> VerificationResult:
    return VerificationResult(
        filename=filename,
        doc_type=DocType.UNKNOWN,
        extracted=ExtractedData(),
        forensics=ForensicsFlags(),
        validation=ValidationResult(),
        fraud=FraudScore(
            score=0,
            verdict=Verdict.INCONCLUSIVE,
            reasons=[message],
        ),
        ocr_confidence=0.0,
        processing_ms=0,
        errors=[message],
        file_read_error=message,
        needs_review=True,
        step_timings_ms=StepTimingsMs(),
    )


def _process_one_precheck(
    data: bytes,
    filename: str,
    lang: str,
) -> PrecheckFileResult:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXT:
        return PrecheckFileResult(
            filename=filename,
            precheck_ok=False,
            reason="Unsupported file type. Upload images or PDF.",
        )

    dpi_for_ocr = settings.OCR_FAST_DPI if settings.FAST_OCR else settings.OCR_QUALITY_DPI
    pil_images: Optional[List[Image.Image]] = None

    try:
        if ext == ".pdf":
            pil_images = pdf_to_images(data, dpi=dpi_for_ocr)
            if not pil_images:
                return PrecheckFileResult(filename=filename, precheck_ok=False, reason="PDF has no pages")
            pil = pil_images[0].convert("RGB")
            # Precheck: only process first page for speed.
            pil_images = pil_images[:1]
        else:
            pil = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        return PrecheckFileResult(filename=filename, precheck_ok=False, reason=f"Could not open file: {e}")

    blur_res = check_blur(pil)
    if not blur_res.get("accepted", False):
        return PrecheckFileResult(
            filename=filename,
            precheck_ok=False,
            reason=f"Image too blurry (blur score {blur_res.get('score', 0):.0f})",
        )

    try:
        # region agent log
        _dbg_log(
            location="verify.py:_process_one_precheck",
            message="Precheck start",
            data={"filename": filename, "lang": lang, "ext": ext, "bytes_len": len(data)},
            hypothesis_id="H3",
        )
        # endregion
        ocr_res = ocr_file(data, filename, lang, pil_images=pil_images)
        text = (ocr_res.full_text or "").strip()
        if not text:
            return PrecheckFileResult(filename=filename, precheck_ok=False, reason="No readable text found")
    except Exception as e:
        return PrecheckFileResult(filename=filename, precheck_ok=False, reason=f"OCR failed: {e}")

    doc_guess = detect_doc_type(text)
    pan_id = extract_pan_number(text) if doc_guess == DocType.PAN else extract_pan_number(text)
    aad_num, aad_masked, aad_last4 = extract_aadhaar_number(text)

    id_signals: Dict[str, str] = {}
    if doc_guess == DocType.AADHAAR and aad_masked:
        doc_guess = DocType.AADHAAR
        id_signals["aadhaar_masked_last4"] = aad_last4 or ""
    elif doc_guess == DocType.AADHAAR and aad_num:
        doc_guess = DocType.AADHAAR
        id_signals["aadhaar_full_present"] = "true"
    if pan_id and doc_guess == DocType.PAN:
        id_signals["pan_present"] = "true"

    if doc_guess == DocType.AADHAAR:
        ok = bool(aad_num) or bool(aad_masked)
        if not ok:
            return PrecheckFileResult(
                filename=filename,
                precheck_ok=False,
                doc_type_guess=doc_guess,
                reason="Aadhaar VID/id not detected (12-digit or masked last4 missing)",
                id_signals=id_signals,
            )
        return PrecheckFileResult(filename=filename, precheck_ok=True, doc_type_guess=doc_guess, id_signals=id_signals)

    if doc_guess == DocType.PAN:
        ok = bool(pan_id)
        if not ok:
            return PrecheckFileResult(
                filename=filename,
                precheck_ok=False,
                doc_type_guess=doc_guess,
                reason="PAN number not detected (ABCDE1234F missing)",
                id_signals=id_signals,
            )
        return PrecheckFileResult(filename=filename, precheck_ok=True, doc_type_guess=doc_guess, id_signals=id_signals)

    # region agent log
    _dbg_log(
        location="verify.py:secondary_docs_gate",
        message="Secondary docs feature flag check",
        data={
            "doc_guess": str(doc_guess),
            "has_enable_secondary_docs": hasattr(settings, "ENABLE_SECONDARY_DOCS"),
        },
        hypothesis_id="H1",
    )
    # endregion
    # Be resilient to older/partial settings objects during reloads.
    if (not bool(getattr(settings, "ENABLE_SECONDARY_DOCS", False))) and doc_guess in _SECONDARY_DOC_TYPES:
        return PrecheckFileResult(
            filename=filename,
            precheck_ok=False,
            doc_type_guess=doc_guess,
            reason="Marksheet and passbook are disabled in primary verification flow.",
            id_signals=id_signals,
        )

    if doc_guess == DocType.ELECTRICITY_BILL:
        return PrecheckFileResult(
            filename=filename,
            precheck_ok=False,
            doc_type_guess=doc_guess,
            reason="Not supported document type for this verification flow.",
            id_signals=id_signals,
        )

    if doc_guess in (
        DocType.DRIVING_LICENCE,
        DocType.MARKSHEET_10,
        DocType.MARKSHEET_12,
        DocType.BANK_PASSBOOK,
        DocType.PASSPORT,
        DocType.VOTER_ID,
    ):
        return PrecheckFileResult(
            filename=filename,
            precheck_ok=True,
            doc_type_guess=doc_guess,
            id_signals=id_signals,
        )

    return PrecheckFileResult(
        filename=filename,
        precheck_ok=False,
        doc_type_guess=doc_guess,
        reason="Document not supported",
        id_signals=id_signals,
    )


def _finalize_job_metadata(job: VerifyJob) -> None:
    """Populate job-level user_flags, same_person_score, match_quality, user_summary."""
    merged: List[str] = []
    for r in job.results:
        u = user_flags_svc.risk_lines_to_user_flags(r.risk_signals.hard, r.risk_signals.soft)
        notes = " ".join(r.validation.structure_notes).lower()
        if "under 18" in notes or "implies under 18" in notes:
            u = user_flags_svc.merge_user_flags(u, [user_flags_svc.FLAG_UNDER_18])
        if r.duplicate_of_index is not None:
            u = user_flags_svc.merge_user_flags([user_flags_svc.FLAG_DUPLICATE_DOCUMENT], u)
        if r.field_confidence:
            low_crit = any(
                r.field_confidence.get(k)
                and r.field_confidence[k].confidence < settings.FIELD_CONFIDENCE_THRESHOLD
                for k in ("name", "dob", "id_number")
            )
            if low_crit:
                u = user_flags_svc.merge_user_flags(u, [user_flags_svc.FLAG_LOW_CONFIDENCE])
        r.user_flags = user_flags_svc.merge_user_flags([], u)
        merged.extend(r.user_flags)

    single_doc_mode = sum(
        1 for r in job.results
        if not r.blur_rejected and not r.file_read_error
    ) < 2

    inconclusive = False
    if job.multi_doc and job.multi_doc.verdict_label == "INSUFFICIENT_DATA":
        inconclusive = True
        merged = user_flags_svc.merge_user_flags(merged, [user_flags_svc.FLAG_INCONCLUSIVE])
    active = [r for r in job.results if not r.blur_rejected and not r.file_read_error]
    if active and all(
        not r.extracted.name and not r.extracted.dob for r in active
    ):
        inconclusive = True
        merged = user_flags_svc.merge_user_flags(merged, [user_flags_svc.FLAG_INCONCLUSIVE])

    job.user_flags = user_flags_svc.merge_user_flags([], merged)
    if job.multi_doc and job.multi_doc.same_person_score is not None:
        job.same_person_score = job.multi_doc.same_person_score
    else:
        job.same_person_score = None

    tier, _reason = compute_match_quality(
        job.same_person_score,
        job.user_flags,
        job.status == JobStatus.ERROR,
        single_doc_mode=single_doc_mode,
    )
    job.match_quality = tier or "Low"
    job.user_summary = ux_messages_svc.match_summary_for_tier(job.match_quality, inconclusive)


def _process_one(
    data: bytes,
    filename: str,
    lang: str,
    model: str,
    emit: Callable,
    multi_doc_penalty: bool,
) -> VerificationResult:
    t0 = time.time()
    errors: List[str] = []
    timings = StepTimingsMs()
    content_digest = sha256_bytes(data)
    cache_hit = False

    emit(f"▶ {filename}", "info")

    t_blur = time.time()
    pdf_pil_images = None
    dpi_for_ocr = settings.OCR_FAST_DPI if settings.FAST_OCR else settings.OCR_QUALITY_DPI
    try:
        if Path(filename).suffix.lower() == ".pdf":
            pdf_pil_images = pdf_to_images(data, dpi=dpi_for_ocr)
            if not pdf_pil_images:
                raise ValueError("PDF has no pages")
            pil = pdf_pil_images[0].convert("RGB")
        else:
            pil = Image.open(io.BytesIO(data)).convert("RGB")
        blur_res = check_blur(pil)
        emit(f"Blur score: {blur_res['score']:.0f} (min {blur_res['threshold']})", "info")
        if not blur_res["accepted"]:
            emit("REJECTED — image too blurry", "err")
            timings.blur_ms = int((time.time() - t_blur) * 1000)
            return VerificationResult(
                filename=filename,
                doc_type=DocType.UNKNOWN,
                extracted=ExtractedData(),
                forensics=ForensicsFlags(is_blurry=True, blur_score=blur_res["score"]),
                validation=ValidationResult(),
                fraud=FraudScore(
                    score=0,
                    verdict=Verdict.INCONCLUSIVE,
                    reasons=[f"FLAG: Image too blurry — {blur_res['reason']}"],
                ),
                ocr_confidence=0.0,
                processing_ms=int((time.time() - t0) * 1000),
                errors=[blur_res["reason"]],
                blur_rejected=True,
                blur_score=blur_res["score"],
                needs_review=True,
                step_timings_ms=timings,
            )
        emit(f"Blur ✓ (score {blur_res['score']:.0f})", "ok")
    except Exception as e:
        emit(f"Blur check error: {e}", "warn")
        errors.append(str(e))
        try:
            if Path(filename).suffix.lower() == ".pdf":
                pdf_pil_images = pdf_to_images(data, dpi=dpi_for_ocr)
                pil = pdf_pil_images[0].convert("RGB")
            else:
                pil = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:
            pil = Image.new("RGB", (64, 64), color=(255, 255, 255))
        blur_res = {"score": 0.0, "accepted": True, "threshold": settings.BLUR_THRESHOLD, "reason": "fallback"}
    timings.blur_ms = int((time.time() - t_blur) * 1000)

    t_ocr = time.time()
    emit("OCR (tiered preprocessing)...", "info")
    file_result = None
    ocr_text = ""
    ocr_text_raw = ""
    ocr_conf = 0.0
    extraction_source = "rules"
    cached = result_cache_svc.get_cached(content_digest, lang)
    if cached and isinstance(cached.get("extracted"), dict):
        emit("Result cache hit — reusing OCR + extraction snapshot", "ok")
        cache_hit = True
        try:
            extracted = ExtractedData.model_validate(cached["extracted"])
            ocr_text = cached.get("ocr_full_text") or ""
            ocr_text_raw = cached.get("ocr_full_text_raw") or ""
            ocr_conf = float(cached.get("avg_confidence") or 0.0)
            extraction_source = cached.get("extraction_source") or "rules"
        except Exception as e:
            emit(f"Cache entry invalid, running OCR: {e}", "warn")
            cache_hit = False
            extracted = ExtractedData()

    if not cache_hit:
        extracted = ExtractedData()
        try:
            file_result = ocr_file(
                data=data,
                filename=filename,
                lang=lang,
                emit=emit,
                pil_images=pdf_pil_images if Path(filename).suffix.lower() == ".pdf" else None,
            )
            ocr_text = file_result.full_text
            ocr_text_raw = file_result.full_text_raw or ""
            ocr_conf = file_result.avg_confidence
            wc = len(ocr_text.split())
            emit(f"OCR ✓ — {wc} words, conf {ocr_conf*100:.1f}%", "ok")
            if wc < 5:
                emit("Warning: very few words extracted", "warn")
            if not ocr_text.strip():
                errors.append(ux_messages_svc.ERROR_OCR_FAILED)
        except Exception as e:
            errors.append(ux_messages_svc.ERROR_OCR_FAILED)
            emit(f"OCR failed: {e}", "err")

    timings.ocr_ms = int((time.time() - t_ocr) * 1000)

    t_ex = time.time()
    llm_flags: List[str] = []
    reasoning = ""

    if not cache_hit:
        emit("Rule-based extraction...", "info")
        blocks_for_name = (
            (file_result.pages[0].blocks if file_result and file_result.pages else None)
        )
        extracted = extract_fields(ocr_text, blocks=blocks_for_name) if ocr_text.strip() else ExtractedData()
        if file_result and (file_result.full_text_raw or "").strip():
            extracted = merge_missing_from_raw_transcript(
                extracted, file_result.full_text_raw, ocr_text,
            )
        validation_pre = run_validation(extracted)
        fc_pre = build_field_confidence(
            extracted, validation_pre, ocr_conf, file_result, extraction_source,
        )
        want_llm = needs_llm_fallback(
            extracted, fc_pre, validation_pre, ocr_conf, len(ocr_text.split()),
        )
        skip_llm_invalid = _should_lighten_forensics(validation_pre, extracted)
        if (
            want_llm
            and skip_llm_invalid
            and not (
                extracted.doc_type == DocType.AADHAAR
                and not (extracted.name and str(extracted.name).strip())
            )
        ):
            emit(
                "LLM skipped — strict ID validation failed (invalid ID; rules-only remainder)",
                "dim",
            )
        elif want_llm and extracted.doc_type == DocType.AADHAAR and not (extracted.name and str(extracted.name).strip()):
            gaps = _llm_gap_fields(extracted)
            emit(
                f"LLM fallback (hybrid) — gaps: {sorted(gaps) if gaps else 'full pass'}",
                "info",
            )
            try:
                llm_ex, reasoning, llm_flags = extract_with_llm(
                    ocr_text,
                    model=model,
                    gap_fields=gaps if gaps else None,
                )
                extracted = _merge_llm_into_extracted(extracted, llm_ex, ocr_text)
                extraction_source = "merged"
                emit("LLM merge complete", "ok")
            except Exception as e:
                errors.append(f"LLM failed: {e}")
                emit(f"LLM failed: {e}", "err")
        elif want_llm:
            # Keep LLM strictly last-resort for the Aadhaar "missing name" failure mode.
            emit("LLM fallback skipped — only Aadhaar missing-name remediation enabled", "dim")

    did_llm_remediate = False
    if (
        cache_hit
        and extracted.doc_type == DocType.AADHAAR
        and not (extracted.name and str(extracted.name).strip())
        and ocr_text.strip()
        and settings.EXTRACTION_MODE != "rules_only"
        and settings.LLM_FALLBACK_ENABLED
    ):
        emit("Cache hit but Aadhaar name missing — LLM remediation", "info")
        try:
            llm_ex, reasoning, llm_flags = extract_with_llm(
                ocr_text,
                model=model,
                gap_fields={"name"},
            )
            extracted = _merge_llm_into_extracted(extracted, llm_ex, ocr_text)
            extraction_source = "merged"
            did_llm_remediate = True
            emit("LLM remediation complete", "ok")
        except Exception as e:
            errors.append(f"LLM remediation failed: {e}")
            emit(f"LLM remediation failed: {e}", "err")

    timings.extract_ms = int((time.time() - t_ex) * 1000)

    validation_gate = run_validation(extracted)
    lighten = _should_lighten_forensics(validation_gate, extracted)

    aadhaar_pattern_flags: List[str] = []
    if extracted.id_number and extracted.doc_type == DocType.AADHAAR and not extracted.id_masked:
        digits = re.sub(r"\D", "", extracted.id_number)
        if len(digits) == 12:
            _, _, _, _, soft = validate_aadhaar(digits)
            aadhaar_pattern_flags.extend(soft)

    t_fr = time.time()
    forensics = ForensicsFlags()
    adv_forensics = AdvancedForensicsResult()
    adv_forensics_ran = False
    try:
        forensics = run_forensics(pil)
        forensics.is_blurry = False
        forensics.blur_score = float(blur_res.get("score", forensics.blur_score))

        all_blocks: List = []
        if file_result:
            for pg in file_result.pages:
                all_blocks.extend(pg.blocks)
        ang_std, bad_align = alignment_metrics(all_blocks)
        forensics.alignment_variance = ang_std
        forensics.alignment_inconsistent = bad_align
        font_meta = detect_font_inconsistency(all_blocks)
        forensics.font_inconsistent = bool(font_meta.get("font_inconsistent", False))

        # Run advanced forensics only when:
        #  - basic signals suggest manipulation (and FAST_FORENSICS isn't forcing global skip)
        #  - early-exit reasons don't apply
        suspect = (
            forensics.is_tampered
            or forensics.is_compressed
            or forensics.is_screenshot
            or forensics.alignment_inconsistent
            or forensics.font_inconsistent
        )
        should_run_adv = (
            (not lighten)
            and not (cache_hit and settings.CACHE_SKIP_FORENSICS)
            and (not settings.FAST_FORENSICS or suspect)
        )

        if not should_run_adv:
            if lighten:
                emit("Advanced forensics skipped — ID validation failed (early exit)", "dim")
            elif cache_hit and settings.CACHE_SKIP_FORENSICS:
                emit("Advanced forensics skipped (cache hit)", "dim")
            elif settings.FAST_FORENSICS and not suspect:
                emit("Advanced forensics skipped (FAST_FORENSICS + no suspicion signals)", "dim")
            else:
                emit("Advanced forensics skipped", "dim")
            adv_forensics = AdvancedForensicsResult()
        else:
            adv_raw = run_advanced_forensics(pil, data, all_blocks)
            adv_forensics = _build_adv_forensics(adv_raw)
            adv_forensics_ran = True
            if adv_forensics.is_manipulated:
                emit(f"Advanced forensics: {len(adv_forensics.manipulation_flags)} signal(s)", "warn")
    except Exception as e:
        errors.append(f"Forensics failed: {e}")
        emit(f"Forensics failed: {e}", "err")
    timings.forensics_ms = int((time.time() - t_fr) * 1000)

    t_val = time.time()
    validation = validation_gate
    for s in aadhaar_pattern_flags:
        if s not in validation.structure_notes:
            validation.structure_notes.append(s)
    timings.validate_ms = int((time.time() - t_val) * 1000)

    fc = build_field_confidence(extracted, validation, ocr_conf, file_result, extraction_source)
    critical_keys = ("name", "dob", "id_number")
    needs_rev = any(
        fc.get(k) and fc[k].confidence < settings.FIELD_CONFIDENCE_THRESHOLD
        for k in critical_keys
    )
    needs_rev = needs_rev or validation.checksum_valid is False or validation.logical_valid is False

    t_sc = time.time()
    fraud = compute_fraud_score(
        extracted, forensics, validation, ocr_conf,
        extra_flags=llm_flags,
        adv_forensics=adv_forensics,
        multi_doc_penalty=multi_doc_penalty,
        field_confidence=fc,
    )
    timings.score_ms = int((time.time() - t_sc) * 1000)

    risk = build_risk_signals(
        validation, forensics, adv_forensics, ocr_conf,
        multi_doc_mismatch=multi_doc_penalty,
        aadhaar_soft_flags=_aadhaar_soft_from_validation(validation),
        word_count=len(ocr_text.split()),
    )

    if ocr_text.strip() and ((not cache_hit and file_result is not None) or did_llm_remediate):
        try:
            result_cache_svc.put_cached(
                content_digest,
                lang,
                {
                    "ocr_full_text": ocr_text,
                    "ocr_full_text_raw": (file_result.full_text_raw or "")
                    if file_result
                    else ocr_text_raw,
                    "avg_confidence": ocr_conf,
                    "extracted": extracted.model_dump(mode="json"),
                    "extraction_source": extraction_source,
                },
            )
        except Exception as e:
            emit(f"Cache write skipped: {e}", "dim")

    ms = int((time.time() - t0) * 1000)
    emit(f"✓ Done in {ms}ms", "ok")

    return VerificationResult(
        filename=filename,
        doc_type=extracted.doc_type,
        extracted=extracted,
        forensics=forensics,
        validation=validation,
        fraud=fraud,
        ocr_confidence=ocr_conf,
        processing_ms=ms,
        errors=errors,
        llm_reasoning=reasoning,
        blur_rejected=False,
        blur_score=forensics.blur_score,
        adv_forensics=adv_forensics,
        adv_forensics_ran=adv_forensics_ran,
        field_confidence=fc,
        risk_signals=risk,
        needs_review=needs_rev or bool(risk.hard),
        extraction_source=extraction_source,
        step_timings_ms=timings,
        aadhaar_pattern_flags=aadhaar_pattern_flags,
    )


def _check_api_key(x_api_key: Optional[str] = None):
    if not settings.PARTNER_API_KEY:
        return
    if x_api_key != settings.PARTNER_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _run_job_sync(
    job_id: str,
    payloads: List[tuple],  # (data, filename)
    lang: str,
    model: str,
    client_request_id: Optional[str],
):
    job = _jobs.get(job_id)
    if not job:
        return

    def emit(msg: str, level: str = "info"):
        _emit(job, msg, level)

    t_job = time.time()
    try:
        job.client_request_id = client_request_id
        job.schema_version = settings.SCHEMA_VERSION
        job.engine_version = settings.VERSION

        log.info(
            "job_start job_id=%s client_request_id=%s file_count=%d",
            job_id,
            client_request_id or "",
            len(payloads),
        )

        valid_docs: List[ExtractedData] = []
        valid_field_maps: List[dict] = []
        seen_digest_to_result_index: Dict[str, int] = {}

        for i, (data, fname) in enumerate(payloads):
            emit(f"━━ File {i+1}/{len(payloads)}: {fname} ━━", "info")
            ext = Path(fname).suffix.lower()
            if ext not in ALLOWED_UPLOAD_EXT:
                job.results.append(_invalid_file_stub(fname, ux_messages_svc.ERROR_INVALID_FILE))
                emit("Skipped — unsupported file type", "warn")
                continue
            try:
                pre = _process_one_precheck(data, fname, lang)
                if not pre.precheck_ok:
                    job.results.append(_invalid_file_stub(fname, pre.reason or "Document not supported"))
                    emit(f"Skipped — {pre.reason or 'Document not supported'}", "warn")
                    continue
                digest = sha256_bytes(data)
                if digest in seen_digest_to_result_index:
                    src_i = seen_digest_to_result_index[digest]
                    orig = job.results[src_i]
                    dup = orig.model_copy(deep=True)
                    dup.filename = fname
                    dup.duplicate_of_index = src_i
                    dup.errors = list(orig.errors)
                    job.results.append(dup)
                    emit("Duplicate file (same bytes as earlier upload) — reused result", "warn")
                    continue
                res = _process_one(data, fname, lang, model, emit, multi_doc_penalty=False)
                job.results.append(res)
                seen_digest_to_result_index[digest] = len(job.results) - 1
                if not res.blur_rejected and not res.file_read_error:
                    valid_docs.append(res.extracted)
                    valid_field_maps.append(res.field_confidence or {})
            except Exception as e:
                emit(f"File {fname} crashed: {e}", "err")
                log.exception(e)
                job.results.append(
                    _invalid_file_stub(fname, ux_messages_svc.ERROR_INVALID_FILE),
                )

        multi_doc_penalty = False
        if len(valid_docs) >= 2:
            emit("Cross-document validation (all pairs)...", "info")
            try:
                job.multi_doc = semantic_compare(valid_docs, valid_field_maps)
                multi_doc_penalty = not job.multi_doc.is_consistent
                if job.multi_doc.is_consistent:
                    emit(f"Cross-val OK — {job.multi_doc.verdict_label}", "ok")
                else:
                    emit(f"Cross-val — {len(job.multi_doc.mismatches)} issue(s)", "warn")
            except Exception as e:
                emit(f"Cross-val failed: {e}", "err")

        if multi_doc_penalty:
            fixed: List[VerificationResult] = []
            for r in job.results:
                if r.blur_rejected or r.file_read_error:
                    fixed.append(r)
                    continue
                if r.duplicate_of_index is not None:
                    fixed.append(r)
                    continue
                r2 = r.model_copy(deep=True)
                r2.fraud = compute_fraud_score(
                    r2.extracted, r2.forensics, r2.validation,
                    r2.ocr_confidence, adv_forensics=r2.adv_forensics,
                    multi_doc_penalty=True,
                    field_confidence=r2.field_confidence,
                )
                r2.risk_signals = build_risk_signals(
                    r2.validation, r2.forensics, r2.adv_forensics,
                    r2.ocr_confidence, True, r2.aadhaar_pattern_flags,
                    word_count=None,
                )
                r2.needs_review = r2.needs_review or bool(r2.risk_signals.hard)
                fixed.append(r2)
            job.results = fixed

        _finalize_job_metadata(job)

        job.status = JobStatus.DONE
        job.completed_at = datetime.now().isoformat()
        emit(f"All done — {len(job.results)} file(s)", "ok")
        wall_ms = int((time.time() - t_job) * 1000)

        def _tm(attr: str) -> int:
            s = 0
            for r in job.results:
                st = r.step_timings_ms
                if st:
                    s += int(getattr(st, attr, 0) or 0)
            return s

        log.info(
            "job_complete job_id=%s files=%d wall_ms=%d ocr_ms=%d extract_ms=%d forensics_ms=%d",
            job_id,
            len(job.results),
            wall_ms,
            _tm("ocr_ms"),
            _tm("extract_ms"),
            _tm("forensics_ms"),
        )
        job_store.persist_job(job)
    except Exception as e:
        job.status = JobStatus.ERROR
        job.error = str(e)
        log.exception("job_error job_id=%s", job_id)
        job_store.persist_job(job)


@router.post("/precheck", response_model=PrecheckResponse)
async def precheck_documents(
    files: List[UploadFile] = File(...),
    lang: str = Form("en"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    _check_api_key(x_api_key)

    max_b = settings.MAX_UPLOAD_MB * 1024 * 1024
    results: List[PrecheckFileResult] = []

    for upload in files:
        data = await upload.read()
        fname = upload.filename or "file"
        if len(data) > max_b:
            results.append(
                PrecheckFileResult(
                    filename=fname,
                    precheck_ok=False,
                    reason=ux_messages_svc.ERROR_FILE_TOO_LARGE,
                )
            )
            continue
        results.append(_process_one_precheck(data, fname, lang))

    # Gate: allow supported document types; block only files that fail fast precheck.
    at_least_one_ok = any(r.precheck_ok for r in results)
    all_ok = at_least_one_ok
    ui_block_reasons: List[str] = []
    if not all_ok:
        bad = [r for r in results if not r.precheck_ok]
        reasons = "; ".join([f"{b.filename}: {b.reason}" for b in bad[:2] if b.reason])
        ui_block_reasons.append(reasons or "One or more documents failed precheck.")

    return PrecheckResponse(
        all_ok=all_ok,
        at_least_one_ok=at_least_one_ok,
        ui_block_reasons=ui_block_reasons,
        results=results,
    )


@router.post("/process", response_model=VerifyJob)
async def process_documents(
    files: List[UploadFile] = File(...),
    lang: str = Form("en"),
    model: str = Form(DEFAULT_MODEL),
    client_request_id: Optional[str] = Form(None),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    _check_api_key(x_api_key)

    max_b = settings.MAX_UPLOAD_MB * 1024 * 1024
    job_id = str(uuid.uuid4())
    job = VerifyJob(
        job_id=job_id,
        status=JobStatus.PROCESSING,
        created_at=datetime.now().isoformat(),
        schema_version=settings.SCHEMA_VERSION,
        engine_version=settings.VERSION,
        client_request_id=client_request_id,
    )
    _jobs[job_id] = job

    payloads: List[tuple] = []
    for upload in files:
        data = await upload.read()
        if len(data) > max_b:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds {settings.MAX_UPLOAD_MB} MB limit",
            )
        payloads.append((data, upload.filename or "file"))

    await asyncio.to_thread(_run_job_sync, job_id, payloads, lang, model, client_request_id)
    return _jobs[job_id]


@router.get("/ollama-status")
def ollama_status(model: str = DEFAULT_MODEL):
    status = check_ollama(model)
    if not settings.OLLAMA_STATUS_EXPOSE_MODELS:
        status.pop("available", None)
    return status


@router.get("/job/{job_id}", response_model=VerifyJob)
def get_job(job_id: str, x_api_key: Optional[str] = Header(None, alias="X-API-Key")):
    _check_api_key(x_api_key)
    job = _jobs.get(job_id)
    if job:
        return job
    loaded = job_store.load_job(job_id)
    if loaded:
        _jobs[job_id] = loaded
        return loaded
    raise HTTPException(status_code=404, detail="Job not found")


@router.get("/job/{job_id}/export")
def export_job(job_id: str, x_api_key: Optional[str] = Header(None, alias="X-API-Key")):
    from fastapi.responses import JSONResponse
    _check_api_key(x_api_key)
    job = _jobs.get(job_id) or job_store.load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse(
        content=job.model_dump(mode="json"),
        headers={"Content-Disposition": f'attachment; filename="{job_id}.json"'},
    )


@router.get("/jobs")
def list_jobs(x_api_key: Optional[str] = Header(None, alias="X-API-Key")):
    _check_api_key(x_api_key)
    return [{"job_id": j.job_id, "status": j.status,
             "file_count": len(j.results), "created_at": j.created_at}
            for j in reversed(list(_jobs.values()))]


@router.delete("/job/{job_id}")
def delete_job(job_id: str, x_api_key: Optional[str] = Header(None, alias="X-API-Key")):
    _check_api_key(x_api_key)
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    del _jobs[job_id]
    return {"deleted": job_id}


@router.post("/cache/clear")
def clear_result_cache(x_api_key: Optional[str] = Header(None, alias="X-API-Key")):
    _check_api_key(x_api_key)
    n = result_cache_svc.clear_all_cache()
    return {"cleared_files": n}
