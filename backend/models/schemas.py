# backend/models/schemas.py
from __future__ import annotations
from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


# ── Enums ─────────────────────────────────────────────────────────────────────
class JobStatus(str, Enum):
    PENDING    = "pending"
    PROCESSING = "processing"
    DONE       = "done"
    ERROR      = "error"


class OCRLang(str, Enum):
    EN = "en"
    HI = "hi"
    CH = "ch"


class DocType(str, Enum):
    AADHAAR          = "aadhaar"
    PAN              = "pan"
    DRIVING_LICENCE  = "driving_licence"
    ELECTRICITY_BILL = "electricity_bill"
    MARKSHEET_10     = "marksheet_10"
    MARKSHEET_12     = "marksheet_12"
    BANK_PASSBOOK    = "bank_passbook"
    PASSPORT         = "passport"
    VOTER_ID         = "voter_id"
    UNKNOWN          = "unknown"


class Verdict(str, Enum):
    REAL           = "real"
    LIKELY_FAKE    = "likely_fake"
    FAKE           = "fake"
    INCONCLUSIVE   = "inconclusive"


# ── Field-level reporting ─────────────────────────────────────────────────────
class FieldConfidence(BaseModel):
    """Per-field extraction / validation signal for API + dashboard."""
    status:      str   = "unknown"   # ok | missing | low_confidence | invalid | ambiguous
    confidence:  float = 0.0         # 0..1
    reason:      str   = ""
    source:      str   = "rules"     # rules | llm | merged
    value_normalized: Optional[str] = None


class StepTimingsMs(BaseModel):
    blur_ms:        int = 0
    ocr_ms:         int = 0
    extract_ms:     int = 0
    forensics_ms:   int = 0
    validate_ms:    int = 0
    score_ms:       int = 0


class RiskSignals(BaseModel):
    """Classified fraud / quality signals (flag-only semantics for reviewers)."""
    hard: List[str] = Field(default_factory=list)
    soft: List[str] = Field(default_factory=list)


# ── OCR core models ─────────────────────────────────────────────────────────────
class TextBlock(BaseModel):
    text:       str
    x:          float
    y:          float
    w:          float
    h:          float
    confidence: float
    page:       int = 0

    @property
    def is_low_confidence(self) -> bool:
        from core.config import settings
        return self.confidence < settings.OCR_CONF_THRESHOLD


class PageResult(BaseModel):
    page_num:        int
    text:            str  # best-variant, layout-cleaned
    text_raw:        str             = ""  # raw-first variant, simple join
    sections:        List[str]       = Field(default_factory=list)
    blocks:          List[TextBlock] = Field(default_factory=list)
    confidence:      float           = 0.0
    best_mode:       str             = ""
    low_conf_blocks: int             = 0


class FileResult(BaseModel):
    filename:       str
    file_type:      str
    page_count:     int              = 1
    pages:          List[PageResult] = Field(default_factory=list)
    full_text:      str              = ""
    full_text_raw:  str              = ""
    avg_confidence: float            = 0.0
    sections:       List[str]        = Field(default_factory=list)
    errors:         List[str]        = Field(default_factory=list)
    processing_ms:  int              = 0


# ── Verification models ───────────────────────────────────────────────────────
class ExtractedData(BaseModel):
    doc_type:   DocType         = DocType.UNKNOWN
    name:       Optional[str]   = None
    dob:        Optional[str]   = None
    gender:     Optional[str]   = None
    id_number:  Optional[str]   = None
    id_last4:   Optional[str]   = None
    id_masked:  bool            = False
    address:    Optional[str]   = None
    raw_fields: Dict[str, Any]  = Field(default_factory=dict)


class ForensicsFlags(BaseModel):
    is_blurry:              bool  = False
    is_screenshot:          bool  = False
    is_tampered:            bool  = False
    is_compressed:          bool  = False
    alignment_inconsistent: bool  = False
    font_inconsistent:      bool  = False
    blur_score:             float = 0.0
    uniformity:             float = 0.0
    edge_variance:          float = 0.0
    dct_noise:              float = 0.0
    alignment_variance:     float = 0.0  # angle std dev of OCR boxes (deg)


class AdvancedForensicsResult(BaseModel):
    ela_suspicious:     bool      = False
    clone_suspicious:   bool      = False
    noise_suspicious:   bool      = False
    fft_suspicious:     bool      = False
    exif_suspicious:    bool      = False
    edit_software:      Optional[str]   = None
    manipulation_flags: List[str] = Field(default_factory=list)
    manipulation_score: int       = 0
    is_manipulated:     bool      = False
    clone_overlaps_critical_field: bool = False


class ValidationResult(BaseModel):
    doc_type:         DocType = DocType.UNKNOWN
    checksum_valid:   Optional[bool] = None
    format_valid:     Optional[bool] = None
    checksum_message: str = ""
    format_message:   str = ""
    logical_valid:    Optional[bool] = None
    logical_message:  str = ""
    structure_notes:  List[str] = Field(default_factory=list)
    algorithm_applied: bool = False
    algorithm_result: str = "N/A"  # PASS | FAIL | SKIPPED | N/A


class FraudScore(BaseModel):
    score:       int            = 0
    verdict:     Verdict        = Verdict.INCONCLUSIVE
    reasons:     List[str]      = Field(default_factory=list)
    breakdown:   Dict[str, int] = Field(default_factory=dict)
    flag_only_summary: str = (
        "Scores and verdicts are risk indicators for reviewer review; "
        "they are not an accept/reject decision."
    )


class MultiDocMatch(BaseModel):
    name_match:    Optional[float] = None
    dob_match:     Optional[bool]  = None
    is_consistent: bool            = True
    mismatches:    List[str]       = Field(default_factory=list)
    comparison:    Dict[str, Any]  = Field(default_factory=dict)
    confidence:    float           = 0.0
    verdict_label: str             = "UNKNOWN"
    has_masked_id: bool            = False
    address_similarity: Optional[float] = None
    pairwise_notes:  List[str]      = Field(default_factory=list)
    # 0–100 weighted cross-document agreement (name/DOB/gender/address); see vector_match docstring.
    same_person_score: Optional[float] = None


class VerificationResult(BaseModel):
    filename:          str
    doc_type:          DocType            = DocType.UNKNOWN
    extracted:         ExtractedData      = Field(default_factory=ExtractedData)
    forensics:         ForensicsFlags     = Field(default_factory=ForensicsFlags)
    validation:        ValidationResult   = Field(default_factory=ValidationResult)
    fraud:             FraudScore         = Field(default_factory=FraudScore)
    ocr_confidence:    float              = 0.0
    processing_ms:     int                = 0
    errors:            List[str]          = Field(default_factory=list)
    blur_rejected:     bool               = False
    blur_score:        float              = 0.0
    llm_reasoning:     str                = ""
    adv_forensics:     Optional[AdvancedForensicsResult] = None
    # False when FAST_FORENSICS, cache skip, validation early-exit, or forensics error — UI can show "Skipped".
    adv_forensics_ran: bool              = False
    field_confidence:  Dict[str, FieldConfidence] = Field(default_factory=dict)
    risk_signals:      RiskSignals        = Field(default_factory=RiskSignals)
    needs_review:      bool               = False
    extraction_source: str                = "rules"
    step_timings_ms:   StepTimingsMs      = Field(default_factory=StepTimingsMs)
    aadhaar_pattern_flags: List[str]      = Field(default_factory=list)
    duplicate_of_index:   Optional[int]   = None
    user_flags:           List[str]       = Field(default_factory=list)
    file_read_error:      Optional[str]  = None


# ── API job wrapper ───────────────────────────────────────────────────────────
class VerifyJob(BaseModel):
    job_id:              str
    status:              JobStatus              = JobStatus.PENDING
    results:             List[VerificationResult] = Field(default_factory=list)
    multi_doc:           Optional[MultiDocMatch]  = None
    logs:                List[Dict[str, str]]     = Field(default_factory=list)
    created_at:            str                      = ""
    completed_at:        str                      = ""
    error:                 Optional[str]            = None
    schema_version:      str                      = "1.0"
    engine_version:      str                      = ""
    client_request_id:   Optional[str]            = None
    # Job-level UX (plain language)
    same_person_score:   Optional[float]        = None
    match_quality:       str                    = ""   # High | Medium | Low
    user_summary:        str                    = ""
    user_flags:          List[str]              = Field(default_factory=list)


class LogEntry(BaseModel):
    level:   str
    message: str
    ts:      str = ""
