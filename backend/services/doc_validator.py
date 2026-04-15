# backend/services/doc_validator.py
# Aadhaar (Verhoeff), PAN, DL, Passport, Voter ID, Electricity bill

import re
import logging
from datetime import date
from typing import Optional
from models.schemas import ValidationResult, DocType, ExtractedData
from core.config import settings

log = logging.getLogger("verify.validator")


_D = [
    [0,1,2,3,4,5,6,7,8,9],[1,2,3,4,0,6,7,8,9,5],[2,3,4,0,1,7,8,9,5,6],
    [3,4,0,1,2,8,9,5,6,7],[4,0,1,2,3,9,5,6,7,8],[5,9,8,7,6,0,4,3,2,1],
    [6,5,9,8,7,1,0,4,3,2],[7,6,5,9,8,2,1,0,4,3],[8,7,6,5,9,3,2,1,0,4],
    [9,8,7,6,5,4,3,2,1,0],
]
_P = [
    [0,1,2,3,4,5,6,7,8,9],[1,5,7,6,2,8,3,0,9,4],[5,8,0,3,7,9,6,1,4,2],
    [8,9,1,6,0,4,3,5,2,7],[9,4,5,3,1,2,6,8,7,0],[4,2,8,6,5,7,3,9,0,1],
    [2,7,9,3,8,0,6,4,1,5],[7,0,4,6,9,1,3,2,5,8],
]


def _verhoeff(num: str) -> bool:
    c = 0
    for i, d in enumerate(reversed(num)):
        c = _D[c][_P[i % 8][int(d)]]
    return c == 0


def aadhaar_pattern_soft_flags(digits: str) -> list[str]:
    """Non-mathematical suspicion flags (soft signals only)."""
    flags: list[str] = []
    if len(digits) != 12:
        return flags
    if len(set(digits)) <= 2:
        flags.append("SOFT: Aadhaar digits are highly repetitive — verify authenticity")
    # simple ascending run (e.g. 123456789012)
    diffs = [int(digits[i + 1]) - int(digits[i]) for i in range(11)]
    if all(d == 1 for d in diffs):
        flags.append("SOFT: Aadhaar digits are perfectly sequential — likely test/OCR artifact")
    return flags


def validate_aadhaar(id_number: str) -> tuple[bool, bool, str, str, list[str]]:
    digits = re.sub(r"\D", "", id_number)
    soft = aadhaar_pattern_soft_flags(digits)
    if len(digits) != 12:
        return False, False, f"Must be 12 digits, got {len(digits)}", "Skipped", soft
    if digits[0] in ("0", "1"):
        return False, False, "First digit must be 2–9 per UIDAI rules", "Skipped", soft
    fmt_msg = "12-digit format valid ✓"
    chk = _verhoeff(digits)
    chk_msg = "Verhoeff checksum passed ✓" if chk else "Verhoeff checksum FAILED — number invalid"
    return True, chk, fmt_msg, chk_msg, soft


_PAN_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
_PAN_ENTITY = {"P":"Individual","C":"Company","H":"HUF","F":"Firm","A":"AOP",
               "T":"Trust","B":"BOI","L":"Local Authority","G":"Government"}


def validate_pan(id_number: str) -> tuple[bool, str]:
    pan = re.sub(r"\s", "", id_number.upper().strip())
    if len(pan) != 10:
        return False, f"PAN must be 10 chars, got {len(pan)}"
    if not _PAN_RE.match(pan):
        return False, f"Format invalid — expected ABCDE1234F, got {pan}"
    ent = pan[3]
    if settings.STRICT_PAN_FOURTH_P and ent != "P":
        return False, f"PAN 4th character is '{ent}' ({_PAN_ENTITY.get(ent, 'Unknown')}) — expected 'P' for individual in strict mode"
    entity = _PAN_ENTITY.get(ent, "Unknown")
    return True, f"PAN format valid ✓ — entity type: {entity}"


_DL_PATTERNS = [
    re.compile(r"^([A-Z]{2})\-?(\d{2}|\d{4})\-?(\d{7,11})$"),
    re.compile(r"^([A-Z]{2})(\d{13})$"),
]
_STATE_CODES = {
    "AP","AR","AS","BR","CG","GA","GJ","HR","HP","JH","KA","KL",
    "MP","MH","MN","ML","MZ","NL","OD","PB","RJ","SK","TN","TS",
    "TR","UP","UK","WB","AN","CH","DN","DD","DL","JK","LA","LD","PY",
}


def validate_driving_licence(id_number: str) -> tuple[bool, str]:
    id_clean = re.sub(r"[\s\-]", "", id_number.upper())
    for pat in _DL_PATTERNS:
        m = pat.match(id_clean)
        if m:
            state = m.group(1)
            if state in _STATE_CODES:
                return True, f"DL format valid ✓ — issued in {state}"
            return False, f"Unknown state code '{state}' — format invalid"
    return False, "DL format invalid — expected MH-YYYY-XXXXXXX style"


# Indian passport (common machine-readable / newer: 1 letter + 7 digits)
_PASSPORT_RE = re.compile(r"^[A-Z]\d{7}$")


def validate_passport(id_number: str) -> tuple[bool, str]:
    p = re.sub(r"\s", "", id_number.upper().strip())
    if len(p) != 8:
        return False, f"Passport number must be 8 chars (A + 7 digits), got {len(p)}"
    if not _PASSPORT_RE.match(p):
        return False, f"Passport format invalid — expected A1234567 style, got {p}"
    return True, "Passport format valid ✓"


# EPIC voter ID (typical: 3 letters + 7 digits)
_VOTER_RE = re.compile(r"^[A-Z]{3}\d{7}$")


def validate_voter_id(id_number: str) -> tuple[bool, str]:
    v = re.sub(r"\s", "", id_number.upper().strip())
    if len(v) != 10:
        return False, f"Voter ID (EPIC) must be 10 chars, got {len(v)}"
    if not _VOTER_RE.match(v):
        return False, f"EPIC format invalid — expected ABC1234567 style, got {v}"
    return True, "Voter ID (EPIC) format valid ✓"


def validate_electricity_bill(extracted: ExtractedData) -> tuple[bool, str]:
    has_consumer_no = bool(extracted.id_number)
    has_name = bool(extracted.name)
    has_addr = bool(extracted.address or extracted.raw_fields.get("address"))
    issues = []
    if not has_consumer_no:
        issues.append("consumer number missing")
    if not has_name:
        issues.append("name missing")
    if not has_addr:
        issues.append("address missing")
    if issues:
        return False, f"Bill validation issues: {', '.join(issues)}"
    return True, "Electricity bill fields present ✓ (no checksum for bills)"


def validate_marksheet(extracted: ExtractedData) -> tuple[bool, str]:
    roll = (extracted.id_number or extracted.raw_fields.get("roll_number") or "").upper().strip()
    roll = re.sub(r"[\s\-]+", "", roll)
    year = str(extracted.raw_fields.get("year_of_passing") or "").strip()
    school = str(extracted.raw_fields.get("school_name") or "").strip()
    issues: list[str] = []
    if not re.fullmatch(r"[A-Z0-9]{5,15}", roll):
        issues.append("roll number invalid/missing")
    if year:
        try:
            y = int(year)
            if y < 1950 or y > (date.today().year + 1):
                issues.append("year of passing out of range")
        except ValueError:
            issues.append("year of passing invalid")
    else:
        issues.append("year of passing missing")
    if not school:
        issues.append("school name missing")
    if issues:
        return False, f"Marksheet validation issues: {', '.join(issues)}"
    return True, "Marksheet fields valid ✓"


def validate_bank_passbook(extracted: ExtractedData) -> tuple[bool, str]:
    ifsc = (extracted.raw_fields.get("ifsc") or "").upper().strip()
    name = (extracted.raw_fields.get("account_holder_name") or extracted.name or "").strip()
    masked = (extracted.raw_fields.get("account_number_masked") or "")
    bank_name = (extracted.raw_fields.get("bank_name") or "").lower().strip()
    issues: list[str] = []
    if ifsc and not re.fullmatch(r"^[A-Z]{4}0[A-Z0-9]{6}$", ifsc):
        issues.append("IFSC format invalid")
    if not ifsc:
        issues.append("IFSC missing")
    if not name:
        issues.append("account holder name missing")
    if masked:
        digits = re.sub(r"[^0-9X]", "", masked)
        if len(digits) < 9 or len(digits) > 18:
            issues.append("account number format invalid")
    else:
        issues.append("account number missing")

    if ifsc and bank_name:
        pref = ifsc[:4]
        bank_pref = {
            "state bank": "SBIN",
            "hdfc": "HDFC",
            "icici": "ICIC",
            "axis": "UTIB",
            "punjab national": "PUNB",
            "canara": "CNRB",
            "bank of baroda": "BARB",
            "union bank": "UBIN",
            "kotak": "KKBK",
            "indusind": "INDB",
            "yes bank": "YESB",
            "idfc": "IDFB",
            "federal": "FDRL",
        }
        for k, p in bank_pref.items():
            if k in bank_name and pref != p:
                issues.append("IFSC prefix does not match detected bank name")
                break
    if issues:
        return False, f"Passbook validation issues: {', '.join(issues)}"
    return True, "Passbook fields valid ✓"


def _parse_dob_parts(dob: str) -> tuple[Optional[int], Optional[int], Optional[int]]:
    """Return (day, month, year) for common OCR date strings."""
    s = dob.strip()
    m = re.match(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})$", s)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    m = re.match(r"^(\d{4})[/.-](\d{1,2})[/.-](\d{1,2})$", s)
    if m:
        return int(m.group(3)), int(m.group(2)), int(m.group(1))
    m = re.match(r"^(\d{4})$", s)
    if m:
        return None, None, int(m.group(1))
    return None, None, None


def validate_logical_dob(
    dob: Optional[str],
    doc_type: DocType = DocType.UNKNOWN,
) -> tuple[Optional[bool], str, list[str]]:
    """
    Structure/logical checks on DOB (not format regex).
    Returns (logical_valid, message, soft_flags).
    """
    notes: list[str] = []
    if not dob:
        return None, "No DOB to validate", notes
    d, mo, y = _parse_dob_parts(dob)
    if y is None:
        return None, "DOB could not be parsed for logical validation", notes
    if d is None or mo is None:
        if y < 1900 or y > date.today().year:
            return False, f"Year of birth {y} is implausible", notes
        return True, f"Year-only DOB {y} accepted for logical check", notes
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return False, f"Invalid calendar components: {d}/{mo}/{y}", notes
    try:
        born = date(y, mo, d)
    except ValueError:
        return False, f"Invalid date: {d}/{mo}/{y}", notes
    today = date.today()
    age = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
    if age < 0:
        return False, "DOB is in the future", notes
    if age > 120:
        return False, "DOB implies unrealistic age (>120)", notes
    if age < 5:
        notes.append("SOFT: DOB implies very young age — verify document context")
    elif age < 18:
        notes.append("SOFT: Extracted DOB implies under 18 — verify policy context")
    strict_id = doc_type in (
        DocType.AADHAAR, DocType.PAN, DocType.DRIVING_LICENCE,
        DocType.PASSPORT, DocType.VOTER_ID,
    )
    if strict_id and age <= 5:
        notes.append(
            "SOFT: Verify DOB is not confused with issue, validity, or expiry date on the card",
        )
    return True, f"DOB logically valid (approx age {age})", notes


def run_validation(extracted: ExtractedData) -> ValidationResult:
    doc_type = extracted.doc_type
    id_number = extracted.id_number
    id_masked = extracted.id_masked

    log_val, log_msg, log_notes = validate_logical_dob(extracted.dob, extracted.doc_type)
    structure_notes = list(log_notes)

    if id_masked and doc_type == DocType.AADHAAR:
        return ValidationResult(
            doc_type=doc_type,
            format_valid=None,
            checksum_valid=None,
            format_message="Masked Aadhaar — full number hidden",
            checksum_message="Checksum not verifiable on masked Aadhaar",
            logical_valid=log_val,
            logical_message=log_msg,
            structure_notes=structure_notes,
        )

    if not id_number:
        return ValidationResult(
            doc_type=doc_type,
            format_valid=None,
            checksum_valid=None,
            format_message="No ID number extracted",
            checksum_message="No ID number to validate",
            logical_valid=log_val,
            logical_message=log_msg,
            structure_notes=structure_notes,
        )

    if doc_type == DocType.AADHAAR:
        f, c, fm, cm, soft = validate_aadhaar(id_number)
        structure_notes.extend(soft)
        return ValidationResult(
            doc_type=doc_type, format_valid=f, checksum_valid=c,
            format_message=fm, checksum_message=cm,
            logical_valid=log_val, logical_message=log_msg,
            structure_notes=structure_notes,
        )

    if doc_type == DocType.PAN:
        f, fm = validate_pan(id_number)
        return ValidationResult(
            doc_type=doc_type, format_valid=f, checksum_valid=None,
            format_message=fm, checksum_message="No checksum for PAN",
            logical_valid=log_val, logical_message=log_msg,
            structure_notes=structure_notes,
        )

    if doc_type == DocType.DRIVING_LICENCE:
        f, fm = validate_driving_licence(id_number)
        return ValidationResult(
            doc_type=doc_type, format_valid=f, checksum_valid=None,
            format_message=fm, checksum_message="No checksum for DL",
            logical_valid=log_val, logical_message=log_msg,
            structure_notes=structure_notes,
        )

    if doc_type == DocType.PASSPORT:
        f, fm = validate_passport(id_number)
        return ValidationResult(
            doc_type=doc_type, format_valid=f, checksum_valid=None,
            format_message=fm, checksum_message="No checksum for passport number",
            logical_valid=log_val, logical_message=log_msg,
            structure_notes=structure_notes,
        )

    if doc_type == DocType.VOTER_ID:
        f, fm = validate_voter_id(id_number)
        return ValidationResult(
            doc_type=doc_type, format_valid=f, checksum_valid=None,
            format_message=fm, checksum_message="No checksum for EPIC",
            logical_valid=log_val, logical_message=log_msg,
            structure_notes=structure_notes,
        )

    if doc_type == DocType.ELECTRICITY_BILL:
        f, fm = validate_electricity_bill(extracted)
        return ValidationResult(
            doc_type=doc_type, format_valid=f, checksum_valid=None,
            format_message=fm, checksum_message="No checksum for utility bills",
            logical_valid=log_val, logical_message=log_msg,
            structure_notes=structure_notes,
        )

    if doc_type in (DocType.MARKSHEET_10, DocType.MARKSHEET_12):
        f, fm = validate_marksheet(extracted)
        return ValidationResult(
            doc_type=doc_type, format_valid=f, checksum_valid=None,
            format_message=fm, checksum_message="No checksum for marksheets",
            logical_valid=log_val, logical_message=log_msg,
            structure_notes=structure_notes,
        )

    if doc_type == DocType.BANK_PASSBOOK:
        f, fm = validate_bank_passbook(extracted)
        return ValidationResult(
            doc_type=doc_type, format_valid=f, checksum_valid=None,
            format_message=fm, checksum_message="No checksum for passbook",
            logical_valid=log_val, logical_message=log_msg,
            structure_notes=structure_notes,
        )

    return ValidationResult(
        doc_type=doc_type, format_valid=None, checksum_valid=None,
        format_message="Unknown document type",
        checksum_message="Cannot validate unknown document type",
        logical_valid=log_val, logical_message=log_msg,
        structure_notes=structure_notes,
    )
