# backend/services/llm_extractor.py
import json, logging, re
from typing import Optional, Set
import ollama
from models.schemas import ExtractedData, DocType
from services.extractor import _line_is_dob_candidate

log = logging.getLogger("verify.llm")
DEFAULT_MODEL = "phi3"

# ═══════════════════════════════════════════════════════════════════════════════
# PROMPTS
# ═══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You extract structured fields from noisy OCR of Indian identity documents (Aadhaar, PAN, DL, bills).
Output valid JSON only — no markdown, no preamble, no text outside the JSON object."""

SYSTEM_PROMPT_GAP = """You fill in ONLY missing fields from OCR snippets of Indian IDs. Be conservative: use null if unsure.
JSON only — no markdown, no preamble."""


EXTRACT_PROMPT = """Analyse this OCR text from an Indian identity document and extract every detail.

═══ OCR TEXT ═══
{ocr_text}
═══════════════

STEP 1 — Identify document type:
- Aadhaar: "UIDAI", "Unique Identification", "Aadhaar", 12-digit number
- PAN: "Income Tax", "Permanent Account", "PAN", pattern ABCDE1234F
- Driving Licence: "Driving Licence", "Motor Vehicles", "DL No", state code format MH-YYYY-XXXXXXX
- Electricity Bill: "Electricity", "Power", "MSEB", "BESCOM", "TPDDL", "Consumer No", "Bill No", "Units Consumed"
- Unknown: none of the above match

STEP 2 — Extract fields carefully:
- NAME: Person's full name. Exclude utility/government agency names.
- DOB: Date of birth only, as DD/MM/YYYY (or null). Never use Date of Issue, issue date, validity, expiry, registration date, bill date, or "valid from/to" as DOB — those belong in other fields or must be null for dob.
- GENDER: "Male", "Female", or "Transgender".
- PHONE: Any 10-digit mobile number.
- ADDRESS: Full address if present (including Aadhaar back side; important for electricity bills).
- FATHER_NAME: Father's or husband's name if present.
- CONSUMER_NO / ACCOUNT_NO: For electricity bills, the consumer or account number.
- DL_CLASS: For driving licences, vehicle classes (e.g. LMV, MCWG, TRANS).
- VALIDITY: For driving licences, expiry or validity period (not DOB).
- ISSUING_AUTHORITY: State/RTO for DL, DISCOM name for electricity bill.

STEP 3 — Aadhaar number (CRITICAL — read carefully):
There are TWO valid Aadhaar number formats:

FORMAT A — FULL (visible):
  Digits shown as: "2345 6789 0124" or "234567890124"
  → id_type = "full"
  → id_number = all 12 digits with no spaces e.g. "234567890124"
  → id_last4 = last 4 digits e.g. "0124"

FORMAT B — MASKED/HIDDEN (privacy protected):
  First 8 digits hidden: "XXXX XXXX 1234" or "xxxx xxxx 1234" or "●●●● ●●●● 1234" or "**** **** 1234"
  Only last 4 digits visible
  → id_type = "masked"
  → id_number = null (we don't have full number)
  → id_last4 = the 4 visible digits e.g. "1234"

STEP 4 — PAN number:
  Format: 5 letters + 4 digits + 1 letter = ABCDE1234F
  OCR often confuses O (letter) with 0 (zero) — check carefully.
  → id_type = "pan"
  → id_number = 10-character PAN

STEP 5 — Flag everything suspicious:
- masked_id: true if Aadhaar shows XXXX XXXX pattern
- low_quality_ocr: true if text has many garbled characters
- possible_fake: true if something seems wrong (name missing, DOB impossible, ID format wrong)
- notes: list any anomalies you notice

Respond with ONLY this JSON (no markdown, no extra text):
{{
  "doc_type": "aadhaar" | "pan" | "unknown",
  "name": "string or null",
  "dob": "DD/MM/YYYY or null",
  "gender": "Male" | "Female" | "Transgender" | null,
  "phone": "10-digit string or null",
  "address": "string or null",
  "father_name": "string or null",
  "id_type": "full" | "masked" | "pan" | "unknown",
  "id_number": "12 digits (Aadhaar full) or 10 chars (PAN) or null",
  "id_last4": "last 4 digits if masked Aadhaar or null",
  "masked_id": true | false,
  "low_quality_ocr": true | false,
  "possible_fake": true | false,
  "flags": ["list of anomaly strings, empty if none"],
  "reasoning": "1-2 short sentences: what you extracted and uncertainties"
}}"""


GAP_EXTRACT_PROMPT = """OCR (Indian ID — may be garbled). Rule-based extraction already ran. Extract ONLY these missing fields: {fields_human}

Hard rules:
- name: cardholder only; not department or "Government of India".
- dob: birth date as DD/MM/YYYY only. Never issue, validity, expiry, registration, or bill dates.
- gender: exactly Male, Female, or Transgender.
- id_number / id_last4 / masked_id: Aadhaar 12 digits or XXXX XXXX 1234 → masked_id true + id_last4; PAN ABCDE1234F (fix O→0 in digit positions).
- doc_type: aadhaar | pan | driving_licence | electricity_bill | passport | voter_id | unknown

Return ONLY a JSON object with exactly these keys (null if unknown): {json_keys}
Optional: add "low_quality_ocr": true if text is severely corrupted.

═══ OCR ═══
{ocr_text}
═══════════"""


# ═══════════════════════════════════════════════════════════════════════════════
# REGEX FALLBACKS (when LLM misses something)
# ═══════════════════════════════════════════════════════════════════════════════

_HIDDEN_AADHAAR = re.compile(
    r'[xX\*●]{4}[\s\-][xX\*●]{4}[\s\-](\d{4})'   # XXXX XXXX 1234
    r'|[xX\*●]{8,}[\s\-]?(\d{4})'                  # XXXXXXXX1234
    r'|(?:[xX\*●]\s?){6,}\s?(\d{4})',               # X X X X X X X X 1234
    re.IGNORECASE
)
_FULL_AADHAAR = re.compile(
    r'(?<!\d)(\d{4})[ \-](\d{4})[ \-](\d{4})(?!\d)'
)
_PAN_RE = re.compile(r'\b([A-Z]{5}[0-9]{4}[A-Z])\b')
_DOB_RE = re.compile(r'\b(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{4})\b')
_PHONE_RE = re.compile(r'(?<!\d)([6-9]\d{9})(?!\d)')
_NOISE_RE = re.compile(
    r'(govern|india|uidai|aadhaar|aadhar|income|tax|dept|author|'
    r'unique|identif|permanent|account|unlque|identlf|goverment|'
    r'ministry|republic|भारत|सरकार)',
    re.I)
_VALID_NAME = re.compile(r'^[A-Za-z\u0900-\u097F][A-Za-z\u0900-\u097F\s\.]{1,60}$')
_FAMILY_NAME_RE = re.compile(r'(father|husband|s\/o|p\/o|s\.?\/o|p\.?\/o)', re.I)


def _normalize_name_output(s: str) -> str:
    s = s.strip()
    s = re.sub(r'[^A-Za-z\u0900-\u097F\s\.]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    if not s:
        return s
    # Avoid title-casing Devanagari; just keep the cleaned token(s).
    if re.search(r'[\u0900-\u097F]', s):
        return s
    return s.title()


def _is_valid_name_candidate(s: str) -> bool:
    s = (s or "").strip()
    if not s:
        return False
    if s.lower() in ("null", "none"):
        return False
    if _NOISE_RE.search(s):
        return False
    if _FAMILY_NAME_RE.search(s):
        return False
    if _DOB_RE.search(s):
        return False
    if _PAN_RE.search(s.upper()):
        return False
    if _PHONE_RE.search(s):
        return False
    if any(ch.isdigit() for ch in s):
        return False

    norm = _normalize_name_output(s)
    if not norm or len(norm) < 2 or len(norm) > 60:
        return False

    words = norm.split()
    if len(words) >= 2:
        return bool(_VALID_NAME.match(norm))

    # Single-token names are common on Aadhaar.
    token = words[0]
    if re.fullmatch(r'[\u0900-\u097F]{2,24}', token):
        return True
    if token.lower() in ("name", "नाम"):
        return False
    return bool(re.fullmatch(r'[A-Za-z]{4,22}', token))


def _regex_id(text: str) -> tuple[Optional[str], Optional[str], bool]:
    """Returns (id_number, id_last4, is_masked)"""
    # Check masked first
    m = _HIDDEN_AADHAAR.search(text)
    if m:
        last4 = next((g for g in m.groups() if g), None)
        return None, last4, True
    # Check full Aadhaar
    m = _FULL_AADHAAR.search(text)
    if m:
        num = m.group(1) + m.group(2) + m.group(3)
        if num[0] not in ('0', '1'):
            return num, num[-4:], False
    # Check PAN
    m = _PAN_RE.search(text.upper())
    if m:
        return m.group(1), None, False
    return None, None, False


def _regex_name(text: str) -> Optional[str]:
    for line in [l.strip() for l in text.split('\n') if l.strip()]:
        if _is_valid_name_candidate(line):
            return _normalize_name_output(line)
    return None


def _regex_dob(text: str) -> Optional[str]:
    """First date on a line that is not issue/validity/billing (same rules as rule-based extractor)."""
    for line in [l.strip() for l in text.split("\n") if l.strip()]:
        if not _line_is_dob_candidate(line):
            continue
        m = _DOB_RE.search(line)
        if m:
            return re.sub(r"[-\.]", "/", m.group(1))
    return None


def _clean_json(raw: str) -> str:
    raw = raw.strip()
    raw = re.sub(r'^```(?:json)?\s*', '', raw)
    raw = re.sub(r'\s*```+$', '', raw)
    return raw.strip()


def _gap_prompt_parts(gap_fields: Set[str]) -> tuple[str, str]:
    """Human list and JSON key list for the LLM user message."""
    parts: list[str] = []
    keys: list[str] = []
    if "doc_type" in gap_fields:
        parts.append("document type")
        keys.append('"doc_type"')
    if "name" in gap_fields:
        parts.append("holder full name")
        keys.append('"name"')
    if "dob" in gap_fields:
        parts.append("date of birth (not issue/expiry)")
        keys.append('"dob"')
    if "gender" in gap_fields:
        parts.append("gender")
        keys.append('"gender"')
    if "address" in gap_fields:
        parts.append("address")
        keys.append('"address"')
    if "father_name" in gap_fields:
        parts.append("father's or husband's name")
        keys.append('"father_name"')
    if "id" in gap_fields:
        parts.append("ID Aadhaar 12 digits / PAN 10 chars / masked last 4")
        keys.extend(['"id_number"', '"id_last4"', '"id_type"', '"masked_id"'])
    fields_human = ", ".join(parts) if parts else "all key fields"
    json_keys = ", ".join(keys) if keys else '"doc_type", "name", "dob"'
    return fields_human, json_keys


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN EXTRACTOR
# ═══════════════════════════════════════════════════════════════════════════════

def extract_with_llm(
    ocr_text:    str,
    model:       str = DEFAULT_MODEL,
    ollama_url:  str = "http://localhost:11434",
    gap_fields: Optional[Set[str]] = None,
) -> tuple[ExtractedData, str, list[str]]:
    """
    Returns (ExtractedData, reasoning, flags_list)
    If gap_fields is set, only those logical fields are requested (faster, smaller JSON).
    """
    # Keep the LLM prompt tiny for fast name-only gap fill.
    if gap_fields and len(gap_fields) <= 1:
        ocr_chunk = ocr_text[:2500]
    else:
        ocr_chunk = ocr_text[:5000]
    gap_mode = bool(gap_fields)

    if gap_mode and gap_fields:
        fh, jk = _gap_prompt_parts(gap_fields)
        prompt = GAP_EXTRACT_PROMPT.format(
            fields_human=fh,
            json_keys=jk,
            ocr_text=ocr_chunk,
        )
        sys_p = SYSTEM_PROMPT_GAP
        # Name-only gap fill should be quick; avoid long generation.
        num_predict = 160 if gap_fields and len(gap_fields) == 1 else 240
    else:
        prompt = EXTRACT_PROMPT.format(ocr_text= ocr_chunk)
        sys_p = SYSTEM_PROMPT
        num_predict = 640

    log.info(f"Calling Ollama model={model} gap_mode={gap_mode} gaps={gap_fields or 'full'}")

    reasoning = ""
    data: dict = {}
    llm_ok = False

    try:
        client   = ollama.Client(host=ollama_url)
        response = client.chat(
            model   = model,
            messages= [
                {"role": "system", "content": sys_p},
                {"role": "user",   "content": prompt},
            ],
            options = {"temperature": 0.0, "num_predict": num_predict},
        )
        raw = response["message"]["content"]
        log.info(f"LLM raw response (first 500): {raw[:500]}")

        cleaned = _clean_json(raw)
        try:
            data = json.loads(cleaned)
            llm_ok = True
        except json.JSONDecodeError:
            m = re.search(r'\{.*\}', raw, re.DOTALL)
            if m:
                try:
                    data = json.loads(m.group(0))
                    llm_ok = True
                except Exception:
                    pass
        reasoning = data.get("reasoning", "")

    except Exception as e:
        log.error(f"Ollama failed: {e}")
        reasoning = f"LLM unavailable: {e}"

    # ── Doc type ──────────────────────────────────────────────────────────────
    dt_raw = (data.get("doc_type") or "unknown").lower()
    if "aadhaar" in dt_raw or "aadhar" in dt_raw:
        doc_type = DocType.AADHAAR
    elif "pan" in dt_raw:
        doc_type = DocType.PAN
    elif "driving" in dt_raw or "licence" in dt_raw or "license" in dt_raw:
        doc_type = DocType.DRIVING_LICENCE
    elif "electricity" in dt_raw or "bill" in dt_raw or "consumer" in dt_raw:
        doc_type = DocType.ELECTRICITY_BILL
    else:
        if re.search(r'(aadhaar|uidai|unique.{0,15}identification)', ocr_text, re.I):
            doc_type = DocType.AADHAAR
        elif re.search(r'(income.{0,5}tax|permanent.{0,10}account)', ocr_text, re.I):
            doc_type = DocType.PAN
        elif re.search(r'(driving.{0,10}licen|motor.{0,10}vehicle|dl.{0,5}no)', ocr_text, re.I):
            doc_type = DocType.DRIVING_LICENCE
        elif re.search(r'(electricity|consumer.{0,10}no|units.{0,10}consumed|mseb|bescom|tpddl|discom)', ocr_text, re.I):
            doc_type = DocType.ELECTRICITY_BILL
        else:
            doc_type = DocType.UNKNOWN

    if gap_mode and gap_fields and "doc_type" not in gap_fields:
        doc_type = DocType.UNKNOWN

    # ── ID number + masked flag ───────────────────────────────────────────────
    id_number:  Optional[str] = None
    id_last4:   Optional[str] = None
    id_masked:  bool          = bool(data.get("masked_id", False))

    if llm_ok:
        id_type_raw = (data.get("id_type") or "").lower()
        id_raw      = str(data.get("id_number") or "").strip()
        last4_raw   = str(data.get("id_last4")  or "").strip()

        if id_type_raw == "masked" or data.get("masked_id"):
            id_masked = True
            id_last4  = last4_raw if re.match(r'^\d{4}$', last4_raw) else None

        elif id_type_raw in ("full", "pan") and id_raw not in ("null","none",""):
            if doc_type == DocType.AADHAAR:
                digits = re.sub(r'\D', '', id_raw)
                if len(digits) == 12 and digits[0] not in ('0','1'):
                    id_number = digits
                    id_last4  = digits[-4:]
            elif doc_type == DocType.PAN:
                pan = re.sub(r'\s', '', id_raw).upper()
                if re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', pan):
                    id_number = pan

    # Regex fallback if LLM missed (only for fields we are allowed to fill)
    _g = gap_fields or set()
    _allow_id = (not gap_mode) or ("id" in _g)
    _allow_nm = (not gap_mode) or ("name" in _g)
    _allow_db = (not gap_mode) or ("dob" in _g)
    _allow_ge = (not gap_mode) or ("gender" in _g)

    if _allow_id and not id_number and not id_masked:
        fb_num, fb_last4, fb_masked = _regex_id(ocr_text)
        if fb_masked:
            id_masked = True
            id_last4  = fb_last4
            log.info(f"Masked ID detected via regex: last4={fb_last4}")
        elif fb_num:
            id_number = fb_num
            id_last4  = fb_num[-4:]
            log.info(f"Full ID via regex fallback: {fb_num}")

    # ── Name ─────────────────────────────────────────────────────────────────
    name: Optional[str] = None
    name_raw = str(data.get("name") or "").strip()
    if name_raw and name_raw.lower() not in ("null","none",""):
        if _is_valid_name_candidate(name_raw):
            name = _normalize_name_output(name_raw)
    if _allow_nm and not name:
        name = _regex_name(ocr_text)

    # ── DOB ──────────────────────────────────────────────────────────────────
    dob: Optional[str] = None
    dob_raw = str(data.get("dob") or "").strip()
    if dob_raw and dob_raw.lower() not in ("null","none",""):
        dob = re.sub(r'[-\.]', '/', dob_raw)
        if not re.match(r'\d{1,2}/\d{1,2}/\d{4}', dob):
            dob = None
    if _allow_db and not dob:
        dob = _regex_dob(ocr_text)

    # ── Gender ────────────────────────────────────────────────────────────────
    gender: Optional[str] = None
    g_raw = str(data.get("gender") or "").strip().lower()
    if "female" in g_raw:     gender = "Female"
    elif "male" in g_raw:     gender = "Male"
    elif "trans" in g_raw:    gender = "Transgender"
    if _allow_ge and not gender:
        m = re.search(r'\b(male|female|transgender)\b', ocr_text, re.I)
        if m:
            gender = m.group(1).title()

    # ── Extra fields ──────────────────────────────────────────────────────────
    phone       = str(data.get("phone")       or "").strip() or None
    address     = str(data.get("address")     or "").strip() or None
    father_name = str(data.get("father_name") or "").strip() or None

    for v in (phone, address, father_name):
        if v and v.lower() in ("null","none",""): v = None

    if (not gap_mode) and not phone:
        pm = _PHONE_RE.search(ocr_text)
        if pm: phone = pm.group(1)

    # Drop values outside requested gaps (merge will keep rule-based fields)
    if gap_mode and gap_fields:
        if "name" not in gap_fields:
            name = None
        if "dob" not in gap_fields:
            dob = None
        if "gender" not in gap_fields:
            gender = None
        if "address" not in gap_fields:
            address = None
        if "father_name" not in gap_fields:
            father_name = None
        if "id" not in gap_fields:
            id_number, id_last4, id_masked = None, None, False
        if "doc_type" not in gap_fields:
            doc_type = DocType.UNKNOWN
        phone = None

    # ── Flags ─────────────────────────────────────────────────────────────────
    flags: list[str] = []

    if id_masked:
        flags.append("MASKED_ID — Aadhaar shows XXXX XXXX pattern (last 4 digits only visible)")
    if data.get("possible_fake"):
        flags.append("POSSIBLE_FAKE — LLM flagged suspicious content")
    if data.get("low_quality_ocr"):
        flags.append("LOW_QUALITY_OCR — high character error rate detected")
    for extra_flag in (data.get("flags") or []):
        if extra_flag and str(extra_flag).strip():
            flags.append(str(extra_flag).strip())
    if _allow_nm and not name:
        flags.append("MISSING_NAME — could not extract person name")
    if _allow_db and not dob:
        flags.append("MISSING_DOB — date of birth not found")
    if _allow_id and not id_number and not id_masked:
        flags.append("MISSING_ID — no ID number found")
    if (not gap_mode or (gap_fields and "doc_type" in gap_fields)) and doc_type == DocType.UNKNOWN:
        flags.append("UNKNOWN_DOC_TYPE — could not identify document")

    # ── Build raw_fields ──────────────────────────────────────────────────────
    raw_fields: dict = {}
    for k, v in {
        "name": name, "dob": dob, "gender": gender,
        "id_number": id_number or (f"****{id_last4}" if id_last4 else None),
        "id_last4": id_last4, "phone": phone,
        "address": address, "father_name": father_name,
    }.items():
        if v: raw_fields[k] = v

    log.info(
        f"Extracted: doc={doc_type} name={name!r} dob={dob!r} "
        f"id={id_number!r} masked={id_masked} last4={id_last4!r} "
        f"flags={flags}"
    )

    return ExtractedData(
        doc_type   = doc_type,
        name       = name,
        dob        = dob,
        gender     = gender,
        id_number  = id_number,
        id_last4   = id_last4,
        id_masked  = id_masked,
        raw_fields = raw_fields,
    ), reasoning, flags


def check_ollama(model: str = DEFAULT_MODEL, ollama_url: str = "http://localhost:11434") -> dict:
    try:
        client    = ollama.Client(host=ollama_url)
        models    = client.list()
        available = [m["model"] for m in models.get("models", [])]
        model_ok  = any(model in m for m in available)
        return {
            "running":   True,
            "model_ok":  model_ok,
            "available": available,
            "message":   f"Model {model} {'found ✓' if model_ok else 'NOT found — run: ollama pull ' + model}",
        }
    except Exception as e:
        return {
            "running": False, "model_ok": False, "available": [],
            "message": f"Ollama not running. Start with: ollama serve",
        }
