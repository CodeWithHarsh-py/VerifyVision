# backend/services/extractor.py
import re
import logging
from typing import Optional, Tuple, List
from datetime import date

from core.config import settings
from models.schemas import ExtractedData, DocType, TextBlock
from services.doc_validator import validate_aadhaar

log = logging.getLogger("verify.extractor")

_VID_LINE = re.compile(
    r"(virtual\s*id|\bvid\b|v\.?\s*i\.?\s*d\.?)",
    re.IGNORECASE,
)

_AADHAAR_KW = re.compile(
    r"(aadhaar|aadhar|आधार|uidai|यूआईडीएआई|unique.{0,10}identification|enrollment|enrolment|\buid\b)",
    re.IGNORECASE,
)
_PAN_KW = re.compile(
    r"(income.{0,10}tax|tax\s*department|"
    r"permanent\s+acct|permanent\s+account(?:\s*(?:number|no\.?))?|"
    r"pan\s*card|\bp\.?\s*a\.?\s*n\.?\b|\bpan\b|आयकर)",
    re.IGNORECASE,
)
_INCOME_TAX_HINT = re.compile(
    r"(income\s*tax|tax\s*department|income-tax)",
    re.IGNORECASE,
)
_DL_KW = re.compile(
    r"(driving\s*licen|motor\s*vehicle|\bdl\b|dl\s*no|lmv|transport\s*department)",
    re.IGNORECASE,
)
_BILL_KW = re.compile(
    r"(electricity|power|discom|consumer\s*no|units\s*consum|kwh|energy\s*charges|"
    r"mseb|bescom|tpddl|msecl)",
    re.IGNORECASE,
)
_MARKSHEET10_KW = re.compile(
    r"(secondary\s*school\s*certificate|\bssc\b|cbse|icse|class\s*x\b|10th|matriculation|"
    r"high\s*school\s*certificate|central\s*board\s*of\s*secondary\s*education|board\s*examination)",
    re.IGNORECASE,
)
_MARKSHEET12_KW = re.compile(
    r"(higher\s*secondary|\bhsc\b|class\s*xii\b|12th|intermediate|senior\s*secondary|"
    r"aissce|all\s*india\s*senior\s*school\s*certificate|higher\s*secondary\s*certificate)",
    re.IGNORECASE,
)
_BANK_PASSBOOK_KW = re.compile(
    r"(passbook|savings\s*account|current\s*account|account\s*number|ifsc|bank\s*statement|"
    r"\bsbi\b|hdfc|icici|axis|pnb|canara|bob|union\s*bank|kotak|indusind|yes\s*bank|"
    r"idfc|federal\s*bank|bank\s*of\s*baroda)",
    re.IGNORECASE,
)
_PASSPORT_KW = re.compile(
    r"(passport|republic\s*of\s*india|ministry\s*of\s*external|p\s*/\s*o\s*no)",
    re.IGNORECASE,
)
_VOTER_KW = re.compile(
    r"(election\s*commission|electors?\s*photo|epic|\bvoter\b|\belector\b)",
    re.IGNORECASE,
)

_HIDDEN_AADHAAR = re.compile(
    r'[xX\*●]{4}[\s\-][xX\*●]{4}[\s\-](\d{4})'
    r'|[xX\*●]{8,}[\s\-]?(\d{4})'
    r'|(?:[xX\*●]\s?){6,}\s?(\d{4})',
    re.IGNORECASE,
)
_FULL_AADHAAR_GROUPS = re.compile(
    r'(?<!\d)(\d{4})[ \-](\d{4})[ \-](\d{4})(?!\d)',
)
_FULL_AADHAAR_COMPACT = re.compile(r'(?<!\d)(\d{12})(?!\d)')

_PAN_RE = re.compile(r'\b([A-Z]{5}[0-9IO]{4}[A-Z])\b')
_PASSPORT_RE = re.compile(r'\b([A-Z][0-9O]{7})\b')
_VOTER_RE = re.compile(r'\b([A-Z]{3}[0-9O]{7})\b')

_DOB_LABEL = re.compile(
    r'(date\s*of\s*birth|dob|d\.o\.b|जन्म\s*तिथि|Year of Birth'
    r'|\bD[O0]\s*B\b)',  # OCR: D0B / D O B
    re.IGNORECASE)
# Lines that mention issue / validity / billing — do not treat dates on these lines as DOB.
_ISSUE_OR_VALIDITY_LINE = re.compile(
    r'(\bISS\b|date\s*of\s*issue|issue\s*date|issue\s*d\b|'
    r'date\s*of\s*reg|'
    r'date\s*of\s*first\s*issue|first\s*issue|'
    r'\bissued\b|issued\s*on|'
    r'valid\s*(from|to|upto|until|thru)?|validity|'
    r'non\s*\-?\s*transport|ntr\s*valid|'
    r'expiry|expires|exp\.|'
    r'reg\.?\s*date|registration\s*date|'
    r'end\s*of\s*validity|'
    r'bill\s*date|due\s*date|billing\s*period|meter\s*reading|'
    r'payment\s*due|reading\s*date|'
    # Hindi issue/validity keywords seen in Aadhaar side/back OCR.
    r'जारी\s*तिथि|जारी\s*(की|किया)|वैध\s*(से|तक)?|समाप्ति|अवधि)',
    re.IGNORECASE,
)


def _line_is_dob_candidate(line: str) -> bool:
    return line.strip() and not _ISSUE_OR_VALIDITY_LINE.search(line)


_DATE_RE = re.compile(
    r'\b(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{4})'
    r'|\b(\d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2})\b'
    r'|\b(\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+\d{4})\b',
    re.IGNORECASE,
)

_GENDER_LABEL = re.compile(r'(gender|sex|लिंग)', re.IGNORECASE)
_GENDER_VAL = re.compile(r'(\bmale\b|\bfemale\b|\btransgender\b|पुरुष|महिला)', re.IGNORECASE)
# OCR typo tolerance:
# - Common Aadhaar/PAN OCR confusion can turn "female" into variants like "femain".
# - Common "male" OCR confusion can turn into variants like "maale".
_GENDER_FEMALE_TYPO = re.compile(r'\bfem[a-z]{1,4}in\b', re.IGNORECASE)
# English OCR can turn "male" into variants like "maale", sometimes with spaces.
_GENDER_MALE_TYPO = re.compile(r'\bma\s*[a-z]{0,3}\s*le\b', re.IGNORECASE)

_NAME_LABEL = re.compile(
    r'^(name|नाम|full\s*name|applicant|elector)[:\-\s]*', re.IGNORECASE | re.MULTILINE)
_NAME_LABEL_TYPO = re.compile(
    r'^(n\s*a\s*m\s*e)[:\-\s]*', re.IGNORECASE | re.MULTILINE
)
_NOISE_LINE = re.compile(
    r'(government|india|uidai|aadhaar|aadhar|income|tax|department|'
    r'permanent|account|number|unique|identification|authority|'
    r'दिनांक|जन्म|तिथि|लिंग|pincode|mobile|help|enrolment|vid|virtual|'
    r'passport|election|epic)',
    re.IGNORECASE,
)
_VALID_NAME = re.compile(r'^[A-Za-z\u0900-\u097F][A-Za-z\u0900-\u097F\s\.]{2,48}$')

# Holder vs father's name — avoid picking father line as cardholder name.
_FATHERS_NAME_LINE = re.compile(
    r"^(father'?s?\s+name|name\s+of\s+father|पिता)", re.I)

_PAN_NAME_REST = re.compile(r"^name\s*[:\-/]*\s*(.+)$", re.I)
_PAN_NAME_REST_TYPO = re.compile(r"^n\s*a\s*m\s*e\s*[:\-/]*\s*(.+)$", re.I)

_AADHAAR_POS_ANCHOR = re.compile(
    r"gov(?:ernment)?\.?\s*of\s*\.?\s*india|unique\s+identification|"
    r"\buidai\b|आधार|(?:^|[\s,])(?:aadhaar|aadhar)(?:[\s,]|$)",
    re.IGNORECASE,
)
_PAN_POS_ANCHOR = re.compile(
    r"income\s*tax(?:\s*department)?|tax\s*department|"
    r"permanent\s+(?:acct|account)(?:\s*(?:number|no\.?))?|"
    r"pan\s*card|\bp\.?\s*a\.?\s*n\.?\b|\bpan\b",
    re.IGNORECASE,
)


def _aadhaar_checksum_ok(num12: str) -> bool:
    fmt_ok, chk_ok, *_ = validate_aadhaar(num12)
    return bool(fmt_ok and chk_ok)


def _strip_leading_ocr_junk(s: str) -> str:
    return re.sub(r'^[\s\-:•·\.\d]+', '', s).strip()


def _line_relaxed_name_candidate(
    line: str,
    allow_devanagari_single: bool = False,
    allow_single_latin_chunk: bool = False,
) -> bool:
    s = _strip_leading_ocr_junk(line)
    if not s or _FATHERS_NAME_LINE.match(s):
        return False
    # Reject known header/noise text and any digits; Aadhaar/PAN holder names
    # should not contain embedded digits.
    if _NOISE_LINE.search(s):
        return False
    if any(ch.isdigit() for ch in s):
        return False
    if _DATE_RE.search(s) or _GENDER_VAL.search(s):
        return False
    if _FULL_AADHAAR_COMPACT.search(s):
        return False
    if _FULL_AADHAAR_GROUPS.search(s):
        return False
    u = s.upper().replace(" ", "")
    if _PAN_RE.search(u) and len(u) <= 12:
        return False
    words = s.split()
    if allow_devanagari_single and len(words) == 1:
        if re.fullmatch(r'[\u0900-\u097F]{2,24}', words[0]):
            return True
    if allow_single_latin_chunk and len(words) == 1:
        w = words[0]
        if w.lower() in ("name", "नाम"):
            return False
        if re.fullmatch(r"[A-Za-z]{4,22}", w):
            return True
    if len(words) >= 2 and _VALID_NAME.match(s):
        return True
    return False


def _extract_name_after_anchor(
    lines: List[str],
    anchor_re: re.Pattern,
    *,
    pan_style: bool = False,
) -> Optional[str]:
    for i, line in enumerate(lines):
        if not anchor_re.search(line):
            continue
        for j in range(1, 5):
            k = i + j
            if k >= len(lines):
                break
            cand = lines[k]
            if _FATHERS_NAME_LINE.match(cand):
                continue
            chunk = re.sub(r"^(name|नाम)\s+", "", cand.strip(), flags=re.I).strip()
            if _line_relaxed_name_candidate(
                chunk,
                allow_devanagari_single=True,
                allow_single_latin_chunk=pan_style,
            ):
                if pan_style and len(chunk.split()) == 1 and k + 1 < len(lines):
                    nxt = lines[k + 1].strip()
                    if not _FATHERS_NAME_LINE.match(nxt):
                        merged = f"{chunk} {nxt}"
                        if _VALID_NAME.match(merged) and not _DATE_RE.search(nxt):
                            return merged.title()
                return chunk.title()
    return None


def _extract_name_before_anchor_line(lines: List[str], anchor_re: re.Pattern) -> Optional[str]:
    for i, line in enumerate(lines):
        if not anchor_re.search(line):
            continue
        for j in (1, 2, 3):
            k = i - j
            if k < 0:
                continue
            cand = lines[k]
            if _line_relaxed_name_candidate(cand, allow_devanagari_single=False):
                return cand.title()
    return None


def _extract_aadhaar_name_post_anchor(lines: List[str]) -> Optional[str]:
    """
    Deterministic Aadhaar holder-name extraction:
    after the first Aadhaar/header anchor (e.g., "Government of India", "uidai",
    "unique identification", "Aadhaar"), collect the next non-noise line(s)
    that pass the relaxed name candidate validator, then stop.
    """
    for i, line in enumerate(lines):
        if not _AADHAAR_POS_ANCHOR.search(line):
            continue

        parts: List[str] = []
        for j in range(1, 5):
            k = i + j
            if k >= len(lines):
                break
            cand = (lines[k] or "").strip()
            if not cand:
                continue

            # Stop collection when we hit typical non-name content.
            if _DOB_LABEL.search(cand) or _GENDER_LABEL.search(cand):
                break
            if _FULL_AADHAAR_COMPACT.search(cand) or _FULL_AADHAAR_GROUPS.search(cand):
                break

            # Remove leading "name/naam" label if OCR captured it.
            chunk = re.sub(r"^(name|नाम)\s+", "", cand.strip(), flags=re.I).strip()

            if _line_relaxed_name_candidate(
                chunk,
                allow_devanagari_single=True,
                allow_single_latin_chunk=False,
            ):
                parts.append(chunk)
                continue

            # If we already collected something and this line isn't a name,
            # stop to keep precision high.
            if parts:
                break

        if parts:
            merged = " ".join(p.strip() for p in parts if p.strip()).strip()
            if not merged:
                continue
            if re.search(r"[\u0900-\u097F]", merged):
                return merged
            if _VALID_NAME.match(merged):
                return merged.title()
            return parts[0].title()

    return None


def _is_holder_name_candidate(c: str) -> bool:
    c = c.strip()
    if len(c.split()) < 2:
        return False
    if not _VALID_NAME.match(c):
        return False
    if _NOISE_LINE.search(c):
        return False
    if _DATE_RE.search(c):
        return False
    if _FULL_AADHAAR_COMPACT.search(c):
        return False
    if _PAN_RE.search(c.upper()):
        return False
    return True


def _extract_aadhaar_name_from_blocks(blocks: List[TextBlock]) -> Optional[str]:
    """
    Fast Aadhaar-only name fallback using OCR block geometry.

    Aadhaar front layouts may omit the "Name:" label; in that case the holder
    name is often in the top-band and looks like a valid name line.
    """
    if not blocks:
        return None

    blocks_sorted = sorted(blocks, key=lambda b: (b.page, b.y, b.x))
    heights = sorted(max(b.h, 1.0) for b in blocks_sorted)
    med_h = heights[len(heights) // 2]
    tol = max(8.0, med_h * 0.35)

    # Group blocks into text lines using y-coordinate proximity.
    lines: List[List[TextBlock]] = []
    cur: List[TextBlock] = []
    last_cy: Optional[float] = None
    for b in blocks_sorted:
        cy = b.y + b.h / 2
        if last_cy is None or abs(cy - last_cy) <= tol:
            cur.append(b)
            last_cy = sum(bb.y + bb.h / 2 for bb in cur) / len(cur)
        else:
            lines.append(cur)
            cur = [b]
            last_cy = cy
    if cur:
        lines.append(cur)

    # Estimate overall image height (blocks coordinates) to pick "top band".
    img_h = max((b.y + b.h) for b in blocks_sorted) if blocks_sorted else 0.0
    top_cut = img_h * 0.45 if img_h > 0 else None

    def normalize_line_text(s: str) -> str:
        s = re.sub(r"\s+", " ", s).strip()
        # Keep only script letters/spaces/dots so validators behave.
        s = re.sub(r"[^A-Za-z\u0900-\u097F\s\.]", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def score_line(ln: List[TextBlock]) -> tuple[int, float, float, str]:
        cy = sum(b.y + b.h / 2 for b in ln) / len(ln)
        raw = " ".join(b.text.strip() for b in ln if b.text and b.text.strip())
        norm = normalize_line_text(raw)
        wc = len(norm.split())
        conf_sum = sum(float(b.confidence or 0.0) for b in ln)
        return (wc, conf_sum, -cy, norm)

    candidates: List[tuple[int, float, float, str]] = []
    for ln in lines:
        if not ln:
            continue
        line_score = score_line(ln)
        wc, _conf_sum, _neg_cy, norm = line_score
        if not norm or len(norm) < 3:
            continue
        if top_cut is not None:
            cy_line = -line_score[2]  # we stored -cy
            if cy_line > top_cut:
                continue
        if _line_relaxed_name_candidate(
            norm,
            allow_devanagari_single=True,
            allow_single_latin_chunk=True,
        ):
            candidates.append(line_score)

    # If nothing matched in the top band, relax to all lines (still conservative via validators).
    if not candidates:
        for ln in lines:
            if not ln:
                continue
            line_score = score_line(ln)
            _wc, _conf_sum, _neg_cy, norm = line_score
            if not norm or len(norm) < 3:
                continue
            if _line_relaxed_name_candidate(
                norm,
                allow_devanagari_single=True,
                allow_single_latin_chunk=True,
            ):
                candidates.append(line_score)

    if not candidates:
        return None

    wc, _conf_sum, _neg_cy, best = max(candidates, key=lambda t: (t[0], t[1], t[2]))
    # Avoid title-casing Devanagari; keep it as-is.
    if re.search(r"[\u0900-\u097F]", best):
        return best
    return best.title()


_ADDRESS_LABEL = re.compile(
    r'(address|पता|residence|correspondence\s*address)\s*[:\-]?\s*',
    re.IGNORECASE,
)

_AADHAAR_ADDRESS_FRAG = re.compile(
    r'(dist|district|post|village|vill|taluk|tehsil|pin|pincode|state|'
    r'road|st\.|street|near|po\s+|ps\s+|'
    r'andhra|arunachal|assam|bihar|chhattisgarh|goa|gujarat|haryana|himachal|'
    r'jharkhand|karnataka|kerala|madhya|maharashtra|manipur|meghalaya|mizoram|'
    r'nagaland|odisha|punjab|rajasthan|sikkim|tamil|telangana|tripura|uttar|'
    r'uttarakhand|west\s+bengal|delhi)',
    re.IGNORECASE,
)

_ELECTRICITY_CONSUMER_LABEL = re.compile(
    r'(?:consumer\s*(?:account\s*)?(?:no|number)|'
    r'consumer\s*account\s*no\.?|'
    r'ca\s*no\.?|'
    r'account\s*no\.?|'
    r'customer\s*no\.?)\s*[:\-]?\s*([A-Za-z0-9/_\-]{4,32})',
    re.IGNORECASE,
)

_BILLING_PERIOD_RE = re.compile(
    r'(?:billing\s*period|bill\s*period|period)\s*[:\-]?\s*([A-Za-z0-9\/\-\s]{4,40})',
    re.IGNORECASE,
)

_BILLED_AMOUNT_RE = re.compile(
    r'(?:total\s*amount|amount\s*due|net\s*amount|bill\s*amount|current\s*charges?)\s*[:\-]?\s*'
    r'(?:rs\.?|inr|₹)?\s*([0-9][0-9,]*(?:\.\d{1,2})?)',
    re.IGNORECASE,
)

_DISCOM_NAME_RE = re.compile(
    r'(tpddl|bescom|mseb|msecl|tata\s*power|adani\s*electricity|'
    r'uppcl|dhbvn|uhbvn|wbsedcl|tneb|kseb|bses|torrent\s*power|'
    r'cesc|apdcl|pspcl|jvvnl|avvnl|jodhpur\s*vidyut|jaipur\s*vidyut)',
    re.IGNORECASE,
)


def _clean_ocr_line_noise(line: str) -> str:
    s = line.strip()
    s = re.sub(r'[|`]+', '', s)
    s = re.sub(r'\s+', ' ', s)
    return s


def normalize_ocr_text(text: str) -> str:
    """Light normalization + dedupe of OCR lines."""
    lines = []
    seen: set[str] = set()
    for raw in text.splitlines():
        ln = _clean_ocr_line_noise(raw)
        if not ln or len(ln) < 2:
            continue
        key = ln.lower()
        if key in seen:
            continue
        seen.add(key)
        lines.append(ln)
    return "\n".join(lines)


def _strip_vid_context_lines(text: str) -> str:
    out: List[str] = []
    for line in text.splitlines():
        if _VID_LINE.search(line):
            continue
        out.append(line)
    return "\n".join(out)


def _strip_aadhaar_vid_for_text(text: str) -> str:
    """
    Remove Aadhaar VID content from OCR text so it doesn't interfere with
    name/gender/DOB extraction.
    """
    t = _strip_vid_context_lines(text)
    # Also remove any standalone 16-digit blocks that likely represent VID.
    return re.sub(r"(?<!\d)\d{16}(?!\d)", "", t)


def _repair_pan_candidate(pan: str) -> str:
    """OCR: O->0 in digit zone (indexes 5-8), I->1 in digit zone only."""
    p = re.sub(r'\s', '', pan.upper())[:10]
    if len(p) != 10:
        return pan
    chars = list(p)
    for i in range(5, 9):
        if chars[i] == 'O':
            chars[i] = '0'
        if chars[i] == 'I':
            chars[i] = '1'
    return ''.join(chars)


def extract_pan_number(text: str) -> Optional[str]:
    upper = text.upper()
    for m in _PAN_RE.finditer(upper):
        cand = _repair_pan_candidate(m.group(1))
        if re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', cand):
            return cand
    lines = upper.split('\n')
    for line in lines:
        line = line.strip()
        if len(line) < 10:
            continue
        cand = _repair_pan_candidate(line[:10])
        if re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', cand):
            return cand
    return None


def extract_passport_number(text: str) -> Optional[str]:
    u = text.upper()
    for m in _PASSPORT_RE.finditer(u):
        raw = m.group(1).replace('O', '0')
        if re.match(r'^[A-Z]\d{7}$', raw):
            return raw
    return None


def extract_voter_id(text: str) -> Optional[str]:
    u = text.upper()
    for m in _VOTER_RE.finditer(u):
        raw = m.group(1).replace('O', '0')
        if re.match(r'^[A-Z]{3}\d{7}$', raw):
            return raw
    return None


def _is_vid_sixteen(s: str) -> bool:
    return bool(re.fullmatch(r'\d{16}', re.sub(r'\D', '', s)))


def extract_aadhaar_number(text: str) -> Tuple[Optional[str], bool, Optional[str]]:
    """
    Returns (id12_or_none, is_masked, last4_if_masked).
    Ignores 16-digit VID blocks and lines mentioning VID.
    Only accepts 12-digit candidates that pass Verhoeff (avoids OCR 4-4-4 glue).
    """
    t = _strip_vid_context_lines(text)
    # Masked
    hm = _HIDDEN_AADHAAR.search(t)
    if hm:
        last4 = next((g for g in hm.groups() if g), None)
        return None, True, last4
    # Spaced groups — try every match; skip year-bleed (group1 like 19xx/20xx)
    pos = 0
    while True:
        m = _FULL_AADHAAR_GROUPS.search(t, pos)
        if not m:
            break
        g1, g2, g3 = m.group(1), m.group(2), m.group(3)
        pos = m.start() + 1
        if g1[0] in '01':
            continue
        num = g1 + g2 + g3
        if _is_vid_context(m.start(), t):
            continue
        if _aadhaar_checksum_ok(num):
            return num, False, None
    # Compact 12-digit — skip if part of 16-digit VID
    for m in _FULL_AADHAAR_COMPACT.finditer(t):
        num = m.group(1)
        if num[0] in '01':
            continue
        span = m.span()
        window = t[max(0, span[0] - 2):span[1] + 4]
        if _is_vid_sixteen(window):
            continue
        if _is_vid_sixteen(re.sub(r'\D', '', t[span[0]:span[0] + 20])):
            continue
        if _aadhaar_checksum_ok(num):
            return num, False, None
    # Long digit runs (e.g. 16-digit OCR glue): bounded sliding 12-digit windows
    compact = re.sub(r"\D", "", t)
    if len(compact) > 12:
        for start in range(0, min(len(compact) - 12, 6) + 1):
            cand = compact[start : start + 12]
            if cand[0] in "01":
                continue
            if _aadhaar_checksum_ok(cand):
                return cand, False, None
    return None, False, None


def _is_vid_context(idx: int, text: str) -> bool:
    """Heuristic: nearby 'VID' label."""
    lo = max(0, idx - 40)
    chunk = text[lo:idx + 40]
    return bool(_VID_LINE.search(chunk))


def _parse_date_candidate(dob: str) -> Optional[date]:
    s = dob.strip()
    m = re.match(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})$", s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return date(y, mo, d)
        except ValueError:
            return None
    m = re.match(r"^(\d{4})[/.-](\d{1,2})[/.-](\d{1,2})$", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return date(y, mo, d)
        except ValueError:
            return None
    m = re.match(r"^(\d{4})$", s)
    if m:
        y = int(m.group(1))
        if 1900 <= y <= date.today().year:
            return date(y, 1, 1)
    return None


def _dob_is_plausible(dob: str) -> bool:
    parsed = _parse_date_candidate(dob)
    if not parsed:
        return False
    today = date.today()
    age = today.year - parsed.year - ((today.month, today.day) < (parsed.month, parsed.day))
    return 1 <= age <= 120


def _date_from_line(line: str) -> Optional[str]:
    m = _DATE_RE.search(line or "")
    if not m:
        return None
    return next(g for g in m.groups() if g)


def _find_line_index(lines: List[str], needle: str) -> Optional[int]:
    if not needle:
        return None
    n = re.sub(r"\s+", " ", needle.strip().lower())
    if not n:
        return None
    for i, line in enumerate(lines):
        l = re.sub(r"\s+", " ", (line or "").strip().lower())
        if not l:
            continue
        if n == l or n in l or l in n:
            return i
    return None


def extract_dob(text: str, doc_type: DocType = DocType.UNKNOWN, name_hint: Optional[str] = None) -> Optional[str]:
    """
    Prefer explicit DOB labels. Never use dates from issue/validity/billing lines.
    No longer scans the whole OCR blob for the first date (that picked issue dates).
    """
    lines = text.split('\n')
    candidates: List[str] = []

    # 1) Explicit label-first extraction.
    for i, line in enumerate(lines):
        if _DOB_LABEL.search(line):
            for check in [line] + lines[i + 1:i + 2]:
                if not _line_is_dob_candidate(check):
                    continue
                dt = _date_from_line(check)
                if dt:
                    candidates.append(dt)

    # 2) Aadhaar-specific fallback: date just after detected name line.
    if doc_type == DocType.AADHAAR and name_hint:
        ni = _find_line_index(lines, name_hint)
        if ni is not None and ni + 1 < len(lines):
            prox = lines[ni + 1].strip()
            if _line_is_dob_candidate(prox):
                dt = _date_from_line(prox)
                if dt:
                    candidates.append(dt)

    # 3) General fallback (still excluding issue/validity lines).
    for line in lines:
        if not _line_is_dob_candidate(line):
            continue
        dt = _date_from_line(line)
        if dt:
            candidates.append(dt)

    # 4) YOB fallback.
    m = re.search(r'\bYOB\s*[:\-]?\s*(\d{4})\b', text, re.IGNORECASE)
    if m:
        candidates.append(m.group(1))

    for c in candidates:
        if _dob_is_plausible(c):
            return c
    return None


def _norm_gender(raw: str) -> str:
    r = raw.lower().strip()
    if r in ('male', 'पुरुष'):
        return 'Male'
    if r in ('female', 'महिला'):
        return 'Female'
    return raw.title()


def extract_gender(text: str) -> Optional[str]:
    lines = text.split('\n')
    for i, line in enumerate(lines):
        if _GENDER_LABEL.search(line):
            for check in [line] + lines[i + 1:i + 2]:
                m = _GENDER_VAL.search(check)
                if m:
                    return _norm_gender(m.group(0))
    m = _GENDER_VAL.search(text)
    if m:
        return _norm_gender(m.group(0))

    # Typo-tolerant fallback (fast regex only).
    # Example: "Femain" -> Female
    if _GENDER_FEMALE_TYPO.search(text):
        return "Female"
    if _GENDER_MALE_TYPO.search(text):
        return "Male"
    return None


def extract_address(text: str) -> Optional[str]:
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    for i, line in enumerate(lines):
        m = _ADDRESS_LABEL.search(line)
        if m:
            rest = line[m.end():].strip()
            chunk = [rest] if rest else []
            for j in range(1, 5):
                if i + j < len(lines) and lines[i + j]:
                    nxt = lines[i + j]
                    if _NOISE_LINE.search(nxt) and not re.search(r'\d{6}', nxt):
                        break
                    chunk.append(nxt)
                    if len(' '.join(chunk)) > 180:
                        break
            joined = ', '.join(x for x in chunk if x)
            if len(joined) > 10:
                return joined[:500]
    return None


def extract_name(text: str, doc_type: DocType) -> Optional[str]:
    lines = [l.strip() for l in text.split('\n') if l.strip()]

    if doc_type == DocType.AADHAAR:
        n = _extract_aadhaar_name_post_anchor(lines)
        if n:
            return n

    if doc_type in (DocType.AADHAAR, DocType.UNKNOWN):
        n = _extract_name_after_anchor(lines, _AADHAAR_POS_ANCHOR)
        if n:
            return n
        n = _extract_name_before_anchor_line(lines, _AADHAAR_POS_ANCHOR)
        if n:
            return n
    if doc_type in (DocType.PAN, DocType.UNKNOWN):
        n = _extract_name_after_anchor(lines, _PAN_POS_ANCHOR, pan_style=True)
        if n:
            return n

    for i, line in enumerate(lines):
        if _FATHERS_NAME_LINE.match(line):
            continue
        m = _NAME_LABEL.match(line) or _NAME_LABEL_TYPO.match(line)
        if m:
            inline = line[m.end():].strip()
            if inline.lower() in ('name', 'नाम') and i + 1 < len(lines):
                c = lines[i + 1]
                if _is_holder_name_candidate(c):
                    return c.title()
                continue
            candidates = [inline] if inline else []
            if i + 1 < len(lines):
                candidates.append(lines[i + 1])
            for c in candidates:
                if _is_holder_name_candidate(c):
                    return c.title()

    if doc_type == DocType.PAN:
        for i, line in enumerate(lines):
            if _FATHERS_NAME_LINE.match(line):
                continue
            m_nom = re.match(r"^name\s+(.+)$", line, re.I) or re.match(r"^n\s*a\s*m\s*e\s+(.+)$", line, re.I)
            if m_nom:
                rest = m_nom.group(1).strip()
                if len(rest.split()) == 1 and i + 1 < len(lines):
                    nxt = lines[i + 1]
                    if not _FATHERS_NAME_LINE.match(nxt):
                        merged = f"{rest} {nxt}"
                        if _VALID_NAME.match(merged) and not _DATE_RE.search(nxt):
                            return merged.title()
            m = _PAN_NAME_REST.match(line) or _PAN_NAME_REST_TYPO.match(line)
            if m:
                rest = m.group(1).strip()
                if rest.lower() in ('name', 'नाम'):
                    if i + 1 < len(lines) and _is_holder_name_candidate(lines[i + 1]):
                        return lines[i + 1].title()
                    continue
                if _is_holder_name_candidate(rest):
                    return rest.title()
            if re.fullmatch(r'name', line, re.IGNORECASE) and i + 1 < len(lines):
                c = lines[i + 1]
                if _is_holder_name_candidate(c):
                    return c.title()

    if doc_type == DocType.AADHAAR:
        for i, line in enumerate(lines):
            if _FATHERS_NAME_LINE.match(line):
                continue
            if _DOB_LABEL.search(line) or _GENDER_LABEL.search(line):
                for j in (i - 1, i - 2):
                    if j >= 0:
                        candidate = lines[j]
                        if _is_holder_name_candidate(candidate):
                            return candidate.title()
        skip_header = False
        for line in lines:
            if re.search(r'(government|uidai|unique|identification|authority|aadhaar)', line, re.I):
                skip_header = True
                continue
            if not skip_header:
                continue
            if _FATHERS_NAME_LINE.match(line):
                continue
            if (len(line.split()) >= 2
                    and _VALID_NAME.match(line)
                    and not _NOISE_LINE.search(line)
                    and not _DATE_RE.search(line)
                    and not _GENDER_VAL.search(line)):
                return line.title()
        for line in lines:
            if _FATHERS_NAME_LINE.match(line):
                continue
            if _is_holder_name_candidate(line):
                return line.title()

    return None


def _extract_aadhaar_name_above_number(lines: List[str], aadhaar_number: str) -> Optional[str]:
    if not aadhaar_number:
        return None
    idx_num: Optional[int] = None
    compact_target = re.sub(r"\D", "", aadhaar_number)
    for i, line in enumerate(lines):
        compact_line = re.sub(r"\D", "", line)
        if compact_target and compact_target in compact_line:
            idx_num = i
            break
    if idx_num is None:
        return None
    # Closest line above the Aadhaar number first.
    for k in range(idx_num - 1, max(-1, idx_num - 6), -1):
        if k < 0:
            break
        cand = (lines[k] or "").strip()
        if len(cand) < 3:
            continue
        if re.fullmatch(r"[\d\W_]+", cand):
            continue
        if _DATE_RE.search(cand):
            continue
        if _GENDER_VAL.search(cand) or _GENDER_LABEL.search(cand):
            continue
        if _AADHAAR_ADDRESS_FRAG.search(cand):
            continue
        if any(ch.isdigit() for ch in cand):
            continue
        if _NOISE_LINE.search(cand):
            continue
        cleaned = re.sub(r"\s+", " ", cand).strip()
        if not cleaned:
            continue
        return cleaned if re.search(r"[\u0900-\u097F]", cleaned) else cleaned.title()
    return None


def extract_consumer_or_account(text: str) -> Optional[str]:
    m = _ELECTRICITY_CONSUMER_LABEL.search(text)
    if m:
        return m.group(1).strip()
    m = re.search(r'\b(\d{10,14})\b', text)
    if m and not _FULL_AADHAAR_COMPACT.search(text):  # avoid aadhaar
        return m.group(1)
    return None


def _extract_electricity_display_fields(text: str) -> dict:
    out: dict = {}
    m_period = _BILLING_PERIOD_RE.search(text)
    if m_period:
        out["billing_period"] = m_period.group(1).strip()[:80]
    m_amount = _BILLED_AMOUNT_RE.search(text)
    if m_amount:
        out["billed_amount"] = m_amount.group(1).strip()
    m_discom = _DISCOM_NAME_RE.search(text)
    if m_discom:
        out["discom_name"] = m_discom.group(1).strip().title()
    return out


def extract_marksheet_fields(text: str, blocks: Optional[List[TextBlock]] = None) -> dict:
    """
    Placeholder field extractor for upcoming marksheet doc types.
    Phase 2 adds the function body and core roll extraction strategy;
    doc-type wiring is completed in Phase 4.
    """
    out: dict = {}
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    roll_anchor = re.compile(
        r'(roll\s*no|roll\s*number|enrol(?:l)?ment\s*no|enrollment\s*no|'
        r'registration\s*no|regd\.?\s*no|candidate\s*no)',
        re.IGNORECASE,
    )
    for i, line in enumerate(lines):
        if roll_anchor.search(line):
            inline = re.search(r'([A-Z0-9][A-Z0-9\-\s]{4,20})', line.upper())
            if inline:
                cand = re.sub(r"[\s\-]+", "", inline.group(1).upper())
                if re.fullmatch(r"[A-Z0-9]{5,15}", cand):
                    out["roll_number"] = cand
                    break
            if i + 1 < len(lines):
                nxt = re.sub(r"[\s\-]+", "", lines[i + 1].upper())
                if re.fullmatch(r"[A-Z0-9]{5,15}", nxt):
                    out["roll_number"] = nxt
                    break
    if "roll_number" not in out:
        joined = "\n".join(lines[: max(1, len(lines) // 3)])
        for m in re.finditer(r"\b([A-Z0-9]{6,12})\b", joined.upper()):
            token = m.group(1)
            if re.fullmatch(r"(19|20)\d{2}", token):
                continue
            if re.fullmatch(r"\d{10,12}", token):
                continue
            out["roll_number"] = token
            break
    m_year = re.search(r'(?:year\s*of\s*examination|year\s*of\s*passing|exam(?:ination)?\s*year)\s*[:\-]?\s*((?:19|20)\d{2})', text, re.I)
    if m_year:
        out["year_of_passing"] = m_year.group(1)

    m_board = re.search(
        r'(cbse|icse|maharashtra|uttar\s*pradesh|up\s*board|tamil\s*nadu|karnataka|'
        r'kerala|gujarat|rajasthan|bihar|mp\s*board|state\s*board)',
        text,
        re.I,
    )
    if m_board:
        out["board_name"] = m_board.group(1).strip().title()

    m_school = re.search(r'(?:school|institution)\s*[:\-]\s*([A-Za-z0-9\s\.\,\-\&]{3,80})', text, re.I)
    if m_school:
        out["school_name"] = re.sub(r"\s+", " ", m_school.group(1)).strip()

    # Student name: try line after board heading.
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for i, ln in enumerate(lines[:30]):
        if re.search(r'(board|certificate|examination)', ln, re.I):
            if i + 1 < len(lines):
                cand = re.sub(r"[^A-Za-z\s\.]", " ", lines[i + 1]).strip()
                if len(cand.split()) >= 2:
                    out["student_name"] = re.sub(r"\s+", " ", cand).title()
                    break

    # Subject table (lightweight): Subject text + number-like tokens.
    subjects: dict = {}
    if blocks:
        for b in blocks:
            t = (b.text or "").strip()
            if not t:
                continue
            if re.search(r"^[A-Za-z][A-Za-z\s]{2,30}\s+\d{1,3}(?:\s+\d{1,3}){0,3}$", t):
                parts = t.split()
                sub = " ".join(parts[:-1])
                mark = parts[-1]
                if sub and mark.isdigit():
                    subjects[sub.title()] = mark
    if subjects:
        out["subjects"] = subjects
    return out


def extract_passbook_fields(text: str, blocks: Optional[List[TextBlock]] = None) -> dict:
    """
    Placeholder passbook extractor for upcoming doc-type wiring.
    Ensures account number is masked immediately on extraction.
    """
    out: dict = {}
    m_name = re.search(
        r'(?:account\s*holder|name)\s*[:\-]?\s*([A-Za-z][A-Za-z\s\.]{2,64})',
        text,
        re.IGNORECASE,
    )
    if m_name:
        out["account_holder_name"] = re.sub(r"\s+", " ", m_name.group(1)).strip().title()

    m_ifsc = re.search(r"\b([A-Z]{4}0[A-Z0-9]{6})\b", text.upper())
    if m_ifsc:
        out["ifsc"] = m_ifsc.group(1)

    m_bank = re.search(
        r'(state\s*bank\s*of\s*india|hdfc\s*bank|icici\s*bank|axis\s*bank|'
        r'punjab\s*national\s*bank|canara\s*bank|bank\s*of\s*baroda|union\s*bank|'
        r'kotak\s*mahindra|indusind|yes\s*bank|idfc|federal\s*bank)',
        text,
        re.IGNORECASE,
    )
    if m_bank:
        out["bank_name"] = re.sub(r"\s+", " ", m_bank.group(1)).strip().title()

    m_branch = re.search(r'branch\s*[:\-]\s*([A-Za-z0-9\s\.\,\-\&]{2,60})', text, re.IGNORECASE)
    if m_branch:
        out["branch_name"] = re.sub(r"\s+", " ", m_branch.group(1)).strip().title()

    m_type = re.search(r'\b(savings|current|overdraft)\b', text, re.IGNORECASE)
    if m_type:
        out["account_type"] = m_type.group(1).title()

    m_acc = re.search(r'(?:account\s*number|a\/c\s*no\.?)\s*[:\-]?\s*([0-9\-\s]{9,24})', text, re.IGNORECASE)
    if m_acc:
        digits = re.sub(r"\D", "", m_acc.group(1))
        if 9 <= len(digits) <= 18:
            out["account_last4"] = digits[-4:]
            out["account_number_masked"] = ("X" * max(0, len(digits) - 4)) + digits[-4:]
    return out


def detect_doc_type(text: str) -> DocType:
    pan_sig = extract_pan_number(text)
    pan_kw = _PAN_KW.search(text)
    inc_tax = _INCOME_TAX_HINT.search(text)
    vid_present = bool(_VID_LINE.search(text))
    uid_present = bool(
        _FULL_AADHAAR_GROUPS.search(text)
        or _FULL_AADHAAR_COMPACT.search(text)
        or _HIDDEN_AADHAAR.search(text)
    )
    aad_kw = _AADHAAR_KW.search(text)

    # If VID is present (virtual ID region), treat it as Aadhaar in the common
    # Aadhaar-incomplete OCR layouts; PAN signature wins only when it's a true PAN.
    if vid_present and not pan_sig:
        return DocType.AADHAAR

    if pan_sig and (pan_kw or inc_tax):
        return DocType.PAN
    if pan_sig and not uid_present:
        return DocType.PAN

    if _PASSPORT_KW.search(text):
        if extract_passport_number(text.upper()):
            return DocType.PASSPORT
    if _VOTER_KW.search(text):
        if extract_voter_id(text.upper()):
            return DocType.VOTER_ID
    if _MARKSHEET12_KW.search(text):
        return DocType.MARKSHEET_12
    if _MARKSHEET10_KW.search(text):
        return DocType.MARKSHEET_10
    if _BANK_PASSBOOK_KW.search(text):
        return DocType.BANK_PASSBOOK

    if aad_kw and uid_present:
        return DocType.AADHAAR
    if aad_kw and not pan_sig:
        return DocType.AADHAAR
    if pan_kw:
        return DocType.PAN
    if _DL_KW.search(text):
        return DocType.DRIVING_LICENCE
    if _BILL_KW.search(text):
        return DocType.ELECTRICITY_BILL
    if extract_passport_number(text.upper()):
        return DocType.PASSPORT
    if extract_voter_id(text.upper()):
        return DocType.VOTER_ID
    if uid_present:
        return DocType.AADHAAR
    if pan_sig:
        return DocType.PAN
    if re.search(r'^[A-Z]{2}[\s\-]?\d{4,}', text, re.MULTILINE):
        return DocType.DRIVING_LICENCE
    return DocType.UNKNOWN


def extract_fields(ocr_text: str, blocks: Optional[List[TextBlock]] = None) -> ExtractedData:
    text = normalize_ocr_text(ocr_text.strip())
    doc_type = detect_doc_type(text)
    # For Aadhaar, strip VID content so it doesn't pollute name/gender/DOB scans.
    text_for_extract = text
    if doc_type == DocType.AADHAAR:
        text_for_extract = _strip_aadhaar_vid_for_text(text)

    name = extract_name(text_for_extract, doc_type)
    dob = extract_dob(text_for_extract, doc_type=doc_type, name_hint=name)
    gender = extract_gender(text_for_extract)
    address = extract_address(text_for_extract)

    # Aadhaar may omit the explicit "Name:" label; if rules missed, use geometry-based fallback.
    if not name and doc_type == DocType.AADHAAR and blocks:
        name = _extract_aadhaar_name_from_blocks(blocks)

    id_number: Optional[str] = None
    id_last4: Optional[str] = None
    id_masked = False

    if doc_type == DocType.AADHAAR:
        id_number, id_masked, id_last4 = extract_aadhaar_number(text)
        # Main fallback for unlabeled Aadhaar names: nearest valid line above Aadhaar number.
        if not name and id_number:
            lines = [l.strip() for l in text_for_extract.split('\n') if l.strip()]
            name = _extract_aadhaar_name_above_number(lines, id_number)
            if name and not dob:
                dob = extract_dob(text_for_extract, doc_type=doc_type, name_hint=name)
    elif doc_type == DocType.PAN:
        id_number = extract_pan_number(text)
    elif doc_type == DocType.DRIVING_LICENCE:
        id_number = extract_dl_raw(text)
    elif doc_type == DocType.PASSPORT:
        id_number = extract_passport_number(text.upper())
    elif doc_type == DocType.VOTER_ID:
        id_number = extract_voter_id(text.upper())
    elif doc_type == DocType.ELECTRICITY_BILL:
        id_number = extract_consumer_or_account(text)
    elif doc_type in (DocType.MARKSHEET_10, DocType.MARKSHEET_12):
        ms = extract_marksheet_fields(text, blocks=blocks)
        if ms.get("roll_number"):
            id_number = ms.get("roll_number")
    elif doc_type == DocType.BANK_PASSBOOK:
        pb = extract_passbook_fields(text, blocks=blocks)
        id_masked = True
        id_last4 = pb.get("account_last4")
        id_number = None
    else:
        id_number, id_masked, id_last4 = extract_aadhaar_number(text)
        if not id_number and not id_masked:
            id_number = extract_pan_number(text) or extract_passport_number(text.upper()) or extract_voter_id(text.upper())

    if doc_type == DocType.UNKNOWN and id_number:
        if id_number and len(re.sub(r'\D', '', id_number)) == 12:
            doc_type = DocType.AADHAAR
        elif id_number and re.match(r'^[A-Z]{5}\d{4}[A-Z]$', id_number):
            doc_type = DocType.PAN

    raw: dict = {}
    if name:
        raw['name'] = name
    if dob:
        raw['dob'] = dob
    if gender:
        raw['gender'] = gender
    if address:
        raw['address'] = address
    if id_masked:
        raw['id_last4'] = id_last4 or ''
        raw['id_masked'] = 'true'
    elif id_number:
        raw['id_number'] = id_number
    if doc_type == DocType.ELECTRICITY_BILL:
        raw.update(_extract_electricity_display_fields(text))
    if doc_type in (DocType.MARKSHEET_10, DocType.MARKSHEET_12):
        raw.update(extract_marksheet_fields(text, blocks=blocks))
    if doc_type == DocType.BANK_PASSBOOK:
        raw.update(extract_passbook_fields(text, blocks=blocks))

    log.info(
        "Extracted doc=%s name=%r dob=%r id=%r masked=%s",
        doc_type, name, dob, id_number, id_masked,
    )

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


def merge_missing_from_raw_transcript(
    extracted: ExtractedData,
    raw_full_text: str,
    primary_full_text: str,
) -> ExtractedData:
    """Fill only missing name/DOB from raw-variant OCR text (no extra Paddle pass)."""
    if not settings.OCR_EXTRACT_MERGE_RAW:
        return extracted
    if not raw_full_text.strip():
        return extracted
    if raw_full_text.strip() == primary_full_text.strip():
        return extracted
    if extracted.name and extracted.dob:
        return extracted
    alt = extract_fields(raw_full_text)
    updates: dict = {}
    rf = dict(extracted.raw_fields)
    if not extracted.name and alt.name:
        updates["name"] = alt.name
        rf["name"] = alt.name
    if not extracted.dob and alt.dob:
        updates["dob"] = alt.dob
        rf["dob"] = alt.dob
    if not updates:
        return extracted
    return extracted.model_copy(update={**updates, "raw_fields": rf})


def extract_dl_raw(text: str) -> Optional[str]:
    u = re.sub(r'[\s\-]+', '', text.upper())
    m = re.search(r'([A-Z]{2})(\d{2,4})(\d{7,11})', u)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.search(r'([A-Z]{2})(\d{13})', u)
    if m:
        return m.group(1) + m.group(2)
    return None
