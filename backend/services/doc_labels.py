# backend/services/doc_labels.py
"""Display labels for DocType and normalized gender for UI."""
from __future__ import annotations

from models.schemas import DocType

DOC_TYPE_LABELS: dict[str, str] = {
    DocType.AADHAAR.value: "Aadhaar Card",
    DocType.PAN.value: "PAN Card",
    DocType.DRIVING_LICENCE.value: "Driving Licence",
    DocType.PASSPORT.value: "Passport",
    DocType.VOTER_ID.value: "Voter ID (EPIC)",
    DocType.ELECTRICITY_BILL.value: "Electricity Bill",
    DocType.MARKSHEET_10.value: "Class 10 Marksheet",
    DocType.MARKSHEET_12.value: "Class 12 Marksheet",
    DocType.BANK_PASSBOOK.value: "Bank Passbook",
    DocType.UNKNOWN.value: "Unknown",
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
