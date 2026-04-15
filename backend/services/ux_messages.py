# backend/services/ux_messages.py
"""Plain-language strings for API user_summary and Streamlit (non-technical)."""

MATCH_HIGH_TITLE = "Strong match"
MATCH_HIGH_BODY = (
    "These documents look like the same person based on the fields we could read. "
    "Still use your own checks for anything critical."
)

MATCH_MEDIUM_TITLE = "Possible match"
MATCH_MEDIUM_BODY = (
    "Some fields line up, but there are warnings or missing data. "
    "Review the flags and consider clearer copies or another document."
)

MATCH_LOW_TITLE = "Weak or unclear match"
MATCH_LOW_BODY = (
    "We could not confirm the same person reliably. "
    "Check the flags, retake photos with better lighting, or add more documents."
)

INCONCLUSIVE_TITLE = "Could not fully verify"
INCONCLUSIVE_BODY = (
    "Important information was missing or hard to read, so comparison is limited. "
    "Try again with sharper images."
)

ERROR_INVALID_FILE = "That file could not be opened as an image or PDF. Use JPG, PNG, or PDF under the size limit."
ERROR_OCR_FAILED = "We could not read text from this image. Try better lighting, focus, and fewer reflections."
ERROR_FILE_TOO_LARGE = "File is larger than the allowed upload limit."


def match_summary_for_tier(tier: str, inconclusive: bool) -> str:
    t = (tier or "low").lower()
    if inconclusive:
        return f"{INCONCLUSIVE_TITLE}. {INCONCLUSIVE_BODY}"
    if t == "high":
        return f"{MATCH_HIGH_TITLE}. {MATCH_HIGH_BODY}"
    if t == "medium":
        return f"{MATCH_MEDIUM_TITLE}. {MATCH_MEDIUM_BODY}"
    return f"{MATCH_LOW_TITLE}. {MATCH_LOW_BODY}"
