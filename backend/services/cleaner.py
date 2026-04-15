# backend/services/cleaner.py
# Layout-aware OCR post-processing — zero literal smart-quote chars

import re
import logging
from typing import List, Tuple

from models.schemas import TextBlock

log = logging.getLogger("ocr.cleaner")

# ── UI noise ──────────────────────────────────────────────────────────────────
_NOISE_RE = re.compile(
    r"^(markdown|@?\s*copy\s*code|copy|@|\|+|-{2,}|={2,}|\.{3,}|#{2,})$",
    re.IGNORECASE,
)

# ── Character fixes (all unicode escapes — no literal special chars) ──────────
_CHAR_FIXES: List[Tuple] = [
    (re.compile(u"[\u2018\u2019\u201a\u201b]"),       "'"),
    (re.compile(u"[\u201c\u201d\u201e\u201f]"),       '"'),
    (re.compile(u"[\u2013\u2014]"),                   "-"),
    (re.compile(u"\u2026"),                           "..."),
    (re.compile(r"(?<![a-zA-Z0-9])\|(?![a-zA-Z0-9])", re.ASCII), "I"),
    (re.compile(r" {2,}"),                            " "),
    (re.compile(r"([a-zA-Z]),([a-zA-Z])"),            r"\1, \2"),
    (re.compile(r"([a-z])\.([A-Z])"),                 r"\1. \2"),
    (re.compile(r"\b0([a-zA-Z])"),                    r"O\1"),
]


def _apply_fixes(text: str) -> str:
    for pattern, replacement in _CHAR_FIXES:
        text = pattern.sub(replacement, text)
    return text.strip()


def _is_noise(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    if _NOISE_RE.match(s):
        return True
    if len(s) == 1 and not s.isalnum():
        return True
    if not re.search(r"[a-zA-Z0-9]", s):
        return True
    return False


# ── Parse PaddleOCR result → TextBlock list ───────────────────────────────────
def parse_paddle_result(result, page: int = 0) -> List[TextBlock]:
    blocks: List[TextBlock] = []
    if not result or not result[0]:
        return blocks
    for line in result[0]:
        try:
            box, (text, conf) = line
            text = text.strip()
            if not text:
                continue
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            x, y = min(xs), min(ys)
            w, h = max(xs) - x, max(ys) - y
            blocks.append(TextBlock(
                text=text, x=x, y=y, w=w, h=h,
                confidence=float(conf), page=page,
            ))
        except Exception as e:
            log.warning(f"Skipping malformed OCR line: {e}")
    log.debug(f"Parsed {len(blocks)} blocks (page {page})")
    return blocks


# ── Reading-order sort ────────────────────────────────────────────────────────
def reading_order_sort(blocks: List[TextBlock], line_tol: float = 14) -> List[TextBlock]:
    if not blocks:
        return []
    by_y   = sorted(blocks, key=lambda b: b.y)
    bands: List[List[TextBlock]] = []
    cur   = [by_y[0]]
    for b in by_y[1:]:
        if abs(b.y - cur[-1].y) <= line_tol:
            cur.append(b)
        else:
            bands.append(sorted(cur, key=lambda x: x.x))
            cur = [b]
    bands.append(sorted(cur, key=lambda x: x.x))
    return [b for band in bands for b in band]


# ── Column detection via x-histogram ─────────────────────────────────────────
def detect_columns(blocks: List[TextBlock], img_width: float) -> List[List[TextBlock]]:
    if not blocks or img_width <= 0:
        return [blocks]

    SCALE  = 0.1
    width  = max(1, int(img_width * SCALE))
    cover  = [0] * (width + 2)

    for b in blocks:
        x1 = max(0, int(b.x * SCALE))
        x2 = min(width, int((b.x + b.w) * SCALE))
        for i in range(x1, x2 + 1):
            cover[i] += 1

    mid       = width // 2
    gap_min_w = max(2, int(width * 0.06))
    best_gap  = None
    best_w    = 0

    for i in range(max(0, mid - width // 3), min(width, mid + width // 3)):
        run = 0
        while i + run < width and cover[i + run] == 0:
            run += 1
        if run >= gap_min_w and run > best_w:
            best_w   = run
            best_gap = (i, i + run)

    if best_gap is None:
        log.debug("Single-column layout detected")
        return [reading_order_sort(blocks)]

    gap_mid = (best_gap[0] + best_gap[1]) / 2.0 / SCALE
    left    = [b for b in blocks if (b.x + b.w / 2) <= gap_mid]
    right   = [b for b in blocks if (b.x + b.w / 2) >  gap_mid]
    log.debug(f"2-column layout: gap at x={gap_mid:.0f}, left={len(left)}, right={len(right)}")

    cols = []
    if left:  cols.append(reading_order_sort(left))
    if right: cols.append(reading_order_sort(right))
    return cols if cols else [reading_order_sort(blocks)]


# ── Blocks → line strings ─────────────────────────────────────────────────────
def blocks_to_lines(blocks: List[TextBlock], line_tol: float = 14) -> List[str]:
    if not blocks:
        return []
    sorted_b = sorted(blocks, key=lambda b: b.y)
    lines: List[List[TextBlock]] = []
    cur = [sorted_b[0]]
    for b in sorted_b[1:]:
        if abs(b.y - cur[-1].y) <= line_tol:
            cur.append(b)
        else:
            lines.append(sorted(cur, key=lambda x: x.x))
            cur = [b]
    lines.append(sorted(cur, key=lambda x: x.x))
    return [" ".join(b.text for b in line) for line in lines]


# ── Clean line list ───────────────────────────────────────────────────────────
def clean_lines(lines: List[str]) -> List[str]:
    seen:    set        = set()
    cleaned: List[str] = []
    for line in lines:
        if _is_noise(line):
            continue
        fixed = _apply_fixes(line)
        if not fixed:
            continue
        key = re.sub(r"\s+", " ", fixed.lower()).strip()
        if key in seen:
            log.debug(f"Duplicate removed: {repr(fixed[:50])}")
            continue
        seen.add(key)
        cleaned.append(fixed)
    return cleaned


# ── Full pipeline ─────────────────────────────────────────────────────────────
def process_blocks(
    blocks: List[TextBlock],
    img_width: float,
) -> Tuple[str, List[str]]:
    if not blocks:
        return "", []
    columns  = detect_columns(blocks, img_width)
    sections = []
    for i, col in enumerate(columns):
        raw   = blocks_to_lines(col)
        clean = clean_lines(raw)
        if clean:
            sections.append("\n".join(clean))
            log.debug(f"Column {i+1}: {len(clean)} lines")
    full = "\n\n".join(sections)
    log.info(f"process_blocks: {len(blocks)} blocks → {len(sections)} section(s)")
    return full, sections


# ── Fallback: clean raw string ────────────────────────────────────────────────
def simple_clean(raw: str) -> str:
    return "\n".join(clean_lines(raw.split("\n")))
