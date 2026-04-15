# backend/services/alignment_signal.py
"""Text alignment inconsistency from OCR block geometry (soft tamper hint)."""
from __future__ import annotations
import math
from typing import List, Tuple

from models.schemas import TextBlock


def alignment_metrics(blocks: List[TextBlock]) -> Tuple[float, bool]:
    """
    Returns (angle_std_deg, is_inconsistent).
    Groups blocks into horizontal bands; estimates per-line mean y; std of residuals
    approximates baseline jitter / pasted text.
    """
    if not blocks or len(blocks) < 4:
        return 0.0, False

    heights = sorted(max(b.h, 1.0) for b in blocks)
    med_h = heights[len(heights) // 2]
    tol = max(8.0, med_h * 0.35)

    sorted_b = sorted(blocks, key=lambda b: (b.y, b.x))
    lines: List[List[TextBlock]] = []
    cur: List[TextBlock] = []
    last_y = -1e9
    for b in sorted_b:
        cy = b.y + b.h / 2
        if not cur or abs(cy - last_y) <= tol:
            cur.append(b)
            last_y = sum(b2.y + b2.h / 2 for b2 in cur) / len(cur)
        else:
            lines.append(cur)
            cur = [b]
            last_y = cy
    if cur:
        lines.append(cur)

    line_means = []
    for ln in lines:
        ys = [b.y + b.h / 2 for b in ln]
        line_means.append(sum(ys) / len(ys))

    if len(line_means) < 2:
        return 0.0, False

    # Approximate angle: delta y between consecutive lines vs delta x span
    angles = []
    for i in range(len(lines) - 1):
        xs_i = [b.x + b.w / 2 for b in lines[i]]
        xs_j = [b.x + b.w / 2 for b in lines[i + 1]]
        span = (max(xs_i + xs_j) - min(xs_i + xs_j)) + 1e-3
        dy = line_means[i + 1] - line_means[i]
        angles.append(math.degrees(math.atan2(dy, span)))

    mean_a = sum(angles) / len(angles)
    var = sum((a - mean_a) ** 2 for a in angles) / max(len(angles) - 1, 1)
    std_deg = math.sqrt(var)

    from core.config import settings
    inconsistent = std_deg >= settings.ALIGNMENT_ANGLE_STDDEV
    return round(std_deg, 3), inconsistent
