from __future__ import annotations


def verdict_block(v: str) -> str:
    m = {
        "real": ("verdict-real", "✓  AUTHENTIC"),
        "likely_fake": ("verdict-likely", "⚠  SUSPICIOUS"),
        "fake": ("verdict-fake", "✗  FAKE"),
    }
    cls, txt = m.get(v, ("verdict-unk", "?  INCONCLUSIVE"))
    return f'<div class="{cls}">{txt}</div>'


def score_color(s: int) -> str:
    if s <= 25:
        return "#00c896"
    if s <= 55:
        return "#f5a623"
    return "#ff4d4d"
