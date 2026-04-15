from __future__ import annotations


def badge(label: str, bad: bool) -> str:
    return f'<span class="{"badge-bad" if bad else "badge-ok"}">{"✗" if bad else "✓"} {label}</span>'
