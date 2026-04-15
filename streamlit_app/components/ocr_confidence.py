from __future__ import annotations

import streamlit as st


def render_ocr_confidence(conf_pct: int) -> None:
    conf_col = "#00c896" if conf_pct >= 80 else "#f5a623" if conf_pct >= 50 else "#ff4d4d"
    st.markdown(
        f'<div style="margin:16px auto 4px;max-width:280px">'
        f'<div style="display:flex;justify-content:space-between;font-family:monospace;font-size:10px;color:#94a3b8;margin-bottom:4px">'
        f'<span>Overall Confidence</span><span style="color:{conf_col}">{conf_pct}%</span></div>'
        f'<div class="conf-bar-bg">'
        f'<div style="background:{conf_col};height:6px;border-radius:4px;width:{conf_pct}%"></div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )
