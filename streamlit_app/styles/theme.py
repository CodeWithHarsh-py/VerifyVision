from __future__ import annotations

import streamlit as st


GLOBAL_CSS = """<style>
[data-testid="stAppViewContainer"]{background:#05080f}
[data-testid="stHeader"]{background:transparent}
section[data-testid="stSidebar"]{background:#080c12;border-right:1px solid #1a2030}
.block-container{padding-top:1.2rem;padding-bottom:2rem;max-width:1140px}
div.stButton > button[kind="primary"],
div.stButton > button[data-testid="baseButton-primary"],
div.stButton > button:disabled,
div.stButton > button[aria-disabled="true"],
div.stButton > button:has(background-color: rgb(220, 53, 69)),
div.stButton > button:has(background-color: #dc3545),
div.stButton > button {
    color: #000000 !important;
    font-weight: 900 !important;
    text-shadow: 0 0 3px rgba(255,255,255,0.8) !important;
}
.hero{background:#0d1117;border:1px solid #1a2030;border-radius:16px;padding:28px 32px;text-align:center;margin-bottom:20px}
.verdict-real{color:#00c896;font-family:monospace;font-weight:900;font-size:26px;letter-spacing:3px}
.verdict-fake{color:#ff4d4d;font-family:monospace;font-weight:900;font-size:26px;letter-spacing:3px}
.verdict-likely{color:#f5a623;font-family:monospace;font-weight:900;font-size:26px;letter-spacing:3px}
.verdict-unk{color:#888;font-family:monospace;font-weight:900;font-size:26px;letter-spacing:3px}
.stat-card{background:#0d1117;border:1px solid #1a2030;border-radius:10px;padding:14px 18px;display:flex;align-items:center;gap:12px}
.stat-icon{font-size:20px}
.stat-val{font-family:monospace;font-size:20px;font-weight:900;color:#f1f5f9}
.stat-lbl{font-family:monospace;font-size:9px;color:#94a3b8;letter-spacing:2px;margin-top:2px}
.fc-wrap{background:#0d1117;border:1px solid #1a2030;border-radius:14px;overflow:hidden;margin-bottom:20px}
.fc-header{padding:14px 20px;border-bottom:1px solid #1a2030;background:#080c12}
.fc-row-verified{border-left:3px solid #00c896;background:#00c89605}
.fc-row-warning{border-left:3px solid #f5a623;background:#f5a62305}
.fc-row-mismatch{border-left:3px solid #ff4d4d;background:#ff4d4d05}
.fc-row-skipped{border-left:3px solid #1e2838;background:transparent}
.badge-verified,.badge-warning,.badge-mismatch,.badge-skipped{padding:2px 8px;border-radius:4px;font-family:monospace;font-size:10px;letter-spacing:1px}
.badge-verified{background:#00c89618;border:1px solid #00c89640;color:#00c896}
.badge-warning{background:#f5a62318;border:1px solid #f5a62340;color:#f5a623}
.badge-mismatch{background:#ff4d4d18;border:1px solid #ff4d4d40;color:#ff4d4d}
.badge-skipped{background:#1e283818;border:1px solid #1e283840;color:#94a3b8}
.val-chip{background:#0a0e16;border:1px solid #1a2030;border-radius:6px;padding:4px 10px;display:inline-block;margin:2px}
.val-chip-label{font-family:monospace;font-size:9px;color:#94a3b8;letter-spacing:1px}
.val-chip-value{font-family:monospace;font-size:12px;color:#e8f0fe;margin-top:1px}
.sim-bar-bg{background:#0a0e16;border-radius:4px;height:5px;flex:1}
.field-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:14px}
.field-chip{background:#080c12;border:1px solid #1a2030;border-radius:8px;padding:8px 12px}
.field-chip-l{font-family:monospace;font-size:9px;color:#94a3b8;letter-spacing:2px;margin-bottom:2px}
.field-chip-v{font-family:monospace;font-size:12px;color:#e8f0fe}
.field-chip-null{font-family:monospace;font-size:12px;color:#64748b;font-style:italic}
.field-chip-masked{font-family:monospace;font-size:12px;color:#f5a623;font-weight:700}
.badge-ok{background:#00c89610;border:1px solid #00c89630;color:#00c896;padding:3px 10px;border-radius:4px;font-family:monospace;font-size:11px}
.badge-bad{background:#ff4d4d10;border:1px solid #ff4d4d30;color:#ff6060;padding:3px 10px;border-radius:4px;font-family:monospace;font-size:11px}
.mismatch-block{background:#ff4d4d08;border:1px solid #ff4d4d28;border-radius:10px;padding:12px 16px;margin-bottom:8px}
.warning-block{background:#f5a62308;border:1px solid #f5a62328;border-radius:10px;padding:12px 16px;margin-bottom:8px}
.blur-reject{background:#ff4d4d0d;border:2px solid #ff4d4d40;border-radius:12px;padding:24px;text-align:center}
.reasoning{background:#060a10;border:1px solid #1a2030;border-radius:8px;padding:12px 16px;font-family:monospace;font-size:12px;color:#4a9eff;line-height:1.8;margin-top:8px}
.log-ok,.log-info,.log-warn,.log-err,.log-dim{font-family:monospace;font-size:11px;line-height:1.9}
.log-ok{color:#00c896}.log-info{color:#4a9eff}.log-warn{color:#f5a623}.log-err{color:#ff6060}.log-dim{color:#64748b}
.conf-bar-bg{background:#1a2030;border-radius:4px;height:6px}
h1,h2,h3{color:#e8f0fe!important} p,li,label{color:#b0b8c4}
</style>"""


def inject_theme() -> None:
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
