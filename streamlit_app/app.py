# streamlit_app/app.py
import html
import hashlib
import importlib.metadata as _md
from pathlib import Path

import streamlit as st
import requests
import json
from PIL import Image
import time

from utils.formatters import format_doc_type_label, format_gender_display, redact_job_dict
from utils import api_client
from styles.theme import inject_theme

MODELS = ["qwen2.5:7b-instruct", "llama3.2:latest", "mistral:latest", "gemma2:2b", "llama3.1:8b"]


def _dbg_log(location: str, message: str, data: dict, hypothesis_id: str, run_id: str = "pre-fix") -> None:
    log_path = Path(__file__).resolve().parents[1] / "debug-d67cb8.log"
    payload = {
        "sessionId": "d67cb8",
        "runId": run_id,
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data,
        "timestamp": int(time.time() * 1000),
    }
    try:
        with open(log_path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(payload, ensure_ascii=True) + "\n")
    except Exception:
        pass


def _safe_ver(pkg: str) -> str:
    try:
        return _md.version(pkg)
    except Exception:
        return "missing"


# region agent log
_dbg_log(
    location="streamlit_app/app.py:startup",
    message="Requests dependency versions at startup",
    data={
        "requests": _safe_ver("requests"),
        "urllib3": _safe_ver("urllib3"),
        "chardet": _safe_ver("chardet"),
        "charset_normalizer": _safe_ver("charset-normalizer"),
    },
    hypothesis_id="H5",
)
# endregion

st.set_page_config(page_title="DocVerify", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")

inject_theme()
st.markdown(
    """
<style>
[data-testid="stSidebarNav"] { display: none !important; }
</style>
""",
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def verdict_block(v):
    m = {
        "real":        ("verdict-real",   "✓  AUTHENTIC"),
        "likely_fake": ("verdict-likely", "⚠  SUSPICIOUS"),
        "fake":        ("verdict-fake",   "✗  FAKE"),
    }
    cls, txt = m.get(v, ("verdict-unk", "?  INCONCLUSIVE"))
    return f'<div class="{cls}">{txt}</div>'

def score_color(s):
    if s <= 25: return "#00c896"
    if s <= 55: return "#f5a623"
    return "#ff4d4d"

def badge(label, bad):
    return f'<span class="{"badge-bad" if bad else "badge-ok"}">{"✗" if bad else "✓"} {label}</span>'

def field_chip(label, value, masked=False):
    if masked:
        v = f'<div class="field-chip-masked">🔒 {value}</div>'
    elif value:
        v = f'<div class="field-chip-v">{value}</div>'
    else:
        v = f'<div class="field-chip-null">not found</div>'
    return f'<div class="field-chip"><div class="field-chip-l">{label}</div>{v}</div>'

def log_html(logs):
    cls = {"ok":"log-ok","info":"log-info","warn":"log-warn","err":"log-err","dim":"log-dim"}
    return "".join(
        f'<span class="{cls.get(l.get("level","info"),"log-info")}">'
        f'<span style="color:#1e2838">{l.get("ts","")}</span> ▸ {l.get("message","")}</span><br>'
        for l in logs
    )

FIELD_LABELS = {
    "name":        "Full Name",
    "dob":         "Date of Birth",
    "gender":      "Gender",
    "father_name": "Father / S/O",
    "id_note":     "ID Number",
    "address":     "Address",
}

STATUS_CFG = {
    "VERIFIED": ("fc-row-verified", "badge-verified", "✓ VERIFIED"),
    "WARNING":  ("fc-row-warning",  "badge-warning",  "⚠ WARNING"),
    "MISMATCH": ("fc-row-mismatch", "badge-mismatch", "✗ MISMATCH"),
    "SKIPPED":  ("fc-row-skipped",  "badge-skipped",  "— SKIPPED"),
}

VERDICT_MSG = {
    "SAME_PERSON":          ("✓  SAME PERSON CONFIRMED",           "#00c896"),
    "LIKELY_SAME_PERSON":   ("~  LIKELY SAME PERSON (partial data)","#f5a623"),
    "MISMATCH_DETECTED":    ("✗  IDENTITY MISMATCH DETECTED",       "#ff4d4d"),
    "PARTIAL_MATCH":        ("~  PARTIAL MATCH — REVIEW MANUALLY",  "#f5a623"),
    "INSUFFICIENT_DATA":    ("?  INSUFFICIENT DATA TO COMPARE",     "#888888"),
    "UNKNOWN":              ("?  COMPARISON NOT PERFORMED",         "#888888"),
}

def _comparison_row_html(field: str, res: dict, display_label: str = None) -> str:
    if not isinstance(res, dict):
        return ""
    row_cls, badge_cls, badge_txt = STATUS_CFG.get(res.get("status", "SKIPPED"), STATUS_CFG["SKIPPED"])
    sim = res.get("similarity")
    values = res.get("values", {})
    note = res.get("note", "") or ""
    label = display_label or FIELD_LABELS.get(field, field.replace("_", " ").title())
    chips = ""
    for doc_type, val in values.items():
        chip_lbl = format_doc_type_label(str(doc_type))
        disp_val = format_gender_display(val) if field == "gender" else (val if val not in (None, "") else "—")
        chips += (
            f'<div class="val-chip">'
            f'<div class="val-chip-label">{chip_lbl}</div>'
            f'<div class="val-chip-value">{disp_val}</div>'
            f'</div>'
        )
    sim_bar = ""
    if sim is not None:
        pct = int(float(sim) * 100)
        bar_color = "#00c896" if pct >= 85 else "#f5a623" if pct >= 60 else "#ff4d4d"
        sim_bar = (
            f'<div style="display:flex;align-items:center;gap:8px;margin-top:6px">'
            f'<div class="sim-bar-bg" style="flex:1">'
            f'<div style="background:{bar_color};height:5px;border-radius:4px;width:{pct}%"></div>'
            f'</div>'
            f'<span style="font-family:monospace;font-size:11px;color:{bar_color}">{pct}%</span>'
            f'</div>'
        )
    note_html = (
        f'<div style="font-family:monospace;font-size:11px;color:#94a3b8;margin-top:5px;font-style:italic">{note}</div>'
        if note else ""
    )
    return (
        f'<div class="{row_cls}" style="padding:14px 20px">'
        f'<div style="display:flex;align-items:flex-start;justify-content:space-between;gap:16px">'
        f'<div style="flex:1">'
        f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:6px">'
        f'<span style="font-family:monospace;font-size:13px;font-weight:700;color:#c8d8e8">{label}</span>'
        f'<span class="{badge_cls}">{badge_txt}</span>'
        f'</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:4px">{chips}</div>'
        f'{sim_bar}{note_html}'
        f'</div></div></div>'
        f'<div style="border-bottom:1px solid #0f1520"></div>'
    )


def render_documents_summary_table(results: list):
    """One row per document: type, extracted fields, validation hint — above detail cards."""
    if not results:
        return
    body = ""
    for idx, result in enumerate(results):
        ext = result.get("extracted") or {}
        val = result.get("validation") or {}
        fraud = result.get("fraud") or {}
        blur = result.get("blur_rejected", False)
        fname = html.escape(f"Document {idx + 1}")
        dtype = html.escape(format_doc_type_label(str(result.get("doc_type") or "unknown")))
        name = html.escape(str(ext.get("name") or "—"))
        dob = html.escape(str(ext.get("dob") or "—"))
        if ext.get("id_masked"):
            id_disp = html.escape(f"XXXX {ext.get('id_last4') or '????'}")
        else:
            id_disp = html.escape(str(ext.get("id_number") or "—"))
        score = int(fraud.get("score", 0))
        verdict = str(fraud.get("verdict", "—")).replace("_", " ")
        v_clr = "#00c896" if verdict.lower() == "real" else "#f5a623" if "likely" in verdict.lower() else "#ff4d4d" if verdict.lower() == "fake" else "#94a3b8"
        fmt_ok = val.get("format_valid")
        if blur:
            id_hint = '<span style="color:#ff6060">Blur reject</span>'
        elif fmt_ok is True:
            id_hint = '<span style="color:#00c896">Format OK</span>'
        elif fmt_ok is False:
            id_hint = '<span style="color:#ff6060">Format issue</span>'
        else:
            id_hint = '<span style="color:#94a3b8">—</span>'
        body += (
            f'<tr style="border-bottom:1px solid #1a2030">'
            f'<td style="padding:10px 8px;font-family:monospace;font-size:12px;color:#94a3b8">{idx + 1}</td>'
            f'<td style="padding:10px 8px;font-size:12px;color:#c8d8e8;max-width:180px;word-break:break-all">{fname}</td>'
            f'<td style="padding:10px 8px;font-size:12px;color:#e8f0fe">{dtype}</td>'
            f'<td style="padding:10px 8px;font-size:12px;color:#e8f0fe;max-width:200px">{name}</td>'
            f'<td style="padding:10px 8px;font-size:12px;color:#e8f0fe;white-space:nowrap">{dob}</td>'
            f'<td style="padding:10px 8px;font-size:11px;color:#cbd5e1;max-width:140px;word-break:break-all">{id_disp}</td>'
            f'<td style="padding:10px 8px;font-size:12px;color:#f5a623">{score}/100</td>'
            f'<td style="padding:10px 8px;font-size:12px;color:{v_clr};white-space:nowrap">{html.escape(verdict)}</td>'
            f'<td style="padding:10px 8px;font-size:11px">{id_hint}</td>'
            f'</tr>'
        )
    st.markdown(
        f'<div style="overflow-x:auto;margin-bottom:16px">'
        f'<div style="font-family:monospace;font-size:10px;color:#94a3b8;letter-spacing:2px;margin-bottom:8px">DOCUMENT SUMMARY</div>'
        f'<table style="width:100%;border-collapse:collapse;background:#0d1117;border:1px solid #1a2030;border-radius:8px">'
        f'<thead><tr style="background:#080c12;text-align:left">'
        f'<th style="padding:10px 8px;font-family:monospace;font-size:10px;color:#94a3b8">#</th>'
        f'<th style="padding:10px 8px;font-family:monospace;font-size:10px;color:#94a3b8">File</th>'
        f'<th style="padding:10px 8px;font-family:monospace;font-size:10px;color:#94a3b8">Type</th>'
        f'<th style="padding:10px 8px;font-family:monospace;font-size:10px;color:#94a3b8">Name</th>'
        f'<th style="padding:10px 8px;font-family:monospace;font-size:10px;color:#94a3b8">DOB</th>'
        f'<th style="padding:10px 8px;font-family:monospace;font-size:10px;color:#94a3b8">ID</th>'
        f'<th style="padding:10px 8px;font-family:monospace;font-size:10px;color:#94a3b8">Fraud</th>'
        f'<th style="padding:10px 8px;font-family:monospace;font-size:10px;color:#94a3b8">Verdict</th>'
        f'<th style="padding:10px 8px;font-family:monospace;font-size:10px;color:#94a3b8">ID check</th>'
        f'</tr></thead><tbody>{body}</tbody></table></div>',
        unsafe_allow_html=True,
    )


def render_field_comparison(comparison: dict):
    if not comparison:
        return
    rows_html = ""
    if "aggregate" in comparison:
        agg = comparison.get("aggregate") or {}
        for field, entries in agg.items():
            if not isinstance(entries, list):
                continue
            for ent in entries:
                pair = ent.get("pair") or []
                detail = ent.get("detail") or {}
                label_suffix = f" (docs {pair[0]+1}↔{pair[1]+1})" if len(pair) == 2 else ""
                fh = FIELD_LABELS.get(field, field.replace("_", " ").title()) + label_suffix
                rows_html += _comparison_row_html(field, detail, display_label=fh)
    else:
        for field, res in comparison.items():
            rows_html += _comparison_row_html(field, res if isinstance(res, dict) else {})

    st.markdown(
        f'<div class="fc-wrap">'
        f'<div class="fc-header">'
        f'<span style="font-family:monospace;font-weight:700;font-size:14px;color:#e8f0fe">Field-by-Field Comparison</span>'
        f'<br><span style="font-family:monospace;font-size:10px;color:#94a3b8">Cross-document analysis (RapidFuzz + normalization)</span>'
        f'</div>'
        f'<div>{rows_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_attribute_comparison_grid(results: list):
    """One clean grid: rows=attributes, columns=uploaded documents."""
    if not results:
        return

    # Column labels: prefer doc_type, but keep them unique if multiple docs share the same type.
    seen_types = {}
    col_labels = []
    for idx, r in enumerate(results):
        dtype = format_doc_type_label(str(r.get("doc_type") or "unknown"))
        seen_types[dtype] = seen_types.get(dtype, 0) + 1
        suffix = f" #{seen_types[dtype]}" if seen_types[dtype] > 1 else ""
        col_labels.append(f"{dtype}{suffix} · Doc {idx + 1}")

    def esc(v):
        return html.escape(str(v)) if v is not None else "—"

    def id_display(r: dict) -> str:
        ext = r.get("extracted") or {}
        if ext.get("id_masked"):
            last4 = ext.get("id_last4") or "????"
            return f"XXXX XXXX {last4}"
        return ext.get("id_number") or "—"

    def edited_display(r: dict) -> str:
        adv = r.get("adv_forensics") or {}
        ran = r.get("adv_forensics_ran", True)
        if not ran:
            return "Not evaluated"
        if adv.get("is_manipulated"):
            return "Possible edited (CV)"
        return "No edit signal"

    def fraud_display(r: dict) -> str:
        f = r.get("fraud") or {}
        score = f.get("score", 0)
        verdict = str(f.get("verdict") or "inconclusive")
        verdict = verdict.replace("_", " ").upper()
        return f"{score}/100 · {verdict}"

    # Build table
    attrs = [
        ("Name", lambda r: (r.get("extracted") or {}).get("name")),
        ("DOB", lambda r: (r.get("extracted") or {}).get("dob")),
        ("Gender", lambda r: (r.get("extracted") or {}).get("gender")),
        ("Address", lambda r: (r.get("extracted") or {}).get("address") or (r.get("extracted") or {}).get("raw_fields", {}).get("address")),
        ("ID", id_display),
        ("Fraud / Risk", fraud_display),
        ("Edited / Fake Signal", edited_display),
    ]

    header = "".join(f"<th style='padding:10px 8px;text-align:left'>{esc(lbl)}</th>" for lbl in col_labels)
    rows = ""
    for attr_label, fn in attrs:
        cells = []
        for r in results:
            cells.append(
                f"<td style='padding:10px 8px;max-width:240px;word-break:break-word'>{esc(fn(r))}</td>"
            )
        rows += (
            f"<tr style='border-bottom:1px solid #1a2030'>"
            f"<td style='padding:10px 8px;white-space:nowrap;font-family:monospace;color:#94a3b8'>{esc(attr_label)}</td>"
            f"{''.join(cells)}"
            f"</tr>"
        )

    grid_html = (
        "<div class='fc-wrap'>"
        "<div class='fc-header'>"
        "<span style='font-family:monospace;font-weight:700;font-size:14px;color:#e8f0fe'>Comparison Grid</span>"
        "<br><span style='font-family:monospace;font-size:10px;color:#94a3b8'>One row per attribute · all documents side-by-side</span>"
        "</div>"
        f"<div style='overflow-x:auto'>"
        "<table style='width:100%;border-collapse:collapse;background:#0d1117;border-top:1px solid #1a2030'>"
        f"<thead><tr style='background:#080c12'><th style='padding:10px 8px;width:160px'></th>{header}</tr></thead>"
        f"<tbody>{rows}</tbody>"
        "</table>"
        "</div>"
        "</div>"
    )
    st.markdown(grid_html, unsafe_allow_html=True)

def render_document_card(result: dict, idx: int):
    fname    = f"Document {idx+1}"
    dup_idx = result.get("duplicate_of_index")
    if dup_idx is not None:
        st.caption(f"Duplicate of document {dup_idx + 1} — same file bytes")
    file_err = result.get("file_read_error") or ""
    file_err_l = str(file_err).lower()
    rejected = result.get("blur_rejected", False)
    score    = (result.get("fraud") or {}).get("score", 0)
    verdict  = (result.get("fraud") or {}).get("verdict", "inconclusive")
    ext      = result.get("extracted") or {}
    f_       = result.get("forensics") or {}
    val      = result.get("validation") or {}
    fraud    = result.get("fraud") or {}
    doc_type = format_doc_type_label(result.get("doc_type") or "unknown")
    ms       = result.get("processing_ms", 0)
    conf     = int((result.get("ocr_confidence") or 0)*100)
    reasoning= result.get("llm_reasoning","")
    id_masked= ext.get("id_masked", False)
    id_last4 = ext.get("id_last4")
    raw      = ext.get("raw_fields", {})

    # Reason badges (compact): Unsupported | Blur | Low OCR | Algorithm Fail
    badge_labels: list[str] = []
    if file_err and ("not supported" in file_err_l or "unsupported" in file_err_l):
        badge_labels.append("Unsupported")
    if rejected:
        badge_labels.append("Blur")

    errs_l = " ".join(result.get("errors") or []).lower()
    ocr_conf = float(result.get("ocr_confidence") or 0.0)
    if (not file_err) and (not rejected) and (ocr_conf < 0.45 or "could not read text" in errs_l):
        badge_labels.append("Low OCR")

    algo_applied = bool(val.get("algorithm_applied"))
    algo_result = str(val.get("algorithm_result") or "").upper()
    if algo_applied and algo_result == "FAIL":
        badge_labels.append("Algorithm Fail")

    badges_html = " ".join(badge(lbl, True) for lbl in dict.fromkeys(badge_labels))

    sc = score_color(score)
    unsupported = bool(file_err) and ("not supported" in file_err_l or "unsupported" in file_err_l)
    icon = "🚫" if (unsupported or rejected) else "🔒" if id_masked else "📄"

    v_map = {"real":"✓ AUTHENTIC","likely_fake":"⚠ SUSPICIOUS","fake":"✗ FAKE","inconclusive":"? REVIEW"}
    v_col = {"real":"#00c896","likely_fake":"#f5a623","fake":"#ff4d4d","inconclusive":"#888888"}
    v_txt = v_map.get(verdict, "? INCONCLUSIVE")
    v_clr = v_col.get(verdict, "#888")

    with st.expander(f"{icon} Doc {idx+1}: {fname}  ·  {doc_type}  ·  score {score}/100", expanded=(idx==0)):
        if badges_html:
            st.markdown(
                f'<div style="display:flex;gap:6px;flex-wrap:wrap;margin:8px 0">{badges_html}</div>',
                unsafe_allow_html=True,
            )

        if file_err:
            st.error(file_err)
            return

        if rejected:
            reason = (result.get("errors") or ["Image too blurry"])[0]
            st.markdown(f'<div class="blur-reject">'
                        f'<div style="font-size:40px;margin-bottom:10px">📷</div>'
                        f'<div style="color:#ff4d4d;font-family:monospace;font-weight:700;font-size:15px;margin-bottom:8px">IMAGE REJECTED — TOO BLURRY</div>'
                        f'<div style="color:#7a8090;font-family:monospace;font-size:12px;max-width:480px;margin:0 auto">{reason}</div>'
                        f'<div style="color:#334;font-family:monospace;font-size:11px;margin-top:8px">Blur score: {result.get("blur_score",0):.1f} (min required: 80)</div>'
                        f'</div>', unsafe_allow_html=True)
            return

        # Masked ID banner
        if id_masked:
            masked_lbl = "MASKED AADHAAR"
            masked_msg = f"Card shows <strong>XXXX XXXX {id_last4 or '????'}  </strong>(privacy-protected). Checksum cannot be verified."
            if str(result.get("doc_type") or "") == "bank_passbook":
                masked_lbl = "MASKED ACCOUNT NUMBER"
                masked_msg = f"Account shown as masked ending in <strong>{id_last4 or '????'}</strong>."
            st.markdown(
                f'<div style="background:#f5a62310;border:1px solid #f5a62340;border-radius:8px;'
                f'padding:10px 16px;margin-bottom:14px;font-family:monospace;font-size:12px;color:#f5a623">'
                f'🔒 {masked_lbl} — {masked_msg}</div>',
                unsafe_allow_html=True)
        if f_.get("is_screenshot", False):
            st.markdown(
                '<div class="warning-block" style="margin-bottom:12px;">'
                '<div style="font-family:monospace;font-size:12px;color:#f5a623;">'
                'Possible screenshot — verify original document. '
                'Verification continued as a soft risk signal.'
                '</div></div>',
                unsafe_allow_html=True,
            )

        left, right = st.columns([1,1])

        with left:
            # Score + verdict
            st.markdown(
                f'<div style="text-align:center;padding:16px 0 10px">'
                f'<div style="font-family:monospace;font-size:48px;font-weight:900;color:{sc};line-height:1">{score}</div>'
                f'<div style="font-family:monospace;font-size:9px;color:#94a3b8;letter-spacing:3px;margin:4px 0 8px">FRAUD SCORE / 100</div>'
                f'<span style="color:{v_clr};background:{v_clr}18;border:1px solid {v_clr}40;'
                f'padding:4px 14px;border-radius:6px;font-family:monospace;font-weight:800;font-size:11px;letter-spacing:2px">'
                f'{v_txt}</span></div>',
                unsafe_allow_html=True)

            st.markdown('<div style="font-family:monospace;font-size:10px;color:#94a3b8;letter-spacing:2px;margin:10px 0 8px">EXTRACTED FIELDS</div>', unsafe_allow_html=True)

            id_val   = f"XXXX XXXX {id_last4 or '????'}" if id_masked else ext.get("id_number")
            id_mask  = id_masked

            st.markdown(
                '<div class="field-grid">' +
                field_chip("NAME",       ext.get("name")) +
                field_chip("DOB",        ext.get("dob")) +
                field_chip("GENDER",     ext.get("gender")) +
                field_chip("ID NUMBER",  id_val, masked=id_mask) +
                field_chip("FATHER/S/O", raw.get("father_name")) +
                field_chip("PHONE",      raw.get("phone")) +
                (field_chip("DL CLASS",     raw.get("dl_class"))          if raw.get("dl_class")          else "") +
                (field_chip("VALIDITY",     raw.get("validity"))           if raw.get("validity")           else "") +
                (field_chip("ISSUING AUTH", raw.get("issuing_authority"))  if raw.get("issuing_authority")  else "") +
                '</div>', unsafe_allow_html=True)

            # Address separately (wider)
            addr_show = ext.get("address") or raw.get("address")
            if addr_show:
                st.markdown(
                    f'<div class="field-chip" style="margin-bottom:10px">'
                    f'<div class="field-chip-l">ADDRESS</div>'
                    f'<div class="field-chip-v" style="font-size:11px;line-height:1.6">{addr_show}</div>'
                    f'</div>', unsafe_allow_html=True)

            if reasoning:
                st.markdown('<div style="font-family:monospace;font-size:10px;color:#94a3b8;letter-spacing:2px;margin-top:8px">LLM REASONING</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="reasoning">💬 {reasoning}</div>', unsafe_allow_html=True)

        with right:
            # Validation
            st.markdown('<div style="font-family:monospace;font-size:10px;color:#94a3b8;letter-spacing:2px;margin-bottom:8px">ID VALIDATION</div>', unsafe_allow_html=True)
            algo_applied = bool(val.get("algorithm_applied"))
            algo_result = val.get("algorithm_result") or "N/A"
            st.caption(
                f"Algorithm: {'Applied' if algo_applied else 'Skipped'} · Result: {algo_result}"
            )
            if id_masked:
                st.markdown('<div style="color:#f5a623;font-family:monospace;font-size:12px;margin-bottom:8px">· Masked Aadhaar — checksum skipped</div>', unsafe_allow_html=True)
            else:
                fmt = val.get("format_message","")
                chk = val.get("checksum_message","")
                if fmt:
                    ok = val.get("format_valid")
                    c  = "#00c896" if ok else "#ff6060" if ok is False else "#94a3b8"
                    ic = "✓" if ok else "✗" if ok is False else "·"
                    st.markdown(f'<div style="color:{c};font-family:monospace;font-size:12px;margin-bottom:4px">{ic} {fmt}</div>', unsafe_allow_html=True)
                if chk and "not applicable" not in chk.lower():
                    ok = val.get("checksum_valid")
                    c  = "#00c896" if ok else "#ff6060" if ok is False else "#94a3b8"
                    ic = "✓" if ok else "✗" if ok is False else "·"
                    st.markdown(f'<div style="color:{c};font-family:monospace;font-size:12px;margin-bottom:10px">{ic} {chk}</div>', unsafe_allow_html=True)

            # Basic + Advanced Forensics
            st.markdown('<div style="font-family:monospace;font-size:10px;color:#94a3b8;letter-spacing:2px;margin-bottom:8px">IMAGE FORENSICS</div>', unsafe_allow_html=True)
            st.markdown(
                badge("BLUR",       f_.get("is_blurry",False)) + " " +
                badge("SCREENSHOT", f_.get("is_screenshot",False)) + " " +
                badge("TAMPERED",   f_.get("is_tampered",False)) + " " +
                badge("COMPRESSED", f_.get("is_compressed",False)) + " " +
                badge("ALIGN_OFF",  f_.get("alignment_inconsistent",False)),
                unsafe_allow_html=True)

            m1,m2 = st.columns(2)
            with m1:
                st.metric("Blur",      f'{f_.get("blur_score",0):.0f}', help="≥80 = sharp")
                st.metric("DCT",       f'{f_.get("dct_noise",0):.2f}',  help="<12 = ok")
            with m2:
                st.metric("Uniformity",f'{f_.get("uniformity",0):.3f}', help="<0.85 = ok")
                st.metric("Edge var.", f'{f_.get("edge_variance",0):.0f}',help=">0.15 = ok")

            # Advanced OpenCV forensics (✓/✗ here meant "no anomaly" vs "suspicious" — labels below clarify)
            adv = result.get("adv_forensics") or {}
            adv_ran = result.get("adv_forensics_ran", True)
            if not adv_ran:
                st.markdown(
                    '<div style="font-family:monospace;font-size:10px;color:#94a3b8;letter-spacing:2px;margin:10px 0 6px">'
                    'ADVANCED CV FORENSICS (ELA · CLONE · NOISE · FFT · EXIF)</div>',
                    unsafe_allow_html=True)
                st.caption("Skipped — fast mode, cache hit, or early exit (no ELA/clone/FFT run).")
            else:
                is_manip    = adv.get("is_manipulated", False)
                manip_flags = adv.get("manipulation_flags", [])
                adv_col     = "#ff4d4d" if is_manip else "#00c896"
                adv_label   = "MANIPULATION DETECTED" if is_manip else "No manipulation detected"
                adv_icon    = "✗" if is_manip else "✓"
                st.markdown(
                    '<div style="font-family:monospace;font-size:10px;color:#94a3b8;letter-spacing:2px;margin:10px 0 6px">'
                    'ADVANCED CV FORENSICS (ELA · CLONE · NOISE · FFT · EXIF)</div>',
                    unsafe_allow_html=True)
                st.caption("Tiles: **No signal** = detector did not flag; **Flagged** = possible splice/edit signal (review).")
                st.markdown(
                    f'<div style="background:{adv_col}10;border:1px solid {adv_col}30;border-radius:8px;padding:10px 14px">'
                    f'<span style="color:{adv_col};font-family:monospace;font-size:12px;font-weight:700">{adv_icon} {adv_label}</span>',
                    unsafe_allow_html=True)
                for mf in manip_flags[:3]:
                    st.markdown(
                        f'<div style="font-family:monospace;font-size:11px;color:#f5a623;'
                        f'margin-top:5px;padding-left:10px;border-left:2px solid #f5a62340">{mf}</div>',
                        unsafe_allow_html=True)
                if adv.get("edit_software"):
                    st.markdown(
                        f'<div style="font-family:monospace;font-size:11px;color:#ff6060;margin-top:4px">'
                        f'⚠ Edited with: {adv["edit_software"]}</div>',
                        unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
                adv_cols = st.columns(5)
                for ci, (lbl, key, sub) in enumerate([
                    ("ELA",   "ela_suspicious",   "re-compress diff"),
                    ("Clone", "clone_suspicious",  "copy-paste"),
                    ("Noise", "noise_suspicious",  "splice"),
                    ("FFT",   "fft_suspicious",    "freq patterns"),
                    ("EXIF",  "exif_suspicious",   "metadata"),
                ]):
                    with adv_cols[ci]:
                        bad = adv.get(key, False)
                        clr = "#ff4d4d" if bad else "#64748b"
                        tile_top = "Flagged" if bad else "No signal"
                        st.markdown(
                            f'<div style="background:#0a0e16;border:1px solid {clr}40;border-radius:6px;'
                            f'padding:8px 4px;text-align:center">'
                            f'<div style="font-family:monospace;font-size:11px;color:{clr};font-weight:700">{tile_top}</div>'
                            f'<div style="font-family:monospace;font-size:9px;color:#94a3b8;margin-top:2px">{lbl}</div>'
                            f'<div style="font-family:monospace;font-size:8px;color:#64748b">{sub}</div>'
                            f'</div>',
                            unsafe_allow_html=True)

            # Fraud analysis
            st.markdown('<div style="font-family:monospace;font-size:10px;color:#94a3b8;letter-spacing:2px;margin-top:10px;margin-bottom:8px">FRAUD ANALYSIS</div>', unsafe_allow_html=True)
            for r in (fraud.get("reasons") or []):
                if "No issues" in r:
                    clr, bdr = "#00c896", "#00c89640"
                elif "MASKED" in r:
                    clr, bdr = "#f5a623", "#f5a62340"
                else:
                    clr, bdr = "#f5a623", "#f5a62340"
                st.markdown(
                    f'<div style="font-family:monospace;font-size:11px;color:{clr};'
                    f'padding:5px 10px;border-left:2px solid {bdr};margin-bottom:4px;line-height:1.6">{r}</div>',
                    unsafe_allow_html=True)

            # Score breakdown
            bd = fraud.get("breakdown",{})
            if bd:
                st.markdown('<div style="font-family:monospace;font-size:10px;color:#94a3b8;letter-spacing:2px;margin-top:10px;margin-bottom:8px">SCORE BREAKDOWN</div>', unsafe_allow_html=True)
                bd_c = st.columns(len(bd))
                for i,(k,v) in enumerate(bd.items()):
                    with bd_c[i]:
                        st.markdown(
                            f'<div style="background:#0a0e16;border:1px solid #1a2030;border-radius:8px;padding:8px;text-align:center">'
                            f'<div style="font-family:monospace;font-size:18px;font-weight:900;color:#f5a623">+{v}</div>'
                            f'<div style="font-family:monospace;font-size:8px;color:#94a3b8;letter-spacing:1px;margin-top:2px">{k.replace("_"," ").upper()}</div>'
                            f'</div>', unsafe_allow_html=True)

            if val.get("logical_message"):
                st.caption(f"Logical: {val.get('logical_message')}")
            rs = result.get("risk_signals") or {}
            if rs.get("hard") or rs.get("soft"):
                st.markdown("**Risk signals (flag-only)**")
                for h in rs.get("hard", []):
                    st.markdown(f'<span style="color:#ff6060;font-family:monospace;font-size:11px">{h}</span>', unsafe_allow_html=True)
                for s in rs.get("soft", []):
                    st.markdown(f'<span style="color:#f5a623;font-family:monospace;font-size:11px">{s}</span>', unsafe_allow_html=True)
            fcmap = result.get("field_confidence") or {}
            if fcmap:
                with st.expander("Field confidence"):
                    for fk, fv in fcmap.items():
                        if isinstance(fv, dict):
                            st.write(f"**{fk}** — {fv.get('status')} ({int((fv.get('confidence') or 0)*100)}%): {fv.get('reason','')}")

            tm = (result.get("step_timings_ms") or {})
            if tm:
                st.caption(
                    f"Timings: blur {tm.get('blur_ms',0)}ms · ocr {tm.get('ocr_ms',0)}ms · "
                    f"extract {tm.get('extract_ms',0)}ms · forensics {tm.get('forensics_ms',0)}ms · "
                    f"validate {tm.get('validate_ms',0)}ms · score {tm.get('score_ms',0)}ms"
                )
            if result.get("extraction_source"):
                st.caption(f"Extraction: {result.get('extraction_source')}")

        errs = result.get("errors",[])
        if errs:
            st.warning(f"⚠ {len(errs)} error(s): {'; '.join(errs)}")

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    model = st.selectbox("Ollama Model", MODELS, index=0)
    lang  = st.selectbox("OCR Language", ["en","hi"], index=0)
    st.markdown("---")
    st.markdown("### Ollama")
    if st.button("Clear result cache", width="stretch"):
        try:
            r = api_client.clear_result_cache()
            if r.status_code == 200:
                st.success(f"Cleared {r.json().get('cleared_files', 0)} cache file(s)")
            else:
                st.warning(r.text)
        except Exception as ex:
            st.error(str(ex))
    if st.button("Check Status", width="stretch"):
        try:
            r = api_client.ollama_status(model)
            if r.get("running") and r.get("model_ok"):
                st.success("Active")
            elif r.get("running"):
                st.warning("Unavailable")
            else:
                st.error("Unavailable")
        except:
            st.error("Backend offline")
    st.markdown("---")
    st.markdown("""<div style="font-family:monospace;font-size:10px;color:#94a3b8;line-height:2.2">
<span style="color:#cbd5e1">PIPELINE</span><br>
1 · Blur gate<br>
2 · OCR (tiered + retry)<br>
3 · Rule extraction (hybrid LLM optional — off by default)<br>
4 · Image forensics + alignment<br>
5 · Layered validation + fraud flags<br>
6 · Multi-doc fuzzy match<br><br>
<span style="color:#cbd5e1">ID FORMATS</span><br>
<span style="color:#00c896">Full Aadhaar</span>: 4-4-4 (12 digits)<br>
<span style="color:#f5a623">Masked Aadhaar</span>: XXXX XXXX 1234<br>
<span style="color:#4a9eff">PAN</span>: ABCDE1234F<br>
<span style="color:#a78bfa">DL</span>: MH-YYYY-XXXXXXX<br>
<span style="color:#34d399">Voter ID</span>: ABC1234567<br>
</div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# HEADER + HEALTH
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="display:flex;align-items:center;gap:14px;margin-bottom:24px;padding-bottom:18px;border-bottom:1px solid #1a2030">
  <span style="font-size:32px">🛡️</span>
  <div>
    <div style="font-family:monospace;font-weight:900;font-size:20px;color:#e8f0fe;letter-spacing:1px">DocVerify</div>
    <div style="font-family:monospace;font-size:10px;color:#94a3b8;letter-spacing:3px">RULES-FIRST OCR → FORENSICS → LAYERED VALIDATION → FUZZY MATCH → FLAG OUTPUT</div>
  </div>
</div>""", unsafe_allow_html=True)

try:
    h = api_client.health()
    st.success(f"Backend online — {h.get('app')} v{h.get('version')}", icon="✅")
except:
    st.error("Backend offline. Run: `cd backend && uvicorn main:app --reload --port 8000`")
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# UPLOAD
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("### 📤 Upload Documents")
st.caption("Upload supported documents for verification and optional cross-document matching.")

uploaded = st.file_uploader(
    "Drop images or PDFs", type=["jpg","jpeg","png","bmp","tiff","webp","pdf"],
    accept_multiple_files=True, label_visibility="collapsed",
)

run_btn = False
if uploaded:
    cols = st.columns(min(len(uploaded), 4))
    for i, f in enumerate(uploaded):
        with cols[i % 4]:
            if f.type.startswith("image/"):
                st.image(Image.open(f), caption=f"Document {i+1}", width="stretch")
                f.seek(0)
            else:
                st.markdown(f'<div style="background:#0d1117;border:1px solid #1a2030;border-radius:8px;'
                            f'padding:28px;text-align:center"><div style="font-size:28px">📄</div>'
                            f'<div style="font-family:monospace;font-size:10px;color:#94a3b8;margin-top:6px">Document {i+1}</div></div>',
                            unsafe_allow_html=True)

    # ── Precheck gate (wrong input -> reupload) ──────────────────────────
    precheck_sig = hashlib.sha256(
        "|".join(f"{f.name}:{getattr(f,'size',0)}:{f.type or ''}" for f in uploaded).encode("utf-8")
    ).hexdigest()
    if st.session_state.get("precheck_sig") != precheck_sig:
        st.session_state["precheck_sig"] = precheck_sig
        st.session_state["precheck_resp"] = None
        with st.spinner("Checking input (fast precheck)…"):
            payload = []
            for f in uploaded:
                f.seek(0)
                payload.append(("files", (f.name, f.read(), f.type or "image/jpeg")))
            try:
                resp = api_client.precheck(payload, lang)
                if resp.status_code == 200:
                    st.session_state["precheck_resp"] = resp.json()
                else:
                    st.session_state["precheck_resp"] = {
                        "all_ok": False,
                        "ui_block_reasons": [resp.text],
                        "results": [],
                    }
            except Exception as e:
                st.session_state["precheck_resp"] = {
                    "all_ok": False,
                    "ui_block_reasons": [str(e)],
                    "results": [],
                }

    pre = st.session_state.get("precheck_resp") or {}
    pre_ok = bool(pre.get("all_ok"))

    pre_results = pre.get("results") or []
    if pre_results:
        st.markdown("### ✅ Input detected")
        cols2 = st.columns(min(len(pre_results), 4))
        for idx, r in enumerate(pre_results):
            with cols2[idx % len(cols2)]:
                color = "#00c896" if r.get("precheck_ok") else "#ff4d4d"
                dtype = html.escape(str(r.get("doc_type_guess") or "unknown"))
                label = "OK" if r.get("precheck_ok") else "Rejected"
                st.markdown(
                    f'<div style="background:#0d1117;border:1px solid #1a2030;border-radius:10px;padding:12px 14px">'
                    f'<div style="font-family:monospace;font-weight:900;color:{color};font-size:14px;margin-bottom:6px">{label}</div>'
                    f'<div style="font-family:monospace;font-size:11px;color:#94a3b8;line-height:1.5">Document {idx+1}</div>'
                    f'<div style="font-family:monospace;font-size:11px;color:#e8f0fe;line-height:1.5">Guess: {dtype}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if not r.get("precheck_ok"):
                    reason = r.get("reason") or ""
                    if reason:
                        st.caption(reason)

    if not pre_ok:
        reasons = pre.get("ui_block_reasons") or []
        st.warning(
            reasons[0] if reasons else "One or more documents failed precheck. Please reupload clearer documents."
        )

    run_btn = st.button("🔍 Verify Documents", type="primary", disabled=not uploaded or not pre_ok)

# ══════════════════════════════════════════════════════════════════════════════
# RUN
# ══════════════════════════════════════════════════════════════════════════════
if run_btn and uploaded:
    n_files = len(uploaded)
    bar = st.progress(0, text=f"Starting… ({n_files} file(s))")
    payload = []
    for f in uploaded:
        f.seek(0)
        payload.append(("files", (f.name, f.read(), f.type or "image/jpeg")))
    steps = ["Blur check", "OCR", "Extraction", "Forensics", "Validation / cross-doc"]
    for i, s in enumerate(steps):
        bar.progress((i + 1) / (len(steps) + 1), text=f"{s} — {n_files} file(s)…")
        time.sleep(0.12)
    try:
        resp = api_client.process(payload, lang, model)
        resp.raise_for_status()
        st.session_state["job"] = resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Backend offline — is uvicorn running on port 8000?")
        st.stop()
    except Exception as e:
        st.error(f"Request failed: {e}")
        st.stop()
    finally:
        bar.progress(1.0, text="Done!"); time.sleep(0.3); bar.empty()

# ══════════════════════════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════════════════════════
if "job" in st.session_state:
    job     = st.session_state["job"]
    results = job.get("results", [])
    multi   = job.get("multi_doc") or {}
    unsupported_results = [
        r for r in results
        if "not supported" in str(r.get("file_read_error") or "").lower()
    ]
    supported_results = [
        r for r in results
        if "not supported" not in str(r.get("file_read_error") or "").lower()
    ]

    st.markdown("---")
    short_id = (job.get("job_id") or "")[:8]
    st.markdown(
        f'<div style="font-family:monospace;font-size:11px;color:#94a3b8;margin-bottom:8px">'
        f'Job <strong style="color:#e8f0fe">#{short_id}</strong></div>',
        unsafe_allow_html=True,
    )
    jid = job.get("job_id") or ""
    dl_col, _ = st.columns([1, 3])
    with dl_col:
        st.download_button(
            "Download job JSON (redacted)",
            data=json.dumps(redact_job_dict(job), indent=2, default=str),
            file_name=f"docverify_{jid[:12] or 'job'}.json",
            mime="application/json",
            key=f"dl_job_json_{jid[:8] or 'x'}",
        )
    st.markdown("### 📊 Results")

    mq = job.get("match_quality") or ""
    sps = job.get("same_person_score")
    usum = job.get("user_summary") or ""
    uflags = job.get("user_flags") or []
    if mq or sps is not None or usum or uflags:
        tier_col = "#00c896" if (mq or "").lower() == "high" else "#f5a623" if (mq or "").lower() == "medium" else "#ff6060"
        chips = "".join(
            f'<span class="flag-chip" style="background:#1e2838;border:1px solid #334155;color:#e8f0fe">{fl}</span>'
            for fl in uflags
        )
        sps_html = (
            f'<div style="font-family:monospace;font-size:22px;font-weight:800;color:#4a9eff;margin:8px 0">'
            f'Same-person score: {int(sps)}%</div>'
            if sps is not None
            else ""
        )
        st.markdown(
            f'<div class="hero" style="text-align:left">'
            f'<div style="font-family:monospace;font-size:10px;color:#94a3b8;letter-spacing:2px">MATCH QUALITY</div>'
            f'<div style="font-size:20px;font-weight:800;color:{tier_col};margin:6px 0">{mq or "—"}</div>'
            f'{sps_html}'
            f'<p style="color:#b0b8c4;font-size:14px;line-height:1.5;max-width:720px">{usum}</p>'
            f'<div style="margin-top:10px;display:flex;flex-wrap:wrap;gap:6px">{chips}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ── Summary stats ──────────────────────────────────────────────────────
    n_clean   = sum(1 for r in supported_results if not r.get("blur_rejected") and (r.get("fraud") or {}).get("score",100) <= 25)
    n_reject  = sum(1 for r in supported_results if r.get("blur_rejected"))
    n_flagged = len(supported_results) - n_clean - n_reject
    n_masked  = sum(1 for r in supported_results if (r.get("extracted") or {}).get("id_masked"))
    total_ms  = sum(r.get("processing_ms",0) for r in supported_results)

    c1,c2,c3,c4,c5 = st.columns(5)
    for col, icon, lbl, val, color in [
        (c1, "📄", "DOCUMENTS",   len(supported_results),        "#e8f0fe"),
        (c2, "✓",  "CLEAN",       n_clean,              "#00c896"),
        (c3, "⚠",  "FLAGGED",     n_flagged,            "#f5a623" if n_flagged else "#00c896"),
        (c4, "🔒", "MASKED IDs",  n_masked,             "#f5a623" if n_masked  else "#00c896"),
        (c5, "⏱",  "TIME",        f"{total_ms/1000:.1f}s","#4a9eff"),
    ]:
        col.markdown(
            f'<div class="stat-card"><span class="stat-icon">{icon}</span>'
            f'<div><div class="stat-val" style="color:{color}">{val}</div>'
            f'<div class="stat-lbl">{lbl}</div></div></div>',
            unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Overall verdict hero ───────────────────────────────────────────────
    # Derive overall verdict from individual results
    scores   = [(r.get("fraud") or {}).get("score", 0) for r in supported_results if not r.get("blur_rejected")]
    avg_score= int(sum(scores)/len(scores)) if scores else 0
    if   avg_score <= 20: overall_v = "real"
    elif avg_score <= 55: overall_v = "likely_fake"
    else:                 overall_v = "fake"

    conf_pct = max(0, 100 - avg_score)
    conf_col = "#00c896" if conf_pct >= 80 else "#f5a623" if conf_pct >= 50 else "#ff4d4d"

    st.markdown(
        f'<div class="hero">'
        f'<div style="font-family:monospace;font-size:11px;color:#94a3b8;letter-spacing:2px;margin-bottom:12px">VERIFICATION RESULT</div>'
        f'{verdict_block(overall_v)}'
        f'<div style="margin:16px auto 4px;max-width:280px">'
        f'<div style="display:flex;justify-content:space-between;font-family:monospace;font-size:10px;color:#94a3b8;margin-bottom:4px">'
        f'<span>Overall Confidence</span><span style="color:{conf_col}">{conf_pct}%</span></div>'
        f'<div class="conf-bar-bg">'
        f'<div style="background:{conf_col};height:6px;border-radius:4px;width:{conf_pct}%"></div>'
        f'</div></div>'
        f'</div>',
        unsafe_allow_html=True)

    # ── Cross-validation panel ─────────────────────────────────────────────
    if multi and len(supported_results) >= 2:
        st.markdown("### 🔀 Cross-Document Validation")

        vl  = multi.get("verdict_label", "UNKNOWN")
        msg, col = VERDICT_MSG.get(vl, ("? UNKNOWN", "#888"))
        conf_v   = int(multi.get("confidence", 0) * 100)
        bar_col  = "#00c896" if conf_v>=80 else "#f5a623" if conf_v>=50 else "#ff4d4d"
        masked   = multi.get("has_masked_id", False)
        sps_m    = multi.get("same_person_score")

        # Verdict banner
        st.markdown(
            f'<div style="background:{col}0d;border:1px solid {col}30;border-radius:12px;'
            f'padding:16px 20px;margin-bottom:16px">'
            f'<div style="font-family:monospace;font-weight:900;font-size:15px;color:{col};margin-bottom:8px">{msg}</div>'
            f'<div style="display:flex;align-items:center;gap:10px;max-width:300px">'
            f'<span style="font-family:monospace;font-size:10px;color:#94a3b8;white-space:nowrap">Comparison confidence</span>'
            f'<div class="conf-bar-bg" style="flex:1">'
            f'<div style="background:{bar_col};height:5px;border-radius:4px;width:{conf_v}%"></div>'
            f'</div>'
            f'<span style="font-family:monospace;font-size:11px;color:{bar_col}">{conf_v}%</span>'
            f'</div>'
            + (f'<div style="font-family:monospace;font-size:11px;color:#f5a623;margin-top:8px">'
               f'ℹ Masked Aadhaar — comparison uses name/DOB only (ID number hidden)</div>' if masked else '')
            + (f'<div style="font-family:monospace;font-size:13px;color:#4a9eff;margin-top:10px">'
               f'Same-person score: <strong>{sps_m}%</strong></div>' if sps_m is not None else "")
            + f'</div>',
            unsafe_allow_html=True)

        # (Removed verbose mismatches + field-by-field blocks; replaced by a single grid below.)

    # ── IDs fake/edited summary + clean comparison grid ──────────────────────
    any_adv_edited = any(
        (r.get("adv_forensics_ran", True) is True)
        and ((r.get("adv_forensics") or {}).get("is_manipulated") is True)
        for r in results
    )
    any_fraud_risky = any(
        str((r.get("fraud") or {}).get("verdict") or "").lower() in ("fake", "likely_fake")
        for r in results
    )

    ids_state = "OK"
    ids_col = "#00c896"
    if any_adv_edited:
        ids_state = "POSSIBLE EDITED"
        ids_col = "#ff4d4d"
    elif any_fraud_risky:
        ids_state = "SUSPICIOUS RISK"
        ids_col = "#f5a623"

    st.markdown(
        f'<div style="background:#0d1117;border:1px solid #1a2030;border-radius:14px;padding:16px 18px;margin:12px 0">'
        f'<div style="font-family:monospace;font-weight:900;color:{ids_col};margin-bottom:8px">'
        f'IDs fake/edited? {ids_state}</div>'
        f'<div style="font-family:monospace;font-size:11px;color:#94a3b8;line-height:1.6">'
        f'Using CV edit signals (if evaluated) + fraud verdict risk flags.'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    render_attribute_comparison_grid(supported_results)

    if unsupported_results:
        st.markdown("### Unsupported documents skipped")
        for i, r in enumerate(unsupported_results, 1):
            msg = r.get("file_read_error") or "Not supported document — this document will not be included in analysis"
            st.info(f"Document {i}: {msg}")

    # ── Optional details (kept collapsed by default for clean UI) ──────────
    with st.expander("📌 Document summaries + details", expanded=False):
        render_documents_summary_table(supported_results)

        st.markdown(f"### 📋 Documents Analysed ({len(supported_results)})")
        for idx, result in enumerate(supported_results):
            render_document_card(result, idx)

            # Pipeline logs per doc
            with st.expander(f"🔧 Pipeline Logs — Document {idx+1}"):
                st.markdown(
                    f'<div style="background:#030608;border:1px solid #1a2030;border-radius:8px;'
                    f'padding:14px;max-height:260px;overflow-y:auto;line-height:2">'
                    f'{log_html(job.get("logs",[]))}</div>',
                    unsafe_allow_html=True)

    # Raw JSON (redacted by default)
    with st.expander("🗂 Raw API Response"):
        show_full = st.checkbox(
            "Show full JSON (includes raw ID numbers)",
            value=False,
            key="show_full_raw_json",
        )
        if show_full:
            st.json(job)
        else:
            st.json(redact_job_dict(job))

st.markdown("""<div style="text-align:center;font-family:monospace;font-size:10px;color:#5c6b7f;
letter-spacing:2px;padding:20px 0;border-top:1px solid #0d1520;margin-top:24px">
DOCVERIFY · PADDLEOCR · RAPIDFUZZ · VERHOEFF · OPENCV FORENSICS
</div>""", unsafe_allow_html=True)
