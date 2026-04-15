# backend/services/vector_match.py
import re
import logging
from typing import Optional, List, Dict, Any, Tuple

from rapidfuzz import fuzz

from models.schemas import ExtractedData, MultiDocMatch, DocType, FieldConfidence
from services.doc_validator import _parse_dob_parts

log = logging.getLogger("verify.vector")
_HINDI_TOKEN_MAP = {
    "नाम": "name",
    "पिता": "father",
    "पुरुष": "male",
    "महिला": "female",
    "उत्तरप्रदेश": "uttar pradesh",
    "महाराष्ट्र": "maharashtra",
    "दिल्ली": "delhi",
    "बिहार": "bihar",
    "गुजरात": "gujarat",
}
_STATE_HINTS = {
    "uttar pradesh", "maharashtra", "delhi", "bihar", "gujarat", "karnataka",
    "tamil nadu", "west bengal", "rajasthan", "madhya pradesh", "telangana",
}


def _norm_name(n: str) -> str:
    n = n.lower().strip()
    for src, dst in _HINDI_TOKEN_MAP.items():
        n = n.replace(src, dst)
    n = re.sub(r"\b(mr|mrs|ms|dr|shri|smt|kumari)\.?\b", "", n)
    n = re.sub(r"[^\w\s]", " ", n)
    return re.sub(r"\s+", " ", n).strip()


def _norm_dob(d: str) -> str:
    return re.sub(r"[-/\.\s]", "", d.strip())


def _norm_addr(s: str) -> str:
    s = s.lower().strip()
    for src, dst in _HINDI_TOKEN_MAP.items():
        s = s.replace(src, dst)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _addr_components(addr: str) -> Dict[str, Any]:
    n = _norm_addr(addr)
    parts = [p for p in re.split(r"[,;/\-]", addr.lower()) if p.strip()]
    pin_m = re.search(r"\b(\d{6})\b", addr)
    city = _city_or_district(addr)
    state = None
    for st in _STATE_HINTS:
        if st in n:
            state = st
            break
    house_tokens = [t for t in re.findall(r"\b[a-z0-9]{3,}\b", n) if not t.isdigit()]
    return {
        "pin": pin_m.group(1) if pin_m else None,
        "city": city,
        "state": state,
        "parts": parts[:6],
        "tokens": house_tokens[:32],
    }


def _component_addr_sim(a: str, b: str) -> float:
    ca, cb = _addr_components(a), _addr_components(b)
    score = 0.0
    w = 0.0
    if ca["pin"] and cb["pin"]:
        w += 0.4
        score += 0.4 * (1.0 if ca["pin"] == cb["pin"] else 0.0)
    if ca["city"] and cb["city"]:
        w += 0.25
        score += 0.25 * (fuzz.ratio(ca["city"], cb["city"]) / 100.0)
    if ca["state"] and cb["state"]:
        w += 0.2
        score += 0.2 * (1.0 if ca["state"] == cb["state"] else 0.0)
    if ca["tokens"] and cb["tokens"]:
        w += 0.15
        ta, tb = set(ca["tokens"]), set(cb["tokens"])
        inter = len(ta & tb)
        uni = max(1, len(ta | tb))
        score += 0.15 * (inter / uni)
    return (score / w) if w > 0 else 0.0


def _name_sim(a: str, b: str) -> float:
    na, nb = _norm_name(a), _norm_name(b)
    tok = fuzz.token_sort_ratio(na, nb) / 100.0
    part = fuzz.partial_ratio(na, nb) / 100.0
    return round((0.65 * tok) + (0.35 * part), 4)


def _dob_sim(a: str, b: str) -> float:
    da, ma, ya = _parse_dob_parts(a.strip())
    db, mb, yb = _parse_dob_parts(b.strip())
    if ya is not None and yb is not None and ma is not None and mb is not None:
        if da is not None and db is not None:
            if (ya, ma, da) == (yb, mb, db):
                return 1.0
        elif da is None and db is None:
            if ya == yb:
                return 1.0
    an, bn = _norm_dob(a), _norm_dob(b)
    if an == bn:
        return 1.0
    if len(an) >= 4 and len(bn) >= 4 and an[-4:] == bn[-4:]:
        return 0.5
    return round(fuzz.ratio(an, bn) / 100.0, 4)


def _addr_sim(a: str, b: str) -> float:
    an, bn = _norm_addr(a), _norm_addr(b)
    if not an or not bn:
        return 0.0
    tok = round(fuzz.token_sort_ratio(an, bn) / 100.0, 4)
    par = round(fuzz.partial_ratio(an, bn) / 100.0, 4)
    comp = _component_addr_sim(a, b)
    return round(0.45 * tok + 0.25 * par + 0.30 * comp, 4)


def _gender_sim(a: str, b: str) -> float:
    return 1.0 if a.strip().lower() == b.strip().lower() else 0.0


NAME_THRESHOLD = 0.72
DOB_THRESHOLD = 0.90
ADDR_THRESHOLD = 0.62


def _city_or_district(addr: str) -> Optional[str]:
    if not addr:
        return None
    s = _norm_addr(addr)
    m = re.search(r"(?:dist|district|city)\s*[:\-]?\s*([a-z ]{3,40})", s, re.I)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    # fallback: trailing locality-like token
    parts = [p.strip() for p in re.split(r"[,;]", addr) if p.strip()]
    if not parts:
        return None
    cand = re.sub(r"[^a-zA-Z\s]", " ", parts[-1]).strip().lower()
    cand = re.sub(r"\s+", " ", cand)
    if len(cand) >= 3:
        return cand
    return None


def _status(sim: float, threshold: float) -> str:
    if sim >= threshold:
        return "VERIFIED"
    if sim >= threshold * 0.82:
        return "WARNING"
    return "MISMATCH"


def _field_pair_conf(
    fc_a: Optional[Dict[str, FieldConfidence]],
    fc_b: Optional[Dict[str, FieldConfidence]],
    key: str,
) -> float:
    if not fc_a or not fc_b:
        return 1.0
    ca, cb = fc_a.get(key), fc_b.get(key)
    if not ca or not cb:
        return 1.0
    return max(0.15, min(1.0, min(ca.confidence, cb.confidence)))


def _compare_two(
    a: ExtractedData,
    b: ExtractedData,
    fc_a: Optional[Dict[str, FieldConfidence]] = None,
    fc_b: Optional[Dict[str, FieldConfidence]] = None,
) -> Tuple[Dict[str, Any], List[str], Optional[float], Optional[bool], Optional[float]]:
    mismatches: List[str] = []
    comparison: Dict[str, Any] = {}
    name_sim: Optional[float] = None
    dob_ok: Optional[bool] = None
    addr_sim: Optional[float] = None

    has_name = bool(a.name and b.name)
    if has_name:
        name_sim = _name_sim(a.name or "", b.name or "")
        name_thr = NAME_THRESHOLD
        # Marksheet name must closely match identity docs.
        if (
            (a.doc_type in (DocType.MARKSHEET_10, DocType.MARKSHEET_12) and b.doc_type in (DocType.AADHAAR, DocType.PAN))
            or (b.doc_type in (DocType.MARKSHEET_10, DocType.MARKSHEET_12) and a.doc_type in (DocType.AADHAAR, DocType.PAN))
        ):
            name_thr = 0.85
        conf_fac = _field_pair_conf(fc_a, fc_b, "name")
        if conf_fac < 0.55:
            name_thr = max(0.62, name_thr - 0.08)
        status = _status(name_sim, name_thr)
        comparison["name"] = {
            "status": status,
            "similarity": name_sim,
            "values": {a.doc_type.value: a.name, b.doc_type.value: b.name},
            "note": None if status == "VERIFIED" else f"Name similarity {name_sim*100:.0f}%",
        }
        if status == "MISMATCH":
            mismatches.append(
                f"Name mismatch — '{a.name}' vs '{b.name}' ({name_sim*100:.0f}%)",
            )
        elif status == "WARNING":
            mismatches.append(f"Name partial match — review '{a.name}' vs '{b.name}'")
    else:
        comparison["name"] = {
            "status": "SKIPPED",
            "values": {a.doc_type.value: a.name or "—", b.doc_type.value: b.name or "—"},
            "note": "Name missing on one side",
        }
        if a.name and not b.name:
            mismatches.append(f"Name found in {a.doc_type.value} but missing in {b.doc_type.value}")
        elif b.name and not a.name:
            mismatches.append(f"Name found in {b.doc_type.value} but missing in {a.doc_type.value}")

    has_dob = bool(a.dob and b.dob)
    if has_dob:
        dob_s = _dob_sim(a.dob or "", b.dob or "")
        dob_thr = DOB_THRESHOLD
        if _field_pair_conf(fc_a, fc_b, "dob") < 0.55:
            dob_thr = 0.82
        dob_ok = dob_s >= dob_thr
        status = "VERIFIED" if dob_ok else "MISMATCH"
        comparison["dob"] = {
            "status": status,
            "similarity": dob_s,
            "values": {a.doc_type.value: a.dob, b.doc_type.value: b.dob},
            "note": None if dob_ok else "DOB does not match",
        }
        if not dob_ok:
            mismatches.append(f"DOB mismatch — '{a.dob}' vs '{b.dob}'")
    else:
        comparison["dob"] = {
            "status": "SKIPPED",
            "values": {a.doc_type.value: a.dob or "—", b.doc_type.value: b.dob or "—"},
            "note": "DOB missing on one side",
        }

    if a.gender and b.gender:
        g = _gender_sim(a.gender, b.gender)
        st = "VERIFIED" if g >= 0.99 else "MISMATCH"
        comparison["gender"] = {
            "status": st, "similarity": g,
            "values": {a.doc_type.value: a.gender, b.doc_type.value: b.gender},
            "note": None if st == "VERIFIED" else "Gender mismatch",
        }
        if st == "MISMATCH":
            mismatches.append(f"Gender mismatch — '{a.gender}' vs '{b.gender}'")
    elif a.gender or b.gender:
        comparison["gender"] = {
            "status": "SKIPPED",
            "values": {a.doc_type.value: a.gender or "—", b.doc_type.value: b.gender or "—"},
            "note": "Gender only on one document",
        }

    fa, fb = a.raw_fields.get("father_name"), b.raw_fields.get("father_name")
    if fa and fb:
        name_st = comparison.get("name", {}).get("status") if has_name else "SKIPPED"
        include_father = name_st != "VERIFIED"
        if include_father:
            f_sim = _name_sim(fa, fb)
            st = _status(f_sim, NAME_THRESHOLD)
            comparison["father_name"] = {
                "status": st, "similarity": f_sim,
                "values": {a.doc_type.value: fa, b.doc_type.value: fb},
                "note": None if st == "VERIFIED" else f"Father name {f_sim*100:.0f}%",
            }
            if st == "MISMATCH":
                mismatches.append(f"Father name mismatch — '{fa}' vs '{fb}'")

    ad_a, ad_b = a.address or a.raw_fields.get("address"), b.address or b.raw_fields.get("address")
    if ad_a and ad_b:
        addr_sim = _addr_sim(ad_a, ad_b)
        addr_thr = ADDR_THRESHOLD
        if _field_pair_conf(fc_a, fc_b, "address") < 0.50:
            addr_thr = 0.52
        st = _status(addr_sim, addr_thr)
        comparison["address"] = {
            "status": st,
            "similarity": addr_sim,
            "values": {a.doc_type.value: ad_a[:120], b.doc_type.value: ad_b[:120]},
            "note": None if st == "VERIFIED" else "Address similarity low — verify",
        }
        if st == "MISMATCH":
            if _field_pair_conf(fc_a, fc_b, "address") < 0.50:
                mismatches.append("Address partial match — low-confidence extraction, manual review")
                comparison["address"]["status"] = "WARNING"
            else:
                mismatches.append("Address mismatch across documents")
        elif st == "WARNING":
            mismatches.append("Address partial match — manual review")

        city_a = _city_or_district(ad_a)
        city_b = _city_or_district(ad_b)
        if city_a and city_b:
            city_sim = fuzz.ratio(city_a, city_b) / 100.0
            if city_sim < 0.80:
                mismatches.append(f"City/district mismatch — '{city_a}' vs '{city_b}'")

    if a.id_masked or b.id_masked:
        comparison["id_note"] = {
            "status": "SKIPPED",
            "values": {
                a.doc_type.value: (f"XXXX XXXX {a.id_last4}" if a.id_masked else a.id_number or "—"),
                b.doc_type.value: (f"XXXX XXXX {b.id_last4}" if b.id_masked else b.id_number or "—"),
            },
            "note": "Masked ID — cannot cross-verify full number",
        }

    return comparison, mismatches, name_sim, dob_ok, addr_sim


def _same_person_score_from_comparison(
    comparison: Dict[str, Any],
    fc_a: Optional[Dict[str, FieldConfidence]],
    fc_b: Optional[Dict[str, FieldConfidence]],
) -> Optional[float]:
    """
    Weighted 0–100 score: name 0.4, dob 0.35, gender 0.1, address 0.15 (renormalized
    to fields that are not SKIPPED). Each term is scaled by min field confidence on the pair.
    """
    w_sum = 0.0
    acc = 0.0

    def add_field(key: str, weight: float, sim: Optional[float]) -> None:
        nonlocal w_sum, acc
        if sim is None:
            return
        row = comparison.get(key)
        if not isinstance(row, dict) or row.get("status") == "SKIPPED":
            return
        c = _field_pair_conf(fc_a, fc_b, key) if key != "father_name" else 1.0
        eff_w = weight * c
        w_sum += eff_w
        acc += eff_w * float(sim)

    nm = comparison.get("name")
    if isinstance(nm, dict) and nm.get("similarity") is not None:
        add_field("name", 0.4, float(nm["similarity"]))
    db = comparison.get("dob")
    if isinstance(db, dict) and db.get("similarity") is not None:
        add_field("dob", 0.35, float(db["similarity"]))
    ge = comparison.get("gender")
    if isinstance(ge, dict) and ge.get("similarity") is not None:
        add_field("gender", 0.1, float(ge["similarity"]))
    ad = comparison.get("address")
    if isinstance(ad, dict) and ad.get("similarity") is not None:
        add_field("address", 0.15, float(ad["similarity"]))

    if w_sum <= 0:
        return None
    return round(100.0 * acc / w_sum, 1)


def semantic_compare(
    docs: List[ExtractedData],
    field_maps: Optional[List[Dict[str, FieldConfidence]]] = None,
) -> MultiDocMatch:
    if len(docs) < 2:
        return MultiDocMatch(is_consistent=True)

    if len(docs) == 2:
        fm0 = field_maps[0] if field_maps and len(field_maps) > 0 else None
        fm1 = field_maps[1] if field_maps and len(field_maps) > 1 else None
        comparison, mismatches, name_sim, dob_ok, addr_sim = _compare_two(
            docs[0], docs[1], fm0, fm1,
        )
        sps = _same_person_score_from_comparison(comparison, fm0, fm1)
        has_masked = docs[0].id_masked or docs[1].id_masked
        has_name = bool(docs[0].name and docs[1].name)
        has_dob = bool(docs[0].dob and docs[1].dob)
        is_consistent = len(mismatches) == 0
        checked = sum(1 for v in comparison.values() if v.get("status") != "SKIPPED")
        verified = sum(1 for v in comparison.values() if v.get("status") == "VERIFIED")
        confidence = (verified / checked) if checked > 0 else 0.0
        if not has_name and not has_dob:
            verdict = "INSUFFICIENT_DATA"
        elif mismatches:
            verdict = "MISMATCH_DETECTED"
        elif is_consistent and has_masked:
            verdict = "LIKELY_SAME_PERSON"
        elif is_consistent and confidence >= 0.8:
            verdict = "SAME_PERSON"
        else:
            verdict = "PARTIAL_MATCH"
        return MultiDocMatch(
            name_match=name_sim, dob_match=dob_ok, is_consistent=is_consistent,
            mismatches=mismatches, comparison=comparison, confidence=round(confidence, 3),
            verdict_label=verdict, has_masked_id=has_masked, address_similarity=addr_sim,
            same_person_score=sps,
        )

    # N > 2: all pairs
    pairwise_notes: List[str] = []
    agg_mismatches: List[str] = []
    merged_comparison: Dict[str, Any] = {}
    name_scores: List[float] = []
    dob_scores: List[float] = []
    addr_scores: List[float] = []
    has_masked = any(d.id_masked for d in docs)

    sps_list: List[float] = []
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            fmi = field_maps[i] if field_maps and i < len(field_maps) else None
            fmj = field_maps[j] if field_maps and j < len(field_maps) else None
            comp, mm, ns, _, ads = _compare_two(docs[i], docs[j], fmi, fmj)
            sp = _same_person_score_from_comparison(comp, fmi, fmj)
            if sp is not None:
                sps_list.append(sp)
            note = f"{docs[i].doc_type.value}[{i}] vs {docs[j].doc_type.value}[{j}]"
            pairwise_notes.append(note)
            agg_mismatches.extend(f"[{i}-{j}] {m}" for m in mm)
            if ns is not None:
                name_scores.append(ns)
            if comp.get("address") and comp["address"].get("similarity") is not None:
                addr_scores.append(float(comp["address"]["similarity"]))
            if comp.get("dob") and comp["dob"].get("similarity") is not None:
                try:
                    dob_scores.append(float(comp["dob"]["similarity"]))
                except (TypeError, ValueError):
                    pass
            for k, v in comp.items():
                if k not in merged_comparison:
                    merged_comparison[k] = []
                merged_comparison[k].append({
                    "pair": [i, j],
                    "detail": v,
                })

    is_consistent = len(agg_mismatches) == 0
    nm = sum(name_scores) / len(name_scores) if name_scores else None
    am = sum(addr_scores) / len(addr_scores) if addr_scores else None

    any_name = sum(1 for d in docs if d.name) >= 2
    any_dob = sum(1 for d in docs if d.dob) >= 2
    if not any_name and not any_dob:
        verdict = "INSUFFICIENT_DATA"
    elif agg_mismatches:
        verdict = "MISMATCH_DETECTED"
    elif has_masked:
        verdict = "LIKELY_SAME_PERSON"
    else:
        verdict = "SAME_PERSON" if is_consistent else "PARTIAL_MATCH"

    comparison_out = {
        "aggregate": merged_comparison,
        "pair_count": len(docs) * (len(docs) - 1) // 2,
    }

    agg_sps = round(sum(sps_list) / len(sps_list), 1) if sps_list else None
    return MultiDocMatch(
        name_match=round(nm, 4) if nm is not None else None,
        dob_match=None,
        is_consistent=is_consistent,
        mismatches=agg_mismatches,
        comparison=comparison_out,
        confidence=0.0 if not is_consistent else 0.85,
        verdict_label=verdict,
        has_masked_id=has_masked,
        address_similarity=round(am, 4) if am is not None else None,
        pairwise_notes=pairwise_notes,
        same_person_score=agg_sps,
    )
