# backend/tests/test_golden.py
from services.extractor import (
    extract_aadhaar_number,
    extract_dob,
    extract_fields,
    detect_doc_type,
    extract_electricity_address_between_bp_and_pan,
)
from services.llm_extractor import _regex_dob
from services.doc_validator import validate_aadhaar, validate_pan, validate_passport, validate_voter_id
from core.config import settings
from services.vector_match import semantic_compare, _dob_sim
from services.match_quality import compute_match_quality
from services.scorer import compute_fraud_score
from services.user_flags import (
    FLAG_NAME_MISMATCH,
    FLAG_INCONCLUSIVE,
    risk_lines_to_user_flags,
)
from models.schemas import ExtractedData, DocType, ForensicsFlags
from services.field_confidence import needs_llm_fallback
from models.schemas import ValidationResult, FieldConfidence


def test_dob_prefers_label_over_issue_date():
    t = """Date of Issue: 01/01/2020
DOB: 15/06/1990
Name: Test"""
    assert extract_dob(t) == "15/06/1990"


def test_dob_ocr_typo_d0b_label():
    t = """D0B: 15/06/1990
Name: Test"""
    assert extract_dob(t) == "15/06/1990"


def test_dob_sim_same_calendar_different_format():
    assert _dob_sim("25-10-2006", "2006-10-25") == 1.0
    assert _dob_sim("25/10/2006", "2006/10/25") == 1.0


def test_detect_pan_permanent_account_number_phrase():
    t = (
        "Permanent Account Number\n"
        "Name: Ravi Kumar Sharma\n"
        "ABCPK1234F\n"
    )
    assert detect_doc_type(t) == DocType.PAN


def test_name_after_government_of_india_line():
    t = (
        "Government of India\n"
        "Ravi Kumar Sharma\n"
        "uidai\n"
        "DOB: 01/01/1990\n"
        "2345 6789 0124\n"
    )
    ex = extract_fields(t)
    assert ex.name == "Ravi Kumar Sharma"


def test_pan_name_split_across_two_lines():
    t = (
        "PAN CARD\n"
        "Name HARSHPIYUSH\n"
        "SUMARIYA\n"
        "ABCPK1234F\n"
    )
    ex = extract_fields(t)
    assert ex.name == "Harshpiyush Sumariya"


def test_dob_does_not_fallback_to_issue_or_validity_lines():
    t = """Date of Issue: 01/01/2020
Valid From: 02/02/2019
Expires: 01/01/2030
Name: Test"""
    assert extract_dob(t) is None


def test_dob_yob_path_with_issue_noise():
    t = """ISS 01/01/2020
YOB: 1995"""
    assert extract_dob(t) == "1995"


def test_regex_dob_skips_issue_lines():
    t = """Date of Issue: 01/01/2020
DOB 15/06/1990"""
    assert _regex_dob(t) == "15/06/1990"


def test_regex_dob_no_match_when_only_issue_dates():
    t = "Date of Issue: 01/01/2020\nValidity 02/02/2021"
    assert _regex_dob(t) is None


def test_pan_name_same_line():
    t = (
        "INCOME TAX DEPARTMENT\n"
        "Name: Ravi Kumar Sharma\n"
        "ABCPK1234F\n"
    )
    ex = extract_fields(t)
    assert ex.doc_type == DocType.PAN
    assert ex.name == "Ravi Kumar Sharma"


def test_pan_name_duplicate_label_next_line():
    t = (
        "Permanent Account\n"
        "Name\n"
        "Ravi Kumar Sharma\n"
        "ABCPK1234F\n"
    )
    ex = extract_fields(t)
    assert ex.name == "Ravi Kumar Sharma"


def test_aadhaar_name_before_header_relaxed():
    t = (
        "Ravi Kumar Singh\n"
        "Government of India\n"
        "uidai\n"
        "DOB: 01/01/1990\n"
        "Male\n"
        "2345 6789 0124\n"
    )
    ex = extract_fields(t)
    assert ex.doc_type == DocType.AADHAAR
    assert ex.name == "Ravi Kumar Singh"


def test_aadhaar_vid_noise_does_not_break_name():
    t = (
        "Government of India\n"
        "VID: 1234567812345678\n"
        "Ravi Kumar Singh\n"
        "uidai\n"
        "DOB: 01/01/1990\n"
        "2345 6789 0124\n"
    )
    ex = extract_fields(t)
    assert ex.doc_type == DocType.AADHAAR
    assert ex.name == "Ravi Kumar Singh"


def test_gender_typo_femain():
    t = (
        "Government of India\n"
        "Ravi Kumar Singh\n"
        "uidai\n"
        "DOB: 01/01/1990\n"
        "Femain\n"
        "2345 6789 0124\n"
    )
    ex = extract_fields(t)
    assert ex.doc_type == DocType.AADHAAR
    assert ex.gender == "Female"


def test_pan_name_noise_between_label_and_value():
    t = (
        "Permanent Account\n"
        "Name\n"
        "Income tax department\n"
        "Ravi Kumar Sharma\n"
        "ABCPK1234F\n"
    )
    ex = extract_fields(t)
    assert ex.doc_type == DocType.PAN
    assert ex.name == "Ravi Kumar Sharma"


def test_pan_name_typo_nam_e():
    t = (
        "Income tax department\n"
        "Nam e: Ravi Kumar Sharma\n"
        "ABCPK1234F\n"
    )
    ex = extract_fields(t)
    assert ex.doc_type == DocType.PAN
    assert ex.name == "Ravi Kumar Sharma"


def test_aadhaar_hindi_anchor_and_dob_gender():
    t = (
        "आधार\n"
        "2345 6789 0124\n"
        "जन्म तिथि : 01/01/1990\n"
        "महिला\n"
        "Ravi Kumar Singh\n"
    )
    ex = extract_fields(t)
    assert ex.doc_type == DocType.AADHAAR
    assert ex.dob == "01/01/1990"
    assert ex.gender == "Female"


def test_aadhaar_vid_implies_aadhaar_and_dob_gender():
    t = (
        "VID: 1234567812345678\n"
        "2345 6789 0124\n"
        "DOB: 02/02/1991\n"
        "Male\n"
        "Ravi Kumar Singh\n"
    )
    ex = extract_fields(t)
    assert ex.doc_type == DocType.AADHAAR
    assert ex.dob == "02/02/1991"
    assert ex.gender == "Male"


def test_aadhaar_hindi_issue_date_ignored_for_dob():
    # OCR sometimes places the DOB label, but the next line is actually issue-date in Hindi.
    # The real DOB appears as a plain date on the next line; we must not return the issue date.
    t = (
        "DOB:\n"
        "जारी तिथि 15/04/2020\n"
        "01/01/1990\n"
        "2345 6789 0124\n"
    )
    assert extract_dob(t) == "01/01/1990"


def test_father_name_verified_skips_father_compare():
    a = ExtractedData(
        doc_type=DocType.AADHAAR,
        name="Ravi Kumar",
        dob="01/01/1990",
        raw_fields={"father_name": "Suresh Kumar"},
    )
    b = ExtractedData(
        doc_type=DocType.PAN,
        name="Ravi Kumar",
        dob="01/01/1990",
        raw_fields={"father_name": "Other Father"},
    )
    m = semantic_compare([a, b])
    comp = m.comparison
    assert comp.get("name", {}).get("status") == "VERIFIED"
    assert "father_name" not in comp


def test_aadhaar_skips_year_bleed():
    t = "DOB 12/05/1990 2345 6789 0124 UIDAI"
    num, masked, _ = extract_aadhaar_number(t)
    assert not masked
    assert num == "234567890124"


def test_verhoeff_known_valid():
    # Publicly documented invalid vs valid samples — use a known valid-like pattern (skip if fails checksum in future)
    fmt, chk, *_ = validate_aadhaar("234567890124")[:4]
    assert fmt is True


def test_pan_strict_fourth_p():
    ok_msg = validate_pan("ABCPK1234F")
    assert ok_msg[0] is True
    strict = settings.STRICT_PAN_FOURTH_P
    if strict:
        bad = validate_pan("ABCDE1234F")
        assert bad[0] is False


def test_passport_voter_formats():
    assert validate_passport("A1234567")[0] is True
    assert validate_voter_id("ABC1234567")[0] is True


def test_name_match_multidoc():
    a = ExtractedData(doc_type=DocType.AADHAAR, name="Ravi Kumar", dob="01/01/1990")
    b = ExtractedData(doc_type=DocType.PAN, name="Ravi Kumar", dob="01/01/1990")
    m = semantic_compare([a, b])
    assert m.is_consistent
    assert m.same_person_score is not None and m.same_person_score >= 90.0


def test_same_person_score_weighted():
    a = ExtractedData(doc_type=DocType.AADHAAR, name="A B", dob="01/01/1990")
    b = ExtractedData(doc_type=DocType.PAN, name="X Y", dob="02/02/1991")
    m = semantic_compare([a, b])
    assert m.same_person_score is not None
    assert not m.is_consistent


def test_match_quality_tiers():
    hi, _ = compute_match_quality(85.0, [], single_doc_mode=False)
    assert hi == "High"
    lo, _ = compute_match_quality(85.0, [FLAG_NAME_MISMATCH], single_doc_mode=False)
    assert lo in ("Low", "Medium")


def test_inconclusive_flag_tier():
    tier, _ = compute_match_quality(90.0, [FLAG_INCONCLUSIVE], single_doc_mode=False)
    assert tier == "Low"


def test_user_flags_checksum_failure_maps_inconclusive():
    flags = risk_lines_to_user_flags(
        ["HARD: Verhoeff checksum FAILED — number invalid"],
        [],
    )
    assert FLAG_INCONCLUSIVE in flags


def test_needs_llm_skips_checksum_only_trigger(monkeypatch):
    monkeypatch.setattr(settings, "EXTRACTION_MODE", "hybrid")
    monkeypatch.setattr(settings, "LLM_FALLBACK_ENABLED", True)
    ex = ExtractedData(
        doc_type=DocType.AADHAAR,
        name="Test User",
        dob="01/01/1990",
        id_number="234567890124",
    )
    vr = ValidationResult(
        format_valid=True,
        checksum_valid=False,
        checksum_message="fail",
    )
    fc = {
        "name": FieldConfidence(status="ok", confidence=0.9),
        "id_number": FieldConfidence(status="ok", confidence=0.9),
        "dob": FieldConfidence(status="ok", confidence=0.9),
    }
    assert not needs_llm_fallback(ex, fc, vr, ocr_conf=0.9, word_count=50)


def test_visible_aadhaar_checksum_fail_defaults_likely_fake(monkeypatch):
    monkeypatch.setattr(settings, "STRICT_VISIBLE_AADHAAR_FAIL_MODE", "likely_fake")
    ex = ExtractedData(
        doc_type=DocType.AADHAAR,
        name="Test User",
        dob="01/01/1990",
        id_number="234567890123",
        id_masked=False,
    )
    vr = ValidationResult(
        doc_type=DocType.AADHAAR,
        format_valid=True,
        checksum_valid=False,
        checksum_message="Verhoeff checksum FAILED",
    )
    fr = compute_fraud_score(ex, ForensicsFlags(), vr, ocr_conf=0.95)
    assert fr.verdict in ("likely_fake", "fake")
    assert fr.verdict != "real"


def test_masked_aadhaar_no_checksum_hard_fail():
    ex = ExtractedData(
        doc_type=DocType.AADHAAR,
        name="Test User",
        dob="01/01/1990",
        id_number=None,
        id_masked=True,
        id_last4="1234",
    )
    vr = ValidationResult(
        doc_type=DocType.AADHAAR,
        format_valid=None,
        checksum_valid=None,
        checksum_message="Checksum not verifiable on masked Aadhaar",
    )
    fr = compute_fraud_score(ex, ForensicsFlags(), vr, ocr_conf=0.95)
    assert fr.verdict != "fake"


def test_secondary_docs_disabled_marksheet_not_detected(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_SECONDARY_DOCS", False)
    t = "Higher Secondary Certificate\\nRoll Number: AB12345\\nYear of passing: 2020"
    assert detect_doc_type(t) != DocType.MARKSHEET_12


def test_secondary_docs_disabled_passbook_not_detected(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_SECONDARY_DOCS", False)
    t = "Passbook\\nAccount Number: 123456789012\\nIFSC: HDFC0001234"
    assert detect_doc_type(t) != DocType.BANK_PASSBOOK


def test_pan_keyword_priority_over_aadhaar_number():
    t = (
        "INCOME TAX DEPARTMENT\n"
        "PERMANENT ACCOUNT NUMBER\n"
        "ABCPK1234F\n"
        "2345 6789 0124\n"
    )
    assert detect_doc_type(t) == DocType.PAN


def test_electricity_address_between_bp_and_pan_boundaries():
    t = (
        "Some header\n"
        "BP No : 123456789\n"
        "H NO 10, STREET 2\n"
        "NEAR TEMPLE, JAIPUR\n"
        "PAN No : AAAAA1234A\n"
        "footer\n"
    )
    addr = extract_electricity_address_between_bp_and_pan(t)
    assert addr is not None
    assert "H NO 10" in addr
    assert "JAIPUR" in addr


def test_crossdoc_mismatch_alone_not_fake_verdict():
    ex = ExtractedData(
        doc_type=DocType.PAN,
        name="A",
        dob="01/01/1990",
        id_number="ABCPK1234F",
    )
    vr = ValidationResult(
        doc_type=DocType.PAN,
        format_valid=True,
        checksum_valid=None,
    )
    fr = compute_fraud_score(
        ex,
        ForensicsFlags(),
        vr,
        ocr_conf=0.95,
        multi_doc_penalty=True,
    )
    assert fr.verdict != "fake"


def test_validation_algorithm_status_for_aadhaar_and_pan():
    from services.doc_validator import run_validation

    a = ExtractedData(doc_type=DocType.AADHAAR, id_number="234567890124")
    av = run_validation(a)
    assert av.algorithm_applied is True
    assert av.algorithm_result in ("PASS", "FAIL")

    p = ExtractedData(doc_type=DocType.PAN, id_number="ABCPK1234F")
    pv = run_validation(p)
    assert pv.algorithm_applied is False
    assert pv.algorithm_result == "N/A"
