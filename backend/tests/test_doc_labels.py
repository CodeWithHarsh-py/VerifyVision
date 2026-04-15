# backend/tests/test_doc_labels.py
import pytest

from services.doc_labels import format_doc_type_label, format_gender_display


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("aadhaar", "Aadhaar Card"),
        ("pan", "PAN Card"),
        ("unknown", "Unknown"),
        ("driving_licence", "Driving Licence"),
    ],
)
def test_format_doc_type_label(raw, expected):
    assert format_doc_type_label(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("M", "Male"),
        ("m", "Male"),
        ("F", "Female"),
        ("Male", "Male"),
        ("female", "Female"),
        ("Transgender", "Transgender"),
    ],
)
def test_format_gender_display(raw, expected):
    assert format_gender_display(raw) == expected
