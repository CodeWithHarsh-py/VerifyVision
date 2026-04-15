# backend/tests/test_verify_stubs.py
from routers.verify import _invalid_file_stub


def test_invalid_file_stub_sets_file_read_error():
    r = _invalid_file_stub("bad.bin", "Unsupported file type")
    assert r.file_read_error == "Unsupported file type"
    assert r.errors
    assert r.blur_rejected is False
