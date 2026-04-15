# backend/tests/test_precheck_electricity.py
import io

from PIL import Image

from models.schemas import DocType
from routers import verify as verify_router


class _DummyOcrRes:
    def __init__(self, full_text: str, avg_conf: float = 0.8):
        self.full_text = full_text
        self.full_text_raw = full_text
        self.avg_confidence = avg_conf


def test_precheck_rejects_electricity_bill(monkeypatch):
    # Speed: stub out blur + OCR to isolate precheck decision logic.
    monkeypatch.setattr(
        verify_router,
        "check_blur",
        lambda pil: {"accepted": True, "score": 90.0, "threshold": 80.0, "reason": "ok"},
    )

    def _fake_ocr_file(data, filename, lang, pil_images=None, emit=None):
        # Must include electricity bill keywords so `detect_doc_type` returns `ELECTRICITY_BILL`.
        t = "Electricity bill DISCOM consumer no 12345 units consumed 678 kwh 50"
        return _DummyOcrRes(full_text=t, avg_conf=0.9)

    monkeypatch.setattr(verify_router, "ocr_file", _fake_ocr_file)

    # Create a valid image payload (precheck opens via PIL).
    img = Image.new("RGB", (64, 64), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()

    res = verify_router._process_one_precheck(data, "test.png", "en")
    assert res.precheck_ok is False
    assert res.doc_type_guess == DocType.ELECTRICITY_BILL
    assert "Not supported document" in (res.reason or "")

