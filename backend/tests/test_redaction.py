# backend/tests/test_redaction.py
from services.redaction import redact_job_dict


def test_redact_masks_long_id_number():
    job = {"results": [{"extracted": {"id_number": "123456789012"}, "llm_reasoning": "secret"}]}
    r = redact_job_dict(job)
    assert r["results"][0]["extracted"]["id_number"] != "123456789012"
    assert r["results"][0]["llm_reasoning"] == "[redacted]"
