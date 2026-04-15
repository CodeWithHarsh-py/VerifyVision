# backend/tests/test_api_health.py
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    j = r.json()
    assert j.get("status") == "ok"
    assert "version" in j


def test_health_ready_has_ollama_fields():
    r = client.get("/api/health/ready")
    assert r.status_code == 200
    j = r.json()
    assert "ollama_reachable" in j
    assert "ollama_model_ok" in j
