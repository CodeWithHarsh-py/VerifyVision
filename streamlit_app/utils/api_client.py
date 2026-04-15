from __future__ import annotations

from typing import Any, Dict, List, Tuple
import requests


API = "http://localhost:8000/api"


def health() -> Dict[str, Any]:
    return requests.get(f"{API}/health", timeout=2).json()


def clear_result_cache() -> requests.Response:
    return requests.post(f"{API}/verify/cache/clear", timeout=10)


def ollama_status(model: str) -> Dict[str, Any]:
    return requests.get(f"{API}/verify/ollama-status?model={model}", timeout=5).json()


def precheck(files_payload: List[Tuple[str, tuple]], lang: str) -> requests.Response:
    return requests.post(
        f"{API}/verify/precheck",
        files=files_payload,
        data={"lang": lang},
        timeout=180,
    )


def process(files_payload: List[Tuple[str, tuple]], lang: str, model: str) -> requests.Response:
    return requests.post(
        f"{API}/verify/process",
        files=files_payload,
        data={"lang": lang, "model": model},
        timeout=180,
    )
