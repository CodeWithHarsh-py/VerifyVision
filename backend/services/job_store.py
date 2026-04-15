# backend/services/job_store.py
import json
import logging
from pathlib import Path
from typing import Optional

from core.config import settings
from models.schemas import VerifyJob

log = logging.getLogger("verify.job_store")


def persist_job(job: VerifyJob) -> Optional[Path]:
    if not settings.PERSIST_JOB_JSON:
        return None
    settings.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = settings.RESULTS_DIR / f"{job.job_id}.json"
    try:
        data = job.model_dump(mode="json")
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        log.info("Persisted job JSON: %s", path)
        return path
    except Exception as e:
        log.exception("Failed to persist job: %s", e)
        return None


def load_job(job_id: str) -> Optional[VerifyJob]:
    path = settings.RESULTS_DIR / f"{job_id}.json"
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return VerifyJob(**raw)
    except Exception as e:
        log.warning("Failed to load job %s: %s", job_id, e)
        return None
