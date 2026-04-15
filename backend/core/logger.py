# backend/core/logger.py
import logging
import sys
from datetime import datetime
from pathlib import Path
from logging.handlers import RotatingFileHandler

from core.config import settings


def setup_logging() -> logging.Logger:
    log_file = settings.LOGS_DIR / f"ocr_{datetime.now().strftime('%Y%m%d')}.log"
    fmt      = "%(asctime)s [%(levelname)-8s] %(name)s — %(message)s"
    datefmt  = "%Y-%m-%d %H:%M:%S"

    root = logging.getLogger()
    root.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)

    # Remove existing handlers
    root.handlers.clear()

    # File handler (rotating, max 10MB, keep 5)
    fh = RotatingFileHandler(
        log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(fmt, datefmt))
    root.addHandler(fh)

    # Console handler (INFO+)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(fmt, datefmt))
    root.addHandler(ch)

    # Silence noisy libs
    for noisy in ("PIL", "urllib3", "httpx", "httpcore",
                  "paddle", "ppocr", "multipart", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return logging.getLogger("ocr")


log = setup_logging()
