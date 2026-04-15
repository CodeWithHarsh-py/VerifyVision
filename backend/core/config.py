# backend/core/config.py
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    APP_NAME: str = "DocVerify"
    VERSION:  str = "1.0.0"
    DEBUG:    bool = True

    # Paths
    BASE_DIR:    Path = Path(__file__).parent.parent
    LOGS_DIR:    Path = BASE_DIR / "logs"
    UPLOADS_DIR: Path = BASE_DIR / "uploads"
    RESULTS_DIR: Path = BASE_DIR / "results"

    # API / partner
    SCHEMA_VERSION: str = "1.0"
    PERSIST_JOB_JSON: bool = True
    PARTNER_API_KEY:  str = ""  # If set, require X-API-Key header for mutating routes

    # Extraction — default rules_only for sub-5s jobs (no Ollama on hot path)
    EXTRACTION_MODE: str = "rules_only"  # rules_only | hybrid
    LLM_FALLBACK_ENABLED: bool = False
    FIELD_CONFIDENCE_THRESHOLD: float = 0.55
    OCR_WEAK_CONF: float = 0.45
    OCR_MIN_WORDS: int = 8

    # PAN
    STRICT_PAN_FOURTH_P: bool = True  # 4th char must be P (individual)

    # Upload limits
    MAX_UPLOAD_MB:   int = 25
    MAX_PDF_PAGES:   int = 10

    # OCR
    OCR_LANG:             str   = "en"
    OCR_USE_GPU:          bool  = False
    OCR_USE_ANGLE:        bool  = True
    OCR_TARGET_WIDTH:     int   = 1600
    OCR_MAX_TARGET_WIDTH: int   = 2560
    OCR_CONF_THRESHOLD:   float = 0.6
    FAST_OCR:             bool  = True
    OCR_FAST_DPI:         int   = 200
    OCR_QUALITY_DPI:      int   = 300
    # Within a variant batch: stop trying more variants when best avg confidence reaches this.
    OCR_EARLY_EXIT_CONF:  float = 0.76
    OCR_RETRY_ON_WEAK:    bool  = True
    # Full-tier retry (quality variants): run ONLY if the fast tier yields weak signals — either
    # too few words or average best-variant confidence below this floor (not "retry just in case").
    OCR_RETRY_MIN_WORDS:     int   = 8
    OCR_RETRY_MAX_AVG_CONF: float = 0.72
    # Prepend minimal BGR (after resize) as first Paddle variant for fidelity-first OCR.
    OCR_RAW_VARIANT_FIRST:  bool  = True
    # If name/DOB empty after primary extraction, fill from raw-variant transcript (no extra Paddle run).
    OCR_EXTRACT_MERGE_RAW: bool = True
    ENABLE_SECONDARY_DOCS: bool = False
    OLLAMA_STATUS_EXPOSE_MODELS: bool = False

    # Image forensics thresholds
    BLUR_THRESHOLD:         float = 80.0
    SCREENSHOT_UNIFORMITY:  float = 0.85
    COMPRESSION_THRESHOLD:  float = 12.0
    EDGE_TAMPER_THRESHOLD:  float = 0.15
    ALIGNMENT_ANGLE_STDDEV: float = 4.0  # degrees — above = inconsistent text alignment
    FONT_INCONSISTENCY_THRESHOLD: float = 0.25

    FAST_FORENSICS: bool = True  # skip expensive adv_forensics steps when True

    # Result cache (key = sha256(image bytes); stores OCR text + extraction snapshot)
    CACHE_ENABLED:       bool = True
    CACHE_TTL_DAYS:      int  = 7
    CACHE_SKIP_FORENSICS: bool = True  # on cache hit, skip forensics recompute (OCR+extract from cache)

    # Fraud scoring weights
    FRAUD_CHECKSUM_FAIL:    int = 100
    FRAUD_SCREENSHOT:       int = 60
    FRAUD_TAMPER:           int = 40
    FRAUD_BLUR:             int = 20
    FRAUD_COMPRESSION:      int = 15
    FRAUD_LOW_CONF:         int = 10
    FRAUD_FIELD_MISSING:    int = 10
    FRAUD_ALIGN_INCONSIST:  int = 18
    FRAUD_LOGICAL_DOB:      int = 35
    FRAUD_MULTIDOC_MISMATCH:int = 25

    # CORS
    ALLOWED_ORIGINS: list = ["http://localhost:5173", "http://localhost:3000", "http://localhost:8501"]

    class Config:
        env_file = ".env"
        extra    = "ignore"

    def ensure_dirs(self):
        self.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        self.RESULTS_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
