# backend/main.py
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from core.config import settings
from core.logger import log
from routers import verify


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info(f"Starting {settings.APP_NAME} v{settings.VERSION}")
    log.info(f"Uploads dir : {settings.UPLOADS_DIR}")
    log.info(f"Logs dir    : {settings.LOGS_DIR}")
    yield
    log.info("Shutting down")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    lifespan=lifespan,
    description=(
        "DocVerify API. Responses include `schema_version` and `engine_version`. "
        "Completed jobs are persisted under `results/{job_id}.json` when `PERSIST_JOB_JSON` is enabled. "
        "Optional header `X-API-Key` when `PARTNER_API_KEY` is set in environment."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(verify.router)


@app.get("/api/health")
def health():
    return {"status": "ok", "version": settings.VERSION, "app": settings.APP_NAME}


@app.get("/api/health/ready")
def health_ready():
    """Optional subsystem checks (Ollama) — may be slower than /api/health."""
    from services.llm_extractor import check_ollama, DEFAULT_MODEL

    o = check_ollama(DEFAULT_MODEL)
    return {
        "status": "ok",
        "version": settings.VERSION,
        "app": settings.APP_NAME,
        "ollama_reachable": bool(o.get("running")),
        "ollama_model_ok": bool(o.get("model_ok")),
    }


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    log.exception(f"Unhandled: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error — check logs"},
    )
