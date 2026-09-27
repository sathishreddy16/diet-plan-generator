"""Centralised configuration loaded from environment variables."""

import os
import warnings
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


APP_ENV: str = os.getenv("APP_ENV", "development").strip().lower()
IS_PRODUCTION: bool = APP_ENV in {"production", "prod"}

GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

API_KEY: str = os.getenv("API_KEY", "")

UPLOAD_DIR: Path = Path(os.getenv("UPLOAD_DIR", "uploads")).resolve()
ALLOWED_EXTENSIONS: set[str] = {".pdf", ".jpg", ".jpeg", ".png"}
MAX_FILE_SIZE_MB: int = 20

DATABASE_PATH: Path = Path(
    os.getenv("DATABASE_PATH", "data/diet_plan.db")
).resolve()

SESSION_TTL_HOURS: int = int(os.getenv("SESSION_TTL_HOURS", "72"))

OCR_VISION_MODEL: str = os.getenv(
    "OCR_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"
)
EXTRACTION_MODEL: str = os.getenv(
    "EXTRACTION_MODEL", "moonshotai/kimi-k2-instruct"
)

OCR_VISION_MODEL_FALLBACK: str = os.getenv(
    "OCR_VISION_MODEL_FALLBACK", "meta-llama/llama-4-maverick-17b-128e-instruct"
)
EXTRACTION_MODEL_FALLBACK: str = os.getenv(
    "EXTRACTION_MODEL_FALLBACK", "meta-llama/llama-4-scout-17b-16e-instruct"
)

MAX_OCR_WORKERS: int = int(os.getenv("MAX_OCR_WORKERS", "8"))

IMAGE_ENCODE_FORMAT: str = os.getenv("IMAGE_ENCODE_FORMAT", "JPEG")
IMAGE_ENCODE_QUALITY: int = int(os.getenv("IMAGE_ENCODE_QUALITY", "95"))

MAX_EXTRACTION_RETRIES: int = int(os.getenv("MAX_EXTRACTION_RETRIES", "3"))
MAX_OCR_RETRIES: int = int(os.getenv("MAX_OCR_RETRIES", "2"))

INTER_DOCUMENT_DELAY_SECONDS: float = float(
    os.getenv("INTER_DOCUMENT_DELAY_SECONDS", "2.0")
)
RATE_LIMIT_RETRY_DELAY_SECONDS: float = float(
    os.getenv("RATE_LIMIT_RETRY_DELAY_SECONDS", "15.0")
)

MAX_DOCUMENTS_PER_SESSION: int = int(
    os.getenv("MAX_DOCUMENTS_PER_SESSION", "10")
)
MAX_REQUEST_SIZE_MB: int = int(
    os.getenv(
        "MAX_REQUEST_SIZE_MB",
        str(MAX_FILE_SIZE_MB * MAX_DOCUMENTS_PER_SESSION + 5),
    )
)

_cors_origins_raw = os.getenv("CORS_ORIGINS", "").strip()
if _cors_origins_raw:
    CORS_ORIGINS: list[str] = _parse_csv(_cors_origins_raw)
elif IS_PRODUCTION:
    CORS_ORIGINS = []
else:
    CORS_ORIGINS = ["*"]

CORS_ALLOW_METHODS: list[str] = _parse_csv(
    os.getenv("CORS_ALLOW_METHODS", "*")
) or ["*"]
CORS_ALLOW_HEADERS: list[str] = _parse_csv(
    os.getenv("CORS_ALLOW_HEADERS", "*")
) or ["*"]

PRELOAD_INDEX_ON_STARTUP: bool = _env_bool("PRELOAD_INDEX_ON_STARTUP", True)

CONFLICT_THRESHOLD_PERCENT: float = float(
    os.getenv("CONFLICT_THRESHOLD_PERCENT", "0.05")
)
CHRONIC_CONDITION_MIN_REPORTS: int = int(
    os.getenv("CHRONIC_CONDITION_MIN_REPORTS", "2")
)
CHRONIC_CONDITION_MIN_DAYS: int = int(
    os.getenv("CHRONIC_CONDITION_MIN_DAYS", "30")
)

DIET_GENERATION_MODEL: str = os.getenv(
    "DIET_GENERATION_MODEL", "llama-3.3-70b-versatile"
)
DIET_GENERATION_MODEL_FALLBACK: str = os.getenv(
    "DIET_GENERATION_MODEL_FALLBACK", "qwen/qwen3-32b"
)
MAX_DIET_GENERATION_RETRIES: int = int(
    os.getenv("MAX_DIET_GENERATION_RETRIES", "2")
)

CHAT_MODEL: str = os.getenv(
    "CHAT_MODEL", "llama-3.3-70b-versatile"
)
CHAT_MAX_HISTORY_TURNS: int = int(
    os.getenv("CHAT_MAX_HISTORY_TURNS", "10")
)
CHAT_MAX_CONTEXT_CHUNKS: int = int(
    os.getenv("CHAT_MAX_CONTEXT_CHUNKS", "3")
)

PUBMED_API_KEY: str = os.getenv("PUBMED_API_KEY", "")

if not GROQ_API_KEY:
    warnings.warn("GROQ_API_KEY is not set.", stacklevel=2)
