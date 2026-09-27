"""API key authentication dependency."""

import json
import logging
from typing import Any

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader
from pydantic import ValidationError

from config.settings import API_KEY, APP_ENV, IS_PRODUCTION, MAX_REQUEST_SIZE_MB
from schemas.models import DietaryPreferences

logger = logging.getLogger(__name__)

_header_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)


def _model_dump(model: Any) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump(exclude_none=True)
    return model.dict(exclude_none=True)


async def require_api_key(
    api_key: str | None = Security(_header_scheme),
) -> str | None:
    """Validate X-API-Key header. Skips check if API_KEY is unset (dev mode)."""
    if not API_KEY:
        if IS_PRODUCTION:
            logger.error(
                "API_KEY missing while APP_ENV=%s; rejecting authenticated routes.",
                APP_ENV,
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Server authentication is not configured.",
            )

        # No key configured -> open access in local development mode.
        return None

    if not api_key:
        logger.warning("Request rejected: missing X-API-Key header")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header.",
        )

    if api_key != API_KEY:
        logger.warning("Request rejected: invalid API key")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key.",
        )

    return api_key


async def enforce_request_size(request: Request) -> None:
    """Reject oversized request payloads early using Content-Length when available."""
    content_length = request.headers.get("content-length")
    if not content_length:
        return

    try:
        size_bytes = int(content_length)
    except ValueError:
        return

    max_bytes = MAX_REQUEST_SIZE_MB * 1024 * 1024
    if size_bytes > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Request too large. Max allowed payload is {MAX_REQUEST_SIZE_MB} MB.",
        )


def parse_dietary_preferences(raw: str | None) -> dict[str, Any]:
    """Parse and validate dietary_preferences form JSON.

    Validation is strict for known fields but tolerant to unknown keys.
    """
    if not raw or not raw.strip():
        return {}

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="dietary_preferences must be valid JSON",
        ) from exc

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="dietary_preferences must be a JSON object",
        )

    try:
        validated = DietaryPreferences(**payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "message": "Invalid dietary_preferences payload",
                "errors": exc.errors(),
            },
        ) from exc

    return _model_dump(validated)
