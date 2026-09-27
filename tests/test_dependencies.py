"""Lightweight dependency and validation smoke tests."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi import HTTPException
from starlette.requests import Request

from api.dependencies import enforce_request_size, parse_dietary_preferences, require_api_key


def _build_request(headers: dict[str, str]) -> Request:
    raw_headers = [
        (key.lower().encode("latin-1"), value.encode("latin-1"))
        for key, value in headers.items()
    ]
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": "/api/v1/tasks/generate-diet-plan",
        "headers": raw_headers,
    }
    return Request(scope)


class ParseDietaryPreferencesTests(unittest.TestCase):
    def test_valid_payload_allows_known_fields(self) -> None:
        payload = (
            '{"diet_type":"vegetarian","meal_frequency":4,'
            '"allergies":["peanut"],"unknown":"ignored"}'
        )

        parsed = parse_dietary_preferences(payload)

        self.assertEqual(parsed["diet_type"], "vegetarian")
        self.assertEqual(parsed["meal_frequency"], 4)
        self.assertEqual(parsed["allergies"], ["peanut"])
        self.assertNotIn("unknown", parsed)

    def test_invalid_payload_is_rejected(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            parse_dietary_preferences('{"meal_frequency":0}')

        self.assertEqual(ctx.exception.status_code, 422)


class RequireApiKeyTests(unittest.IsolatedAsyncioTestCase):
    async def test_development_mode_allows_missing_api_key(self) -> None:
        with patch("api.dependencies.API_KEY", ""), patch("api.dependencies.IS_PRODUCTION", False):
            result = await require_api_key(None)

        self.assertIsNone(result)

    async def test_production_mode_rejects_missing_server_key(self) -> None:
        with (
            patch("api.dependencies.API_KEY", ""),
            patch("api.dependencies.IS_PRODUCTION", True),
            patch("api.dependencies.APP_ENV", "production"),
        ):
            with self.assertRaises(HTTPException) as ctx:
                await require_api_key(None)

        self.assertEqual(ctx.exception.status_code, 503)


class RequestSizeGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_oversized_payload(self) -> None:
        request = _build_request({"content-length": "1048577"})

        with patch("api.dependencies.MAX_REQUEST_SIZE_MB", 1):
            with self.assertRaises(HTTPException) as ctx:
                await enforce_request_size(request)

        self.assertEqual(ctx.exception.status_code, 413)

    async def test_allows_small_payload(self) -> None:
        request = _build_request({"content-length": "1024"})

        with patch("api.dependencies.MAX_REQUEST_SIZE_MB", 1):
            await enforce_request_size(request)


if __name__ == "__main__":
    unittest.main()
