from __future__ import annotations

import secrets

from fastapi import Request

from app.config import Settings
from app.errors import ModelUnavailableError, UnauthorizedError
from app.services.pipeline import AnalysisPipeline


def require_api_key(request: Request) -> None:
    expected = request.app.state.settings.api_key
    if not expected:
        return
    supplied = request.headers.get("x-api-key", "")
    auth = request.headers.get("authorization", "")
    if not supplied and auth.lower().startswith("bearer "):
        supplied = auth[7:].strip()
    if not secrets.compare_digest(supplied.encode(), expected.encode()):
        raise UnauthorizedError("Missing or invalid API key.")


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_pipeline(request: Request) -> AnalysisPipeline:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        reason = getattr(request.app.state, "load_error", None) or "models not loaded"
        raise ModelUnavailableError(f"Analysis unavailable: {reason}")
    return pipeline
