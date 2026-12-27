"""FastAPI entry point: ``uvicorn app.main:app --host 0.0.0.0 --port 8000`` (run from backend/)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import routes_analyze, routes_health
from app.config import Settings, get_settings
from app.errors import AppError
from app.models.registry import build_depth, build_detectors, build_parser, build_segmenter
from app.services.pipeline import AnalysisPipeline

log = logging.getLogger("nova")


def build_pipeline(settings: Settings) -> AnalysisPipeline:
    """Load every configured model. Slow (seconds); call once per process."""
    depth = build_depth(settings)
    detectors = build_detectors(settings)
    segmenter = build_segmenter(settings)
    parser = build_parser(settings)
    # Let detectors ask the LLM whether e.g. a "shoe" detection could be the "slipper" asked about.
    same_kind = getattr(parser, "same_kind", None)
    for detector in detectors:
        if same_kind is not None and hasattr(detector, "same_kind"):
            detector.same_kind = same_kind
    log.info(
        "Ready: depth=%s device=%s detectors=%s segmenter=%s parser=%s",
        depth.model_id, depth.device, settings.detector_names, settings.segmenter or None, parser.model_id,
    )
    return AnalysisPipeline(depth, detectors, settings, segmenter, parser)


def create_app(settings: Settings | None = None, pipeline: AnalysisPipeline | None = None) -> FastAPI:
    """Build the API. Pass ``pipeline`` to reuse already-loaded models (e.g. restored from a Modal snapshot);
    otherwise models load at startup."""
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.load_error = None
        if pipeline is not None:
            app.state.pipeline = pipeline
            yield
            return
        app.state.pipeline = None
        try:
            app.state.pipeline = build_pipeline(settings)
        except Exception as exc:  # keep serving /health so the failure is visible
            log.exception("Model loading failed")
            if settings.fail_on_model_error:
                raise
            app.state.load_error = f"{type(exc).__name__}: {exc}"
        yield

    app = FastAPI(title="NovaGlassesAI Server", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.pipeline = None
    app.state.load_error = "starting up"

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    app.include_router(routes_health.router)
    app.include_router(routes_analyze.router)
    return app


app = create_app()
