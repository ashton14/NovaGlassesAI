from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, response_model_exclude_none=True)
def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        return HealthResponse(
            status="degraded",
            depth_model=settings.depth_model_id,
            device="unavailable",
            detectors_enabled=settings.detector_names + ([settings.segmenter] if settings.segmenter else []),
            error=getattr(request.app.state, "load_error", None),
        )
    return HealthResponse(
        status="ok",
        depth_model=pipeline.depth.model_id,
        device=pipeline.depth.device,
        detectors_enabled=pipeline.detector_names,
    )
