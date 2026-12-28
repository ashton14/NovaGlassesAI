"""Request / response models. Field names match the iOS companion app contract."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.config import DEFAULT_PROMPT


class DimensionsMeters(BaseModel):
    width: float
    height: float
    # Front-to-back, from the visible part of the object; null when it couldn't be measured.
    depth: float | None = None
    # Why depth is or isn't there: "measured"; "face_on" (only the object's front shows, turning to see a side
    # would help); "no_outline" (no object mask, only a box); "fit_failed" (the 3D fit found too few points).
    depth_status: Literal["measured", "face_on", "no_outline", "fit_failed"] | None = None


class PipelineInfo(BaseModel):
    depth_model: str
    detector_model: str | None = None
    latency_ms: int
    fov_deg: float | None = None  # horizontal field of view used
    fov_source: str | None = None  # "request" (the app's fov_deg) or "default" (calibrated default)


class AnalyzeResponse(BaseModel):
    answer: str
    spoken_answer: str
    distance_meters: float | None
    distance_feet: float | None
    estimated_dimensions_meters: DimensionsMeters | None = None
    confidence_note: str
    measured: str | None = None  # "detection" | "roi" | "center_object" | "center"
    bbox: list[int] | None = Field(
        None, description="Measured region [x0, y0, x1, y1] in the uploaded image's pixels (tight box for a mask)."
    )
    pipeline: PipelineInfo


class HealthResponse(BaseModel):
    status: str
    depth_model: str
    device: str
    detectors_enabled: list[str]
    error: str | None = None


class AnalyzeJSONRequest(BaseModel):
    """Testing-friendly alternative to multipart: the image travels as base64 (data: URIs accepted)."""

    image_base64: str
    prompt: str = DEFAULT_PROMPT
    fov_deg: float | None = None
    target: str | None = Field(None, description="Object to measure, e.g. 'red chair'. Defaults to parsing the prompt.")
    roi: dict[str, Any] | None = Field(
        None, description='{"x":..,"y":..,"w":..,"h":..} normalized 0-1 (or pixels, or "units":"px").'
    )
