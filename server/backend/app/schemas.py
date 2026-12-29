"""Request / response models. Field names match the iOS companion app contract."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.config import DEFAULT_PROMPT


class DimensionsMeters(BaseModel):
    width: float
    height: float
    # Front-to-back, from the visible part of the object; null when it couldn't be measured.
    depth: float | None = None


class PipelineInfo(BaseModel):
    depth_model: str
    detector_model: str | None = None
    latency_ms: int
    fov_deg: float | None = None  # horizontal field of view used
    fov_source: str | None = None  # "request" (the app's fov_deg) or "default" (calibrated default)


class ObjectMeasurement(BaseModel):
    """One measured object. The top-level fields of AnalyzeResponse repeat the first of these."""

    label: str | None = None  # what the answer calls it, e.g. "cat on the left"; null for an unnamed object
    measured: str  # "detection" | "roi" | "center_object" | "center"
    distance_meters: float | None
    distance_feet: float | None
    estimated_dimensions_meters: DimensionsMeters | None = None
    elevation_meters: float | None = None  # bottom of the object above the floor, when asked
    bbox: list[int] | None = None  # [x0, y0, x1, y1] in the uploaded image's pixels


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
    objects: list[ObjectMeasurement] = Field(
        default_factory=list, description="Every measured object, in the order asked (first = the top-level fields)."
    )
    asked: list[str] = Field(
        default_factory=list,
        description='What the question asked for, in order: "distance" | "height" | "width" | "length" | "size" | '
        '"elevation". The answer leads with the first. Never empty: a question that names nothing is ["distance"].',
    )
    relation: str | None = None  # "compare_distance" | "compare_size" | "gap" | "fit" when the question asked one
    gap_meters: float | None = None  # closest distance between the first two objects, for "how far apart"
    depth_scale: float | None = None  # factor applied to depth from a standard-size object (1.0 = none)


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
