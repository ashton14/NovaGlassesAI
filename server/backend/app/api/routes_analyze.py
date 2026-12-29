from __future__ import annotations

import math

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.api.deps import get_app_settings, get_pipeline, require_api_key
from app.config import DEFAULT_PROMPT, Settings
from app.errors import ImageTooLargeError, InvalidInputError
from app.schemas import AnalyzeJSONRequest, AnalyzeResponse
from app.services.geometry import load_roi_json
from app.services.imaging import decode_base64_image, decode_image
from app.services.pipeline import AnalysisPipeline

router = APIRouter(dependencies=[Depends(require_api_key)])

_CHUNK = 1024 * 1024


async def _read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    buf = bytearray()
    while chunk := await upload.read(_CHUNK):
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise ImageTooLargeError(f"Image exceeds {max_bytes // (1024 * 1024)} MB limit.")
    return bytes(buf)


def _parse_fov(raw: str | None) -> float | None:
    """Lenient: the iOS client may send an empty field when the FOV is unknown."""
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise InvalidInputError(f"fov_deg must be a number, got {raw!r}.") from None
    if not math.isfinite(value):
        raise InvalidInputError("fov_deg must be finite.")
    return value


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    image: UploadFile = File(..., description="JPEG or PNG photo from the glasses."),
    prompt: str = Form(DEFAULT_PROMPT),
    fov_deg: str | None = Form(None, description="Horizontal field of view in degrees."),
    roi_json: str | None = Form(None, description='e.g. {"x":0.4,"y":0.4,"w":0.2,"h":0.2} (normalized).'),
    target: str | None = Form(None, description="Object to measure, e.g. 'red chair'. Defaults to parsing the prompt."),
    pipeline: AnalysisPipeline = Depends(get_pipeline),
    settings: Settings = Depends(get_app_settings),
) -> AnalyzeResponse:
    fov = _parse_fov(fov_deg)
    roi = load_roi_json(roi_json)
    data = await _read_limited(image, settings.max_upload_bytes)
    img = await run_in_threadpool(decode_image, data, settings.max_upload_bytes)
    return await run_in_threadpool(pipeline.run, img, prompt, fov, roi, target)


@router.post("/analyze/json", response_model=AnalyzeResponse)
async def analyze_json(
    body: AnalyzeJSONRequest,
    pipeline: AnalysisPipeline = Depends(get_pipeline),
    settings: Settings = Depends(get_app_settings),
) -> AnalyzeResponse:
    """Same as /analyze but with a base64 image in a JSON body; handy for curl, Postman and tests."""
    img = await run_in_threadpool(decode_base64_image, body.image_base64, settings.max_upload_bytes)
    return await run_in_threadpool(pipeline.run, img, body.prompt, body.fov_deg, body.roi, body.target)
