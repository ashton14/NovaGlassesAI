"""The analysis pipeline: image + prompt -> depth -> region -> distance/size -> spoken answer."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from app.config import Settings
from app.models.base import DepthEstimator, Detection, Detector
from app.services import geometry
from app.services.geometry import PixelBox
from app.services.phrasing import M_TO_FT, build_answer
from app.schemas import AnalyzeResponse, DimensionsMeters, PipelineInfo

log = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z]+")


@dataclass
class Target:
    kind: str  # "center" | "roi" | "detection"
    box: PixelBox
    mask: np.ndarray | None = None
    label: str | None = None
    detector_model: str | None = None


class AnalysisPipeline:
    def __init__(self, depth: DepthEstimator, detectors: list[Detector], settings: Settings):
        self.depth = depth
        self.detectors = detectors
        self.settings = settings

    @property
    def detector_names(self) -> list[str]:
        return [d.name for d in self.detectors]

    def run(
        self,
        image: Image.Image,
        prompt: str,
        fov_deg: float | None = None,
        roi: dict[str, Any] | None = None,
    ) -> AnalyzeResponse:
        t0 = time.perf_counter()
        width, height = image.size
        focal_px = geometry.focal_from_hfov(width, fov_deg if fov_deg is not None else self.settings.default_hfov_deg)

        # Validate the ROI before spending time on inference.
        roi_box = geometry.parse_roi(roi, width, height)
        target = self._choose_target(image, prompt, roi_box)
        t_target = time.perf_counter()

        depth = self.depth.predict(image, focal_px)
        t_depth = time.perf_counter()

        region = geometry.region_depth(depth.depth_m, target.box, target.mask)
        distance_m = region.median_m if region else None
        mixed = bool(region and region.spread_ratio > self.settings.high_spread_ratio)

        dims: tuple[float, float] | None = None
        if distance_m is not None and target.kind != "center":
            size_box = geometry.mask_bbox(target.mask) if target.mask is not None else target.box
            if size_box is not None:
                dims = geometry.metric_size(size_box, distance_m, focal_px)

        phrasing = build_answer(
            distance_m=distance_m,
            target_kind=target.kind,
            label=target.label,
            dimensions_m=dims,
            prompt=prompt,
            mixed_depth=mixed,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000)
        log.info(
            "analyze %dx%d target=%s detect=%.0fms depth=%.0fms total=%dms distance=%s",
            width, height, target.kind, (t_target - t0) * 1000, (t_depth - t_target) * 1000, latency_ms,
            f"{distance_m:.2f}m" if distance_m is not None else "none",
        )

        return AnalyzeResponse(
            answer=phrasing.answer,
            spoken_answer=phrasing.spoken_answer,
            distance_meters=round(distance_m, 2) if distance_m is not None else None,
            distance_feet=round(distance_m * M_TO_FT, 1) if distance_m is not None else None,
            estimated_dimensions_meters=DimensionsMeters(width=round(dims[0], 2), height=round(dims[1], 2))
            if dims
            else None,
            confidence_note=self._confidence_note(target, fov_deg is not None, region is not None, mixed),
            pipeline=PipelineInfo(
                depth_model=depth.model_id, detector_model=target.detector_model, latency_ms=latency_ms
            ),
        )

    # ------------------------------------------------------------------ helpers

    def _choose_target(self, image: Image.Image, prompt: str, roi_box: PixelBox | None) -> Target:
        width, height = image.size
        if roi_box is not None:
            return Target("roi", roi_box)
        if self.detectors:
            picked = self._best_detection(image, prompt)
            if picked is not None:
                det, model_id = picked
                box = geometry.box_from_xyxy(det.box_xyxy, width, height)
                if box is not None:
                    mask = det.mask if det.mask is not None and det.mask.shape == (height, width) else None
                    return Target("detection", box, mask, det.label, model_id)
        return Target("center", geometry.center_box(width, height, self.settings.center_fraction))

    def _best_detection(self, image: Image.Image, prompt: str) -> tuple[Detection, str] | None:
        """Prefer detections named in the prompt, then those covering the image center, then confidence."""
        width, height = image.size
        cx, cy = width / 2, height / 2
        prompt_words = set(_WORD_RE.findall(prompt.lower()))
        best: tuple[float, Detection, str] | None = None
        for detector in self.detectors:
            for det in detector.detect(image, prompt):
                if det.score < self.settings.detector_min_score:
                    continue
                x0, y0, x1, y1 = det.box_xyxy
                rank = det.score
                if set(_WORD_RE.findall(det.label.lower())) & prompt_words:
                    rank += 1.0
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    rank += 0.5
                if best is None or rank > best[0]:
                    best = (rank, det, detector.model_id)
        return (best[1], best[2]) if best else None

    @staticmethod
    def _confidence_note(target: Target, fov_given: bool, have_depth: bool, mixed: bool) -> str:
        if not have_depth:
            return "Not enough valid depth in the region to estimate distance."
        calib = "without camera calibration" if not fov_given else "using the provided field of view but no full calibration"
        if target.kind == "detection":
            seg = "object mask" if target.mask is not None else "detector bounding box"
            note = f"Single-image metric depth estimate {calib}, using a {seg} from {target.detector_model}."
        elif target.kind == "roi":
            note = f"Single-image metric depth estimate {calib}; size assumes the selected box tightly fits the object."
        else:
            note = f"Single-image metric depth estimate {calib} or object mask."
        if mixed:
            note += " Depth varies widely inside the region."
        return note
