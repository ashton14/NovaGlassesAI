"""The analysis pipeline: image + prompt -> target object -> depth -> distance/size -> spoken answer.

Target selection, in order:
1. An explicit ROI from the client.
2. The object named in the prompt (or the ``target`` field), found by a detector and refined by a segmenter.
3. With a segmenter but no named object: whatever object is under the image center.
4. The plain center box.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from app.config import Settings
from app.models.base import DepthEstimator, Detection, Detector, ParsedQuery, QueryParser, Segmenter
from app.schemas import AnalyzeResponse, DimensionsMeters, PipelineInfo
from app.services import geometry
from app.services.geometry import PixelBox
from app.services.phrasing import M_TO_FT, build_answer
from app.services.query import RuleQueryParser

log = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z]+")


@dataclass
class Target:
    kind: str  # "roi" | "detection" | "center_object" | "center"
    box: PixelBox
    mask: np.ndarray | None = None
    label: str | None = None
    models: tuple[str, ...] = ()  # detector / segmenter model ids that produced this target
    not_found: str | None = None  # object the user asked for but no detector found


class AnalysisPipeline:
    def __init__(
        self,
        depth: DepthEstimator,
        detectors: list[Detector],
        settings: Settings,
        segmenter: Segmenter | None = None,
        parser: QueryParser | None = None,
    ):
        self.depth = depth
        self.detectors = detectors
        self.segmenter = segmenter
        self.parser = parser or RuleQueryParser()
        self._rules = RuleQueryParser()
        self.settings = settings

    @property
    def detector_names(self) -> list[str]:
        names = [d.name for d in self.detectors]
        return names + ([self.segmenter.name] if self.segmenter else [])

    def run(
        self,
        image: Image.Image,
        prompt: str,
        fov_deg: float | None = None,
        roi: dict[str, Any] | None = None,
        target: str | None = None,
    ) -> AnalyzeResponse:
        t0 = time.perf_counter()
        orig_w, orig_h = image.size
        hfov = fov_deg if fov_deg is not None else geometry.default_hfov(orig_w, orig_h, self.settings.default_hfov_deg)
        geometry.focal_from_hfov(orig_w, hfov)  # validates the FOV

        # Validate the ROI (in original-image coordinates) before spending time on inference.
        roi_box = geometry.parse_roi(roi, orig_w, orig_h)

        # Every model works at <= ~1024 px internally, so a 12 MP photo only costs time. Distance and size depend
        # on angles and proportions, not pixel count, so shrinking first doesn't change the answer.
        limit = self.settings.max_image_side
        if limit and max(orig_w, orig_h) > limit:
            scale = limit / max(orig_w, orig_h)
            image = image.resize(
                (max(1, round(orig_w * scale)), max(1, round(orig_h * scale))), Image.Resampling.BILINEAR,
                reducing_gap=2.0,
            )
            if roi_box is not None:
                sx, sy = image.width / orig_w, image.height / orig_h
                roi_box = PixelBox(
                    int(roi_box.x0 * sx), int(roi_box.y0 * sy),
                    max(int(roi_box.x0 * sx) + 1, round(roi_box.x1 * sx)),
                    max(int(roi_box.y0 * sy) + 1, round(roi_box.y1 * sy)),
                )
        width, height = image.size
        focal_px = geometry.focal_from_hfov(width, hfov)
        parsed = self._parse(prompt)
        query = (target or "").strip() or parsed.target
        chosen = self._choose_target(image, query, roi_box, parsed.side)
        t_target = time.perf_counter()

        depth = self.depth.predict(image, focal_px)
        t_depth = time.perf_counter()

        # Distance is straight-line (what a tape measure gives); size uses z-depth (what the pinhole model needs).
        region = geometry.region_depth(geometry.ray_distance(depth.depth_m, focal_px), chosen.box, chosen.mask)
        z_region = geometry.region_depth(depth.depth_m, chosen.box, chosen.mask) if region else None
        distance_m = region.median_m if region else None
        mixed = bool(region and region.spread_ratio > self.settings.high_spread_ratio)

        dims: tuple[float, float] | None = None
        depth_side: float | None = None
        depth_status: str | None = None
        cut_off = False
        if distance_m is not None and chosen.kind != "center":
            size_box = geometry.mask_bbox(chosen.mask) if chosen.mask is not None else chosen.box
            if size_box is not None:
                dims = geometry.metric_size(size_box, z_region.median_m if z_region else distance_m, focal_px)
                cut_off = chosen.kind == "detection" and geometry.touches_edge(size_box, width, height)
                if chosen.mask is not None:
                    dims, depth_side, depth_status = self._measure_3d(depth.depth_m, chosen.mask, focal_px, dims)
                else:
                    depth_status = "no_outline"

        phrasing = build_answer(
            distance_m=distance_m,
            target_kind=chosen.kind,
            label=chosen.label,
            dimensions_m=dims,
            depth_m=depth_side,
            prompt=prompt,
            mixed_depth=mixed,
            not_found=chosen.not_found,
            cut_off=cut_off,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000)
        log.info(
            "analyze %dx%d->%dx%d query=%r target=%s label=%r detect=%.0fms depth=%.0fms total=%dms distance=%s",
            orig_w, orig_h, width, height, query, chosen.kind, chosen.label, (t_target - t0) * 1000,
            (t_depth - t_target) * 1000, latency_ms,
            f"{distance_m:.2f}m" if distance_m is not None else "none",
        )

        return AnalyzeResponse(
            answer=phrasing.answer,
            spoken_answer=phrasing.spoken_answer,
            distance_meters=round(distance_m, 2) if distance_m is not None else None,
            distance_feet=round(distance_m * M_TO_FT, 1) if distance_m is not None else None,
            estimated_dimensions_meters=DimensionsMeters(
                width=round(dims[0], 2),
                height=round(dims[1], 2),
                depth=round(depth_side, 2) if depth_side is not None else None,
                depth_status=depth_status,
            )
            if dims
            else None,
            confidence_note=self._confidence_note(
                chosen, hfov, fov_deg is not None, region is not None, mixed, depth_status == "measured"
            ),
            measured=chosen.kind,
            bbox=self._bbox_in_original(chosen, orig_w / width, orig_h / height),
            pipeline=PipelineInfo(
                depth_model=depth.model_id,
                detector_model=" + ".join(chosen.models) or None,
                latency_ms=latency_ms,
                fov_deg=hfov,
                fov_source="request" if fov_deg is not None else "default",
            ),
        )

    @staticmethod
    def _measure_3d(
        depth_m: np.ndarray, mask: np.ndarray, focal_px: float, flat: tuple[float, float]
    ) -> tuple[tuple[float, float], float | None, str]:
        """Correct the flat (pinhole) width and height with the object's upright 3D box.

        A flat width is wrong for an object at an angle: a long object turned away looks short, and a box seen
        from its corner looks as wide as its diagonal. A flat height is wrong for an object seen from above, which
        shows its top as extra height. The 3D box follows the object's real sides. Each correction is bounded so
        noisy depth can't run away: width stays within 0.6-3x the flat width, and height is only taken from 3D
        when a floor or table showed which way is up. Depth (front to back) is reported when the visible part of
        the object has any. Also returns the depth status: "measured", "face_on" or "fit_failed".
        """
        box = geometry.object_box(depth_m, mask, focal_px, geometry.estimate_up(depth_m, focal_px))
        if box is None:
            return flat, None, "fit_failed"
        w, h = flat
        if 0.6 * w <= box.width <= 3 * w:
            w = box.width
        if box.up_from_scene and 0.2 * h <= box.height <= 1.5 * h:
            h = box.height
        return (w, h), box.depth, ("measured" if box.depth is not None else "face_on")

    # ------------------------------------------------------------------ question understanding

    def _parse(self, prompt: str) -> ParsedQuery:
        """Ask the configured parser; fall back to word rules if it fails or gives an unusable answer."""
        if not isinstance(self.parser, RuleQueryParser):
            t0 = time.perf_counter()
            try:
                parsed = self.parser.parse(prompt)
            except Exception:
                log.exception("Query parser failed; falling back to rules")
                parsed = None
            log.info("parser %r -> %s (%.0fms)", prompt, parsed, (time.perf_counter() - t0) * 1000)
            if parsed is not None:
                return parsed
        return self._rules.parse(prompt)

    # ------------------------------------------------------------------ target selection

    def _choose_target(
        self, image: Image.Image, query: str | None, roi_box: PixelBox | None, side: str | None = None
    ) -> Target:
        width, height = image.size
        center = Target("center", geometry.center_box(width, height, self.settings.center_fraction))

        if roi_box is not None:
            return self._refine_roi(image, roi_box)

        if query and self.detectors:
            picked = self._best_detection(image, query, side)
            if picked is None:
                center.not_found = query
                return center
            det, model_id = picked
            box = geometry.box_from_xyxy(det.box_xyxy, width, height)
            if box is not None:
                mask = det.mask if det.mask is not None and det.mask.shape == (height, width) else None
                models: tuple[str, ...] = (model_id,)
                if mask is None and self.segmenter is not None:
                    mask = self._safe_segment(image, box=det.box_xyxy)
                    if mask is not None:
                        models += (self.segmenter.model_id,)
                return Target("detection", box, mask, det.label, models)

        if self.segmenter is not None:
            mask = self._safe_segment(image, point=(width / 2, height / 2))
            if mask is not None and mask.mean() <= self.settings.max_center_mask_fraction:
                box = geometry.mask_bbox(mask)
                if box is not None:
                    return Target("center_object", box, mask, None, (self.segmenter.model_id,))

        return center

    def _refine_roi(self, image: Image.Image, roi_box: PixelBox) -> Target:
        """With a segmenter, an ROI box becomes a tight object mask; without one, the box is used as-is."""
        if self.segmenter is not None:
            mask = self._safe_segment(image, box=(roi_box.x0, roi_box.y0, roi_box.x1, roi_box.y1))
            if mask is not None:
                # Keep the mask inside the user's box so a leaky mask can't measure the background.
                clipped = np.zeros_like(mask)
                clipped[roi_box.y0 : roi_box.y1, roi_box.x0 : roi_box.x1] = mask[
                    roi_box.y0 : roi_box.y1, roi_box.x0 : roi_box.x1
                ]
                if clipped.any():
                    return Target("roi", roi_box, clipped, None, (self.segmenter.model_id,))
        return Target("roi", roi_box)

    def _safe_segment(self, image: Image.Image, **prompt) -> np.ndarray | None:
        try:
            return self.segmenter.segment(image, **prompt)
        except Exception:  # a segmenter failure should degrade to box/center, not fail the request
            log.exception("Segmenter failed; falling back to box")
            return None

    def _best_detection(
        self, image: Image.Image, query: str, side: str | None = None
    ) -> tuple[Detection, str] | None:
        """Prefer detections whose label matches the query; then the requested side ("the cat on the left")
        or else the one covering the image center; then score."""
        width, height = image.size
        cx, cy = width / 2, height / 2
        query_words = set(_WORD_RE.findall(query.lower()))
        best: tuple[float, Detection, str] | None = None
        for detector in self.detectors:
            for det in detector.detect(image, query):
                if det.score < self.settings.detector_min_score:
                    continue
                x0, y0, x1, y1 = det.box_xyxy
                rank = det.score
                if set(_WORD_RE.findall(det.label.lower())) & query_words:
                    rank += 1.0
                bx, by = (x0 + x1) / 2, (y0 + y1) / 2
                if side is not None:
                    position = {"left": 1 - bx / width, "right": bx / width, "top": 1 - by / height,
                                "bottom": by / height}[side]
                    rank += 1.0 * position
                else:
                    if x0 <= cx <= x1 and y0 <= cy <= y1:
                        rank += 0.5
                    # Small bonus for being near the center, so the object you're looking at wins ties.
                    dist = ((bx - cx) ** 2 + (by - cy) ** 2) ** 0.5 / (0.5 * (width**2 + height**2) ** 0.5)
                    rank += 0.25 * (1 - min(1.0, dist))
                if best is None or rank > best[0]:
                    best = (rank, det, detector.model_id)
        return (best[1], best[2]) if best else None

    @staticmethod
    def _bbox_in_original(target: Target, sx: float, sy: float) -> list[int]:
        """The measured region as [x0, y0, x1, y1] in the uploaded photo's pixels (tight box for a mask)."""
        box = (geometry.mask_bbox(target.mask) if target.mask is not None else None) or target.box
        return [round(box.x0 * sx), round(box.y0 * sy), round(box.x1 * sx), round(box.y1 * sy)]

    @staticmethod
    def _confidence_note(
        target: Target, hfov: float, fov_given: bool, have_depth: bool, mixed: bool, depth_measured: bool = False
    ) -> str:
        fov_note = (
            f"Field of view {hfov:g} deg from the app (fov_deg)." if fov_given
            else f"Field of view {hfov:g} deg assumed (calibrated default; no fov_deg sent)."
        )
        if not have_depth:
            return f"Not enough valid depth in the region to estimate distance. {fov_note}"
        if target.kind in ("detection", "center_object"):
            seg = "an object mask" if target.mask is not None else "a detector bounding box"
            where = f"measured on {seg} from {' + '.join(target.models)}"
        elif target.kind == "roi":
            where = ("measured on an object mask inside the selected box" if target.mask is not None
                     else "measured on the selected box; size assumes it tightly fits the object")
        else:
            where = "measured at the center of the view with no object mask"
        note = f"Single-image metric depth estimate, {where}. {fov_note}"
        if target.kind == "center" and target.not_found:
            note += f" Could not find '{target.not_found}', so the center of the view was measured."
        if mixed:
            note += " Depth varies widely inside the region."
        if depth_measured:
            note += " Object depth (front to back) is what's visible and may be low."
        return note
