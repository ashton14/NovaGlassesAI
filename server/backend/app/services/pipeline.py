"""The analysis pipeline: image + prompt -> target objects -> depth -> distance/size -> spoken answer.

Target selection, in order:
1. An explicit ROI from the client.
2. The objects named in the prompt (or the ``target`` field), found by a detector (trying other names for each if
   the first finds nothing) and refined by a segmenter. Several objects can be measured in one question.
3. With a segmenter but no named object: whatever object is under the image center.
4. The plain center box.

Depth runs alongside question parsing and detection, since it doesn't depend on them.
"""

from __future__ import annotations

import logging
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from PIL import Image

from app.config import Settings
from app.models.base import DepthEstimator, Detection, Detector, ObjectQuery, ParsedQuery, QueryParser, Segmenter
from app.schemas import AnalyzeResponse, DimensionsMeters, ObjectMeasurement, PipelineInfo
from app.services import geometry, sizes
from app.services.geometry import PixelBox
from app.services.phrasing import M_TO_FT, Item, build_answer, build_multi_answer, measurement_intents, wants_metric
from app.services.query import RuleQueryParser, extract_relation

log = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z]+")
_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth")
# Relations that need two things to compare: one object named for them means "which of these ..." (all of them).
_PAIR_RELATIONS = ("compare_distance", "compare_size", "gap")


@dataclass
class Target:
    kind: str  # "roi" | "detection" | "center_object" | "center"
    box: PixelBox
    mask: np.ndarray | None = None
    label: str | None = None  # what the answer calls it ("cat on the left")
    models: tuple[str, ...] = ()  # detector / segmenter model ids that produced this target
    not_found: str | list[str] | None = None  # objects the user asked for but no detector found
    name: str | None = None  # the plain object name ("cat"), for size lookups


@dataclass
class Measured:
    target: Target
    distance_m: float | None = None
    dims: tuple[float, float] | None = None
    depth_side: float | None = None
    elevation_m: float | None = None
    cut_off: bool = False
    mixed: bool = False
    implausible: str | None = None  # "big" | "small": the size is far off what the object can be
    implausible_sure: bool = False  # from the size table (say it in the answer), not the LLM (fine print only)
    scale: float | None = None  # factor this object's standard size called for
    points: np.ndarray | None = None  # 3D points (z-depth), kept for the gap between objects


_UNIT_RE = re.compile(r"\b(meters?|metres?|metric|cm|centimet(?:er|re)s?|mm|feet|foot|ft|inch(?:es)?|yards?|"
                      r"imperial)\b", re.IGNORECASE)
_PLACE_WORDS = (r"on|in|at|by|near|behind|under|over|above|below|beside|across|inside|outside|next to|against|"
                r"toward|towards|into|onto|past|along|up|down")


def _in_prompt(name: str, prompt: str) -> bool:
    """True when some word of ``name`` (plural or not) is in the prompt: "plant" for "both plants"."""
    text = prompt.lower()
    return any((w[:-1] if len(w) > 3 and w.endswith("s") else w) in text for w in _WORD_RE.findall(name.lower()))


def _only_a_place(name: str, prompt: str) -> bool:
    """True when ``name`` turns up in the prompt only right after a location word ("across the street")."""
    text = prompt.lower()
    pattern = re.escape(name)
    anywhere = len(re.findall(rf"\b{pattern}\b", text))
    as_place = len(re.findall(rf"\b(?:{_PLACE_WORDS})\s+(?:the|a|an|my|your|that|this|our)?\s*{pattern}\b", text))
    return anywhere > 0 and anywhere == as_place


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _singular(name: str) -> str:
    words = name.split()
    last = words[-1]
    if len(last) > 3 and last.endswith("s") and not last.endswith("ss"):
        last = last[:-2] if last.endswith(("ches", "shes", "xes")) else last[:-1]
    return " ".join(words[:-1] + [last])


def _position_names(name: str, n: int) -> list[str]:
    """Names for several of the same thing, left to right."""
    if n == 1:
        return [name]
    if n == 2:
        return [f"{name} on the left", f"{name} on the right"]
    if n == 3:
        return [f"{name} on the left", f"{name} in the middle", f"{name} on the right"]
    return [f"{_ORDINALS[i]} {name} from the left" for i in range(n)]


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

        # Depth needs only the image, so it runs while the question is parsed and the objects are found. A pool per
        # request (cheap) keeps no threads alive between requests, e.g. when Modal snapshots the process.
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nova-depth")
        depth_future = pool.submit(self.depth.predict, image, focal_px)
        try:
            parsed = self._parse(prompt)
            objects = list(parsed.objects)
            if (target or "").strip():
                objects = [ObjectQuery(target.strip(), parsed.side)]
            relation = parsed.relation
            if relation in _PAIR_RELATIONS and len(objects) == 1 and not objects[0].all:
                objects[0] = replace(objects[0], all=True)  # "which cat is closer": compare every cat
            intents = list(parsed.measures) or measurement_intents(prompt)
            metric = {"metric": True, "imperial": False}.get(parsed.units, wants_metric(prompt))
            targets, missing = self._choose_targets(image, objects, roi_box)
            t_target = time.perf_counter()
            depth = depth_future.result()
        finally:
            pool.shutdown(wait=True)
        t_depth = time.perf_counter()

        ray = geometry.ray_distance(depth.depth_m, focal_px)
        ground_cache: list = []

        def ground():
            if not ground_cache:
                ground_cache.append(geometry.estimate_ground(depth.depth_m, focal_px))
            return ground_cache[0]

        measured = [
            self._measure(t, depth.depth_m, ray, focal_px, width, height, ground, "elevation" in intents,
                          relation == "gap")
            for t in targets
        ]
        depth_scale, scaled_to = self._apply_reference_scale(measured)
        if self.settings.plausibility_check:
            ask = getattr(self.parser, "typical_size", None)
            for m in measured:
                if m.target.kind == "detection" and m.scale is None:
                    m.implausible, m.implausible_sure = sizes.plausibility(
                        m.target.name or m.target.label, m.dims, m.cut_off, ask
                    )
        gap_m = self._gap(measured, width, height, focal_px, depth_scale) if relation == "gap" else None

        primary = measured[0]
        chosen = primary.target
        several = len(measured) > 1 or (len(objects) > 1 and bool(missing) and chosen.kind == "detection")
        if several:
            items = [
                Item(m.target.label or "object", m.distance_m, m.dims, m.depth_side, m.elevation_m, m.cut_off,
                     m.mixed, m.implausible if m.implausible_sure else None)
                for m in measured
            ]
            phrasing = build_multi_answer(items, relation=relation, intents=intents, metric=metric,
                                          missing=missing, gap_m=gap_m, scaled_to=scaled_to)
        else:
            phrasing = build_answer(
                distance_m=primary.distance_m,
                target_kind=chosen.kind,
                label=chosen.label,
                dimensions_m=primary.dims,
                depth_m=primary.depth_side,
                prompt=prompt,
                mixed_depth=primary.mixed,
                not_found=chosen.not_found,
                cut_off=primary.cut_off,
                intents=intents,
                metric=metric,
                elevation_m=primary.elevation_m,
                implausible=primary.implausible if primary.implausible_sure else None,
                scaled_to=scaled_to,
            )
        latency_ms = round((time.perf_counter() - t0) * 1000)
        log.info(
            "analyze %dx%d->%dx%d objects=%s relation=%s targets=%s detect=%.0fms depth-wait=%.0fms total=%dms "
            "distances=%s scale=%s",
            orig_w, orig_h, width, height, [o.name for o in objects], relation,
            [(m.target.kind, m.target.label) for m in measured], (t_target - t0) * 1000,
            (t_depth - t_target) * 1000, latency_ms,
            [f"{m.distance_m:.2f}m" if m.distance_m is not None else "none" for m in measured], depth_scale,
        )

        sx, sy = orig_w / width, orig_h / height
        models = tuple(dict.fromkeys(mid for m in measured for mid in m.target.models))
        return AnalyzeResponse(
            answer=phrasing.answer,
            spoken_answer=phrasing.spoken_answer,
            distance_meters=_round(primary.distance_m, 2),
            distance_feet=_round(primary.distance_m * M_TO_FT, 1) if primary.distance_m is not None else None,
            estimated_dimensions_meters=_dims(primary),
            confidence_note=self._confidence_note(
                chosen, hfov, fov_deg is not None, primary.distance_m is not None, primary.mixed,
                primary.depth_side is not None, scaled_to, depth_scale, [m for m in measured if m.implausible],
            ),
            measured=chosen.kind,
            bbox=self._bbox_in_original(chosen, sx, sy),
            pipeline=PipelineInfo(
                depth_model=depth.model_id,
                detector_model=" + ".join(models) or None,
                latency_ms=latency_ms,
                fov_deg=hfov,
                fov_source="request" if fov_deg is not None else "default",
            ),
            objects=[
                ObjectMeasurement(
                    label=m.target.label if m.target.kind == "detection" else None,
                    measured=m.target.kind,
                    distance_meters=_round(m.distance_m, 2),
                    distance_feet=_round(m.distance_m * M_TO_FT, 1) if m.distance_m is not None else None,
                    estimated_dimensions_meters=_dims(m),
                    elevation_meters=_round(m.elevation_m, 2),
                    bbox=self._bbox_in_original(m.target, sx, sy),
                )
                for m in measured
            ],
            asked=intents or ["distance"],
            relation=relation if several else None,
            gap_meters=_round(gap_m, 2),
            depth_scale=round(depth_scale, 3) if depth_scale is not None else None,
        )

    # ------------------------------------------------------------------ measuring

    def _measure(
        self, target: Target, depth_m: np.ndarray, ray: np.ndarray, focal_px: float, width: int, height: int,
        ground, want_elevation: bool, want_points: bool,
    ) -> Measured:
        """Distance is straight-line (what a tape measure gives); size uses z-depth (what the pinhole model needs)."""
        m = Measured(target)
        region = geometry.region_depth(ray, target.box, target.mask)
        if region is None:
            return m
        z_region = geometry.region_depth(depth_m, target.box, target.mask)
        m.distance_m = region.median_m
        m.mixed = region.spread_ratio > self.settings.high_spread_ratio
        if target.kind != "center":
            size_box = geometry.mask_bbox(target.mask) if target.mask is not None else target.box
            if size_box is not None:
                m.dims = geometry.metric_size(size_box, z_region.median_m if z_region else m.distance_m, focal_px)
                m.cut_off = target.kind == "detection" and geometry.touches_edge(size_box, width, height)
                if target.mask is not None:
                    plane = ground()
                    m.dims, m.depth_side = self._measure_3d(
                        depth_m, target.mask, focal_px, m.dims, plane[0] if plane is not None else None
                    )  # the floor's normal is estimate_up's answer, found once per photo
        if (want_elevation or want_points) and target.mask is not None:
            m.points = geometry.mask_points(depth_m, target.mask, focal_px)
        if want_elevation:
            plane = ground()
            pts = m.points
            if pts is None:  # no mask: the region's middle is the best guess at where the object sits
                pts = geometry.box_center_point(target.box, m.distance_m, width, height, focal_px)[None, :]
            m.elevation_m = geometry.elevation(pts, plane) if plane is not None else None
        return m

    def _apply_reference_scale(self, measured: list[Measured]) -> tuple[float | None, str | None]:
        """If a standard-size object (a door, a stop sign) was measured, scale every measurement so it comes out its
        standard size. Monocular depth is usually off by one factor for the whole photo, so one reference fixes
        everything in view."""
        if not self.settings.reference_scaling:
            return None, None
        refs = []
        for m in measured:
            if m.target.kind != "detection" or m.cut_off:
                continue
            m.scale = sizes.scale_factor(m.target.name or m.target.label, m.dims)
            if m.scale is not None:
                refs.append(m)
        if not refs:
            return None, None
        factor = statistics.median(m.scale for m in refs)
        if abs(factor - 1) < 0.03:  # within measuring noise: leave the numbers alone
            return None, None
        for m in measured:
            m.distance_m = m.distance_m * factor if m.distance_m is not None else None
            m.dims = (m.dims[0] * factor, m.dims[1] * factor) if m.dims else None
            m.depth_side = m.depth_side * factor if m.depth_side is not None else None
            m.elevation_m = m.elevation_m * factor if m.elevation_m is not None else None
        log.info("depth scaled by %.3f from %s", factor, [m.target.label for m in refs])
        return factor, refs[0].target.name or refs[0].target.label

    @staticmethod
    def _gap(measured: list[Measured], width: int, height: int, focal_px: float, scale: float | None) -> float | None:
        """Closest distance between the first two objects: from their 3D points when both have masks, else between
        the middles of their regions."""
        have = [m for m in measured if m.distance_m is not None]
        if len(have) < 2:
            return None
        a, b = have[0], have[1]
        if a.points is not None and b.points is not None:
            return geometry.gap_between(a.points, b.points) * (scale or 1.0)
        pa = geometry.box_center_point(a.target.box, a.distance_m, width, height, focal_px)
        pb = geometry.box_center_point(b.target.box, b.distance_m, width, height, focal_px)
        return float(np.linalg.norm(pa - pb))  # distances are already scaled

    @staticmethod
    def _measure_3d(
        depth_m: np.ndarray, mask: np.ndarray, focal_px: float, flat: tuple[float, float],
        up: np.ndarray | None | object = ...,
    ) -> tuple[tuple[float, float], float | None]:
        """Correct the flat (pinhole) width and height with the object's upright 3D box.

        A flat width is wrong for an object at an angle: a long object turned away looks short, and a box seen
        from its corner looks as wide as its diagonal. A flat height is wrong for an object seen from above, which
        shows its top as extra height. The 3D box follows the object's real sides. Each correction is bounded so
        noisy depth can't run away: width stays within 0.6-3x the flat width, and height is only taken from 3D
        when a floor or table showed which way is up. Depth (front to back) is reported when the visible part of
        the object has any.
        """
        if up is ...:  # not given: find the floor here (callers measuring several objects pass it in)
            up = geometry.estimate_up(depth_m, focal_px)
        box = geometry.object_box(depth_m, mask, focal_px, up)
        if box is None:
            return flat, None
        w, h = flat
        if 0.6 * w <= box.width <= 3 * w:
            w = box.width
        if box.up_from_scene and 0.2 * h <= box.height <= 1.5 * h:
            h = box.height
        return (w, h), box.depth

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
                # A small model sometimes adds a comparison nobody asked for ("what's the distance to the stop
                # sign" -> compare_distance). Keep its relation only when the words ask for one.
                if parsed.relation and extract_relation(prompt) is None:
                    parsed = replace(parsed, relation=None)
                if parsed.units and not _UNIT_RE.search(prompt):  # copied from an example, not said
                    parsed = replace(parsed, units=None)
                if len(parsed.objects) > 1:
                    # Objects must come from the question: a small model sometimes lists other names as objects
                    # ("remote" -> also "device", "control panel"), which then get reported as not found.
                    said = tuple(o for o in parsed.objects if _in_prompt(o.name, prompt))
                    if said and said != parsed.objects:
                        log.info("dropped objects not in the question: %s",
                                 [o.name for o in parsed.objects if o not in said])
                        parsed = replace(parsed, objects=said)
                if parsed.relation != "gap" and len(parsed.objects) > 1:
                    # Only a place ("the stop sign across the street", "the cup on the table"), not a target.
                    kept = tuple(o for o in parsed.objects if not _only_a_place(o.name, prompt))
                    if kept and kept != parsed.objects:
                        log.info("dropped location-only objects: %s", [o.name for o in parsed.objects if o not in kept])
                        parsed = replace(parsed, objects=kept)
                return parsed
        return self._rules.parse(prompt)

    # ------------------------------------------------------------------ target selection

    def _choose_targets(
        self, image: Image.Image, objects: list[ObjectQuery], roi_box: PixelBox | None
    ) -> tuple[list[Target], list[str]]:
        """The regions to measure, and the names of asked-for objects that weren't found."""
        width, height = image.size
        center = Target("center", geometry.center_box(width, height, self.settings.center_fraction))

        if roi_box is not None:
            return [self._refine_roi(image, roi_box)], []

        if objects and self.detectors:
            limit = self.settings.max_objects
            chosen: list[Target] = []
            missing: list[str] = []
            taken: list[tuple] = []
            for obj in objects:
                if len(chosen) >= limit:
                    break
                found = self._find(image, obj, taken, limit - len(chosen))
                if not found:
                    missing.append(obj.name)
                chosen.extend(found)
                taken.extend(t.box.xyxy for t in found)
            if not chosen:
                center.not_found = missing if len(missing) > 1 else missing[0]
                return [center], missing
            return chosen, missing

        if self.segmenter is not None:
            mask = self._safe_segment(image, point=(width / 2, height / 2))
            if mask is not None and mask.mean() <= self.settings.max_center_mask_fraction:
                box = geometry.mask_bbox(mask)
                if box is not None:
                    return [Target("center_object", box, mask, None, (self.segmenter.model_id,))], []

        return [center], []

    def _find(self, image: Image.Image, obj: ObjectQuery, taken: list[tuple], limit: int) -> list[Target]:
        """Find ``obj``: its own name first, then each other name it goes by. With ``obj.all``, every one found
        (left to right); otherwise the best one. Skips regions already measured for an earlier object."""
        for i, name in enumerate((obj.name, *obj.alternates)):
            ranked = [r for r in self._ranked_detections(image, name, None if obj.all else obj.side)
                      if all(_iou(r[1].box_xyxy, t) < 0.5 for t in taken)]
            if not ranked:
                continue
            if i:
                log.info("found %r as %r", obj.name, name)
            picks: list[tuple[float, Detection, str]] = []
            for r in ranked:  # strongest first; drop duplicates of a box already picked
                if all(_iou(r[1].box_xyxy, p[1].box_xyxy) < 0.5 for p in picks):
                    picks.append(r)
                if len(picks) >= (limit if obj.all else 1):
                    break
            targets = [t for _, det, model_id in picks
                       if (t := self._detection_target(image, det, model_id, det.label if i == 0 else obj.name))]
            for t in targets:
                t.name = obj.name if i else t.label
            if obj.all and len(targets) > 1:
                targets.sort(key=lambda t: t.box.x0 + t.box.x1)
                for t, label in zip(targets, _position_names(_singular(obj.name), len(targets))):
                    t.label, t.name = label, _singular(obj.name)
            if targets:
                return targets
        return []

    def _detection_target(self, image: Image.Image, det: Detection, model_id: str, label: str) -> Target | None:
        width, height = image.size
        box = geometry.box_from_xyxy(det.box_xyxy, width, height)
        if box is None:
            return None
        mask = det.mask if det.mask is not None and det.mask.shape == (height, width) else None
        models: tuple[str, ...] = (model_id,)
        if mask is None and self.segmenter is not None:
            mask = self._safe_segment(image, box=det.box_xyxy)
            if mask is not None:
                models += (self.segmenter.model_id,)
        return Target("detection", box, mask, label, models)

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

    def _ranked_detections(
        self, image: Image.Image, query: str, side: str | None = None
    ) -> list[tuple[float, Detection, str]]:
        """Detections best first: label matches the query; then the requested side ("the cat on the left")
        or else covering the image center; then score."""
        width, height = image.size
        cx, cy = width / 2, height / 2
        query_words = set(_WORD_RE.findall(query.lower()))
        ranked: list[tuple[float, Detection, str]] = []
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
                ranked.append((rank, det, detector.model_id))
        ranked.sort(key=lambda r: -r[0])
        return ranked

    @staticmethod
    def _bbox_in_original(target: Target, sx: float, sy: float) -> list[int]:
        """The measured region as [x0, y0, x1, y1] in the uploaded photo's pixels (tight box for a mask)."""
        box = (geometry.mask_bbox(target.mask) if target.mask is not None else None) or target.box
        return [round(box.x0 * sx), round(box.y0 * sy), round(box.x1 * sx), round(box.y1 * sy)]

    @staticmethod
    def _confidence_note(
        target: Target, hfov: float, fov_given: bool, have_depth: bool, mixed: bool, depth_measured: bool = False,
        scaled_to: str | None = None, depth_scale: float | None = None, implausible: list[Measured] = (),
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
            names = target.not_found if isinstance(target.not_found, list) else [target.not_found]
            note += f" Could not find {', '.join(repr(n) for n in names)}, so the center of the view was measured."
        if mixed:
            note += " Depth varies widely inside the region."
        if depth_measured:
            note += " Object depth (front to back) is what's visible and may be low."
        if scaled_to and depth_scale:
            note += f" Depth scaled by {depth_scale:.2f} so the {scaled_to} matches its standard size."
        for m in implausible:
            note += f" The {m.target.label}'s size looks too {m.implausible} for one, so depth may be off."
            if not m.implausible_sure:
                note += " (Typical size from the language model, which can be wrong.)"
        return note


def _round(value: float | None, digits: int) -> float | None:
    return round(value, digits) if value is not None else None


def _dims(m: Measured) -> DimensionsMeters | None:
    if not m.dims:
        return None
    return DimensionsMeters(
        width=round(m.dims[0], 2),
        height=round(m.dims[1], 2),
        depth=round(m.depth_side, 2) if m.depth_side is not None else None,
    )
