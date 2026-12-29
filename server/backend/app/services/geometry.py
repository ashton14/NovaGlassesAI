"""Camera geometry helpers: focal length, regions of interest, robust region depth, metric size."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.errors import InvalidInputError

MIN_VALID_PIXELS = 16


@dataclass(frozen=True)
class PixelBox:
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int  # exclusive

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x1, self.y1)


@dataclass(frozen=True)
class RegionDepth:
    median_m: float
    p10_m: float
    p90_m: float
    valid_fraction: float

    @property
    def spread_ratio(self) -> float:
        return (self.p90_m - self.p10_m) / self.median_m if self.median_m > 0 else math.inf


def focal_from_hfov(width_px: int, hfov_deg: float) -> float:
    if not 1.0 <= hfov_deg <= 179.0:
        raise InvalidInputError(f"fov_deg must be between 1 and 179 degrees, got {hfov_deg}.")
    return (width_px / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def default_hfov(width_px: int, height_px: int, short_side_fov_deg: float) -> float:
    """Horizontal FOV for a photo whose camera spans `short_side_fov_deg` across its short side.

    The calibrated default comes from portrait photos, where the short side is horizontal. The same camera held
    in landscape sees that angle vertically, so its horizontal FOV is wider: tan(h/2) = tan(s/2) * width/height.
    """
    if width_px <= height_px:
        return short_side_fov_deg
    half = math.atan(math.tan(math.radians(short_side_fov_deg) / 2) * width_px / height_px)
    return round(math.degrees(2 * half), 1)


def center_box(width: int, height: int, fraction: float) -> PixelBox:
    bw = max(1, round(width * fraction))
    bh = max(1, round(height * fraction))
    x0 = (width - bw) // 2
    y0 = (height - bh) // 2
    return PixelBox(x0, y0, x0 + bw, y0 + bh)


def load_roi_json(roi_json: str | None) -> dict[str, Any] | None:
    if roi_json is None or not roi_json.strip():
        return None
    try:
        roi = json.loads(roi_json)
    except json.JSONDecodeError as exc:
        raise InvalidInputError(f"roi_json is not valid JSON: {exc.msg}.") from None
    if roi is None:
        return None
    if not isinstance(roi, dict):
        raise InvalidInputError('roi_json must be an object like {"x":0.4,"y":0.4,"w":0.2,"h":0.2}.')
    return roi


def parse_roi(roi: dict[str, Any] | None, width: int, height: int) -> PixelBox | None:
    """Convert an ROI dict ({x, y, w, h}, top-left origin) into a clamped pixel box.

    Values are normalized (0-1) unless ``"units": "px"`` is given or any value exceeds 1.
    """
    if roi is None:
        return None
    try:
        x, y, w, h = (float(roi[k]) for k in ("x", "y", "w", "h"))
    except KeyError as exc:
        raise InvalidInputError(f"ROI is missing key {exc.args[0]!r}; expected x, y, w, h.") from None
    except (TypeError, ValueError):
        raise InvalidInputError("ROI values x, y, w, h must be numbers.") from None
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        raise InvalidInputError("ROI values must be finite.")
    if w <= 0 or h <= 0:
        raise InvalidInputError("ROI w and h must be positive.")

    units = str(roi.get("units", "")).lower()
    if units not in ("", "px", "norm", "normalized"):
        raise InvalidInputError("ROI units must be 'px' or 'norm'.")
    is_px = units == "px" or (units == "" and max(x, y, w, h) > 1.0)
    if not is_px:
        x, w = x * width, w * width
        y, h = y * height, h * height

    x0 = max(0, min(width, math.floor(x)))
    y0 = max(0, min(height, math.floor(y)))
    x1 = max(0, min(width, math.ceil(x + w)))
    y1 = max(0, min(height, math.ceil(y + h)))
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise InvalidInputError("ROI lies outside the image.")
    return PixelBox(x0, y0, x1, y1)


def box_from_xyxy(box: tuple[float, float, float, float], width: int, height: int) -> PixelBox | None:
    x0, y0, x1, y1 = box
    pb = PixelBox(
        max(0, math.floor(x0)), max(0, math.floor(y0)), min(width, math.ceil(x1)), min(height, math.ceil(y1))
    )
    return pb if pb.width >= 1 and pb.height >= 1 else None


def mask_bbox(mask: np.ndarray) -> PixelBox | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return PixelBox(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def region_depth(depth_m: np.ndarray, box: PixelBox, mask: np.ndarray | None = None) -> RegionDepth | None:
    """Robust depth of a region: median of the 10th-90th percentile band of valid pixels."""
    patch = depth_m[box.y0 : box.y1, box.x0 : box.x1]
    if mask is not None:
        patch = patch[mask[box.y0 : box.y1, box.x0 : box.x1].astype(bool)]
    total = patch.size
    values = patch[np.isfinite(patch) & (patch > 0)].ravel()
    if values.size < min(MIN_VALID_PIXELS, max(1, total)):
        return None
    p10, p90 = np.percentile(values, [10, 90])
    band = values[(values >= p10) & (values <= p90)]
    median = float(np.median(band if band.size else values))
    return RegionDepth(median, float(p10), float(p90), values.size / total)


def ray_distance(depth_m: np.ndarray, focal_px: float) -> np.ndarray:
    """Convert z-depth (distance along the viewing direction) into straight-line distance from the camera.

    A pixel at offset (dx, dy) from the image center looks along a ray sqrt(1 + (dx/f)^2 + (dy/f)^2) times longer
    than its z-depth. A tape measure gives straight-line distance, so off-center objects need this correction
    (up to ~25% near the edges of a wide-angle camera).
    """
    h, w = depth_m.shape
    xs = (np.arange(w, dtype=np.float32) + 0.5 - w / 2) / focal_px
    ys = (np.arange(h, dtype=np.float32) + 0.5 - h / 2) / focal_px
    factor = np.sqrt(1.0 + ys[:, None] ** 2 + xs[None, :] ** 2)
    return depth_m * factor


def metric_size(box: PixelBox, distance_m: float, focal_px: float) -> tuple[float, float]:
    """Pinhole back-projection of a box at a single z-depth (square pixels, fx == fy). Pass z-depth, not
    straight-line distance."""
    return box.width * distance_m / focal_px, box.height * distance_m / focal_px


def _erode(mask: np.ndarray, iterations: int) -> np.ndarray:
    """Shrink a boolean mask by `iterations` pixels (3x3 neighborhood), without scipy."""
    m = mask.astype(bool)
    for _ in range(iterations):
        p = np.pad(m, 1, constant_values=False)
        m = (p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
    return m


CAMERA_UP = np.array([0.0, -1.0, 0.0])  # camera coordinates: x right, y down, z forward


@dataclass(frozen=True)
class Box3D:
    """An upright 3D box around the visible part of an object, in meters.

    `width` is the longer horizontal side, `depth` the shorter one, `height` the vertical extent. A single photo
    only shows the front of an object, so `depth` is what is visible of it: right for an object seen from a corner,
    too small for one seen face-on.
    """

    width: float
    depth: float | None  # None when the visible part has no more depth than the depth map's noise
    height: float
    up_from_scene: bool  # True when "up" came from a floor/table plane rather than the camera's own up


def _back_project(depth_m: np.ndarray, vs: np.ndarray, us: np.ndarray, focal_px: float) -> np.ndarray:
    h, w = depth_m.shape
    z = depth_m[vs, us].astype(np.float64)
    x = (us + 0.5 - w / 2) * z / focal_px
    y = (vs + 0.5 - h / 2) * z / focal_px
    pts = np.stack([x, y, z], axis=1)
    return pts[np.isfinite(z) & (z > 0)]


def estimate_up(
    depth_m: np.ndarray, focal_px: float, max_tilt_deg: float = 40.0, iterations: int = 200, seed: int = 0
) -> np.ndarray | None:
    """Gravity "up" in camera coordinates, from the largest floor- or table-like plane in the depth map.

    Planes are found with RANSAC and must be within `max_tilt_deg` of the camera's own up (so walls don't count)
    and below the camera (so ceilings don't count). Returns None when no such plane covers enough of the photo;
    callers then assume the camera is level.
    """
    plane = estimate_ground(depth_m, focal_px, max_tilt_deg, iterations, seed)
    return plane[0] if plane is not None else None


def estimate_ground(
    depth_m: np.ndarray, focal_px: float, max_tilt_deg: float = 40.0, iterations: int = 200, seed: int = 0
) -> tuple[np.ndarray, np.ndarray] | None:
    """The plane behind `estimate_up`: (unit normal pointing up, a point on the plane), or None."""
    h, w = depth_m.shape
    step = max(1, int(math.sqrt(h * w / 10000)))
    vs, us = np.mgrid[0:h:step, 0:w:step]
    pts = _back_project(depth_m, vs.ravel(), us.ravel(), focal_px)
    if len(pts) < 200:
        return None
    rng = np.random.default_rng(seed)
    cos_max = math.cos(math.radians(max_tilt_deg))
    tol = 0.01 + 0.02 * pts[:, 2]  # depth error grows with distance
    # Candidates are scored on a subset (fast); the winner's inliers are then taken from every point.
    sub = rng.choice(len(pts), min(len(pts), 3000), replace=False)
    sub_pts, sub_tol = pts[sub], tol[sub]
    best_score, best = 0, None
    for _ in range(iterations):
        a, b, c = sub_pts[rng.choice(len(sub_pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if n @ CAMERA_UP < 0:
            n = -n
        if n @ CAMERA_UP < cos_max or n @ a >= 0:  # too steep, or the camera is below it (a ceiling)
            continue
        score = int((np.abs((sub_pts - a) @ n) < sub_tol).sum())
        if score > best_score:
            best_score, best = score, (a, n)
    if best is None or best_score < 0.08 * len(sub_pts):
        return None
    a, n = best
    plane = pts[np.abs((pts - a) @ n) < tol]
    _, _, vt = np.linalg.svd(plane - plane.mean(axis=0), full_matrices=False)
    n = vt[2]
    n = n if n @ CAMERA_UP >= 0 else -n
    return (n, plane.mean(axis=0)) if n @ CAMERA_UP >= cos_max else None


def object_box(
    depth_m: np.ndarray, mask: np.ndarray, focal_px: float, up: np.ndarray | None = None, max_points: int = 5000
) -> Box3D | None:
    """Upright 3D box of a masked object: back-project the mask, measure height along "up", and fit the
    smallest rectangle around the horizontal footprint.

    The footprint rectangle follows the object's own sides, so a table or bus seen from its corner measures its
    real length instead of its foreshortened 2D width. The mask is eroded first so edge pixels that pick up
    background depth don't stretch the box, and every extent is a 2nd-98th percentile span. Pass z-depth.
    """
    bbox = mask_bbox(mask)
    if bbox is None:
        return None
    y0, x0 = max(0, bbox.y0 - 1), max(0, bbox.x0 - 1)  # erode only the object's neighborhood
    crop = mask[y0 : bbox.y1 + 1, x0 : bbox.x1 + 1].astype(bool)
    erode_px = 3
    core = _erode(crop, erode_px)
    if core.sum() < 50:
        core, erode_px = crop, 0
    vs, us = np.nonzero(core)
    if vs.size < 20:
        return None
    step = max(1, vs.size // max_points)
    pts = _back_project(depth_m, vs[::step] + y0, us[::step] + x0, focal_px)
    if len(pts) < 20:
        return None

    # Put back what erosion (erode_px on each side) and the 2-98 trim (4% of a span) took off.
    z_med = float(np.median(pts[:, 2]))
    pad = 2 * erode_px * z_med / focal_px

    def restore(span: float) -> float:
        return span / 0.96 + pad

    up_from_scene = up is not None
    u = np.asarray(up if up is not None else CAMERA_UP, dtype=np.float64)
    u /= np.linalg.norm(u)
    e1 = np.array([0.0, 0.0, 1.0]) - u[2] * u  # camera forward, flattened onto the ground
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)

    pts -= np.median(pts, axis=0)
    lo, hi = np.percentile(pts @ u, [2, 98])
    height = restore(float(hi - lo))

    ground = np.stack([pts @ e1, pts @ e2], axis=1)

    def sides(degrees: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rad = np.radians(degrees)
        dirs = np.stack([np.cos(rad), np.sin(rad)])
        lo_hi = np.percentile(np.concatenate([ground @ dirs, ground @ np.stack([-dirs[1], dirs[0]])], 1), [2, 98], 0)
        span = lo_hi[1] - lo_hi[0]
        return span[: len(degrees)], span[len(degrees) :]

    # Smallest-area footprint rectangle: every 5 degrees, then every degree around the best.
    coarse = np.arange(0, 90, 5)
    sa, sc = sides(coarse)
    fine = coarse[int(np.argmin(sa * sc))] + np.arange(-4, 5)
    sa, sc = sides(fine)
    best = int(np.argmin(sa * sc))
    side1, side2 = restore(float(sa[best])), restore(float(sc[best]))
    # Depth noise alone gives a face-on surface some thickness (a few % of the distance); below that floor the
    # photo says nothing about how deep the object is.
    shallow = min(side1, side2)
    depth = shallow if shallow >= max(0.2 * max(side1, side2), 0.08 * z_med) else None
    return Box3D(max(side1, side2), depth, height, up_from_scene)


def touches_edge(box: PixelBox, width: int, height: int, margin: int = 2) -> bool:
    """True when a box reaches the photo's border, i.e. the object is probably cut off."""
    return box.x0 <= margin or box.y0 <= margin or box.x1 >= width - margin or box.y1 >= height - margin


def mask_points(depth_m: np.ndarray, mask: np.ndarray, focal_px: float, max_points: int = 2000,
                erode_px: int = 3) -> np.ndarray | None:
    """3D points (camera coordinates, meters) of a masked object, eroded so edge pixels that picked up background
    depth are left out. Pass z-depth."""
    bbox = mask_bbox(mask)
    if bbox is None:
        return None
    y0, x0 = max(0, bbox.y0 - 1), max(0, bbox.x0 - 1)
    crop = mask[y0 : bbox.y1 + 1, x0 : bbox.x1 + 1].astype(bool)
    core = _erode(crop, erode_px)
    if core.sum() < 50:
        core = crop
    vs, us = np.nonzero(core)
    if vs.size < 10:
        return None
    step = max(1, vs.size // max_points)
    pts = _back_project(depth_m, vs[::step] + y0, us[::step] + x0, focal_px)
    return pts if len(pts) >= 10 else None


def box_center_point(box: PixelBox, distance_m: float, width: int, height: int, focal_px: float) -> np.ndarray:
    """The 3D point `distance_m` (straight-line) along the ray through a box's center."""
    ray = np.array([(box.x0 + box.x1) / 2 - width / 2, (box.y0 + box.y1) / 2 - height / 2, focal_px], float)
    return ray / np.linalg.norm(ray) * distance_m


def gap_between(a: np.ndarray, b: np.ndarray) -> float:
    """Closest distance between two point clouds, robust to a few stray points: the 2nd percentile of each
    cloud's nearest-neighbour distances to the other, whichever is smaller."""
    def nearest(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        out = np.empty(len(p))
        for i in range(0, len(p), 512):  # chunks keep the distance matrix small
            d = np.linalg.norm(p[i : i + 512, None, :] - q[None, :, :], axis=2)
            out[i : i + 512] = d.min(axis=1)
        return out

    return float(min(np.percentile(nearest(a, b), 2), np.percentile(nearest(b, a), 2)))


def elevation(points: np.ndarray, ground: tuple[np.ndarray, np.ndarray]) -> float:
    """How high the bottom of an object sits above the ground plane, in meters (0 when it stands on it)."""
    n, origin = ground
    heights = (points - origin) @ n
    return max(0.0, float(np.percentile(heights, 2)))
