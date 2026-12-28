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


def horizontal_extent(depth_m: np.ndarray, mask: np.ndarray, focal_px: float, max_points: int = 5000) -> float | None:
    """Longest horizontal span of a masked object in 3D, in meters.

    A flat width (pixels x depth / focal) shrinks for an object seen at an angle: a bus photographed from its
    front corner looks a third as long as it is. Back-projecting the mask into 3D and measuring along its main
    horizontal direction (the first principal axis of its (x, z) points) recovers that length. The mask is
    eroded first so edge pixels that pick up background depth don't stretch it, and the 2nd-98th percentile
    span ignores the remaining outliers. Pass z-depth.
    """
    h, w = depth_m.shape
    core = _erode(mask, 3)
    if core.sum() < 50:
        core = mask.astype(bool)
    vs, us = np.nonzero(core)
    if vs.size < 20:
        return None
    step = max(1, vs.size // max_points)
    vs, us = vs[::step], us[::step]
    z = depth_m[vs, us].astype(np.float64)
    ok = np.isfinite(z) & (z > 0)
    if ok.sum() < 20:
        return None
    z, us = z[ok], us[ok]
    x = (us + 0.5 - w / 2) * z / focal_px
    pts = np.stack([x, z], axis=1)
    pts -= np.median(pts, axis=0)
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    lo, hi = np.percentile(pts @ vt[0], [2, 98])
    return float(hi - lo)


def touches_edge(box: PixelBox, width: int, height: int, margin: int = 2) -> bool:
    """True when a box reaches the photo's border, i.e. the object is probably cut off."""
    return box.x0 <= margin or box.y0 <= margin or box.x1 >= width - margin or box.y1 >= height - margin
