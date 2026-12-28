import math

import numpy as np
import pytest

from app.errors import InvalidInputError
from app.services import geometry as g


def test_focal_from_hfov_90_degrees():
    assert g.focal_from_hfov(1000, 90) == pytest.approx(500)


def test_focal_rejects_bad_fov():
    with pytest.raises(InvalidInputError):
        g.focal_from_hfov(1000, 0)


def test_center_box_is_centered():
    box = g.center_box(1000, 500, 0.1)
    assert (box.width, box.height) == (100, 50)
    assert (box.x0 + box.x1) / 2 == pytest.approx(500, abs=1)
    assert (box.y0 + box.y1) / 2 == pytest.approx(250, abs=1)


def test_parse_roi_normalized_and_pixels():
    assert g.parse_roi({"x": 0.25, "y": 0.5, "w": 0.5, "h": 0.25}, 400, 200) == g.PixelBox(100, 100, 300, 150)
    assert g.parse_roi({"x": 10, "y": 20, "w": 30, "h": 40}, 400, 200) == g.PixelBox(10, 20, 40, 60)
    assert g.parse_roi({"x": 0, "y": 0, "w": 1, "h": 1, "units": "px"}, 400, 200) == g.PixelBox(0, 0, 1, 1)


def test_parse_roi_clamps_and_rejects():
    assert g.parse_roi({"x": 0.9, "y": 0.9, "w": 0.5, "h": 0.5}, 100, 100) == g.PixelBox(90, 90, 100, 100)
    for bad in ({"x": 0.1}, {"x": "a", "y": 0, "w": 1, "h": 1}, {"x": 2, "y": 2, "w": 0, "h": 1},
                {"x": 500, "y": 500, "w": 10, "h": 10}):
        with pytest.raises(InvalidInputError):
            g.parse_roi(bad, 100, 100)


def test_load_roi_json():
    assert g.load_roi_json(None) is None
    assert g.load_roi_json("  ") is None
    assert g.load_roi_json('{"x":0,"y":0,"w":1,"h":1}')["w"] == 1
    with pytest.raises(InvalidInputError):
        g.load_roi_json("{nope")
    with pytest.raises(InvalidInputError):
        g.load_roi_json("[1,2,3,4]")


def test_region_depth_is_robust_to_outliers_and_invalid():
    depth = np.full((100, 100), 2.0, dtype=np.float32)
    depth[0:5, :] = 50.0  # outliers
    depth[5:8, :] = np.nan
    depth[8:10, :] = 0.0
    r = g.region_depth(depth, g.PixelBox(0, 0, 100, 100))
    assert r is not None
    assert r.median_m == pytest.approx(2.0)
    assert r.valid_fraction == pytest.approx(0.95)


def test_region_depth_with_mask_and_empty():
    depth = np.zeros((50, 50), dtype=np.float32)
    assert g.region_depth(depth, g.PixelBox(0, 0, 50, 50)) is None
    depth[10:20, 10:20] = 3.0
    mask = np.zeros_like(depth, dtype=bool)
    mask[10:20, 10:20] = True
    r = g.region_depth(depth, g.PixelBox(0, 0, 50, 50), mask)
    assert r.median_m == pytest.approx(3.0)
    assert g.mask_bbox(mask) == g.PixelBox(10, 10, 20, 20)


def test_metric_size_pinhole():
    w, h = g.metric_size(g.PixelBox(0, 0, 100, 50), distance_m=2.0, focal_px=500.0)
    assert (w, h) == (pytest.approx(0.4), pytest.approx(0.2))
    assert not math.isnan(w)


def test_ray_distance_corrects_off_center_pixels():
    depth = np.full((100, 200), 2.0, dtype=np.float32)
    dist = g.ray_distance(depth, focal_px=100.0)
    assert dist[50, 100] == pytest.approx(2.0, rel=1e-3)  # image center: unchanged
    # left edge, vertically centered: offset ~100 px at focal 100 -> sqrt(2) longer
    assert dist[50, 0] == pytest.approx(2.0 * math.sqrt(1 + (99.5 / 100) ** 2 + (0.5 / 100) ** 2), rel=1e-3)
    assert (dist >= depth).all()


def _plane_depth(w, h, f, x_a, z_a, x_b, z_b):
    """z-depth of a vertical plane through floor points (x_a, z_a) and (x_b, z_b), seen by a pinhole camera."""
    u = np.arange(w) + 0.5 - w / 2
    # Ray x = u*z/f meets the line x = x_a + t*(x_b-x_a), z = z_a + t*(z_b-z_a).
    dx, dz = x_b - x_a, z_b - z_a
    t = (u * z_a / f - x_a) / (dx - u * dz / f)
    z = z_a + t * dz
    depth = np.tile(z, (h, 1))
    cols = (t >= 0) & (t <= 1)
    mask = np.zeros((h, w), bool)
    mask[h // 4 : 3 * h // 4, cols] = True
    return depth, mask


def test_horizontal_extent_recovers_length_of_an_angled_object():
    # A 10 m wall running away from the camera at 60 degrees: its flat width badly underestimates it.
    w, h, f = 640, 480, 400.0
    x_a, z_a = -1.0, 5.0
    x_b, z_b = x_a + 10 * math.cos(math.radians(60)), z_a + 10 * math.sin(math.radians(60))
    depth, mask = _plane_depth(w, h, f, x_a, z_a, x_b, z_b)
    box = g.mask_bbox(mask)
    flat = g.metric_size(box, float(np.median(depth[mask])), f)[0]
    span = g.horizontal_extent(depth, mask, f)
    assert flat < 6
    assert span == pytest.approx(10, rel=0.12)  # outlier trimming errs slightly short


def test_horizontal_extent_matches_flat_width_when_facing_the_camera():
    w, h, f = 640, 480, 400.0
    depth, mask = _plane_depth(w, h, f, -1.0, 4.0, 1.0, 4.0)
    assert g.horizontal_extent(depth, mask, f) == pytest.approx(2.0, rel=0.08)


def test_touches_edge():
    assert g.touches_edge(g.PixelBox(0, 10, 50, 60), 100, 100)
    assert g.touches_edge(g.PixelBox(10, 10, 50, 100), 100, 100)
    assert not g.touches_edge(g.PixelBox(10, 10, 90, 90), 100, 100)


def test_default_hfov_is_short_side_angle():
    assert g.default_hfov(3024, 4032, 72.0) == 72.0  # portrait
    assert g.default_hfov(1000, 1000, 72.0) == 72.0  # square
    # Landscape: same focal length in pixels as the portrait photo.
    hfov = g.default_hfov(4032, 3024, 72.0)
    assert hfov == 88.2
    assert g.focal_from_hfov(4032, hfov) == pytest.approx(g.focal_from_hfov(3024, 72.0), rel=0.002)
