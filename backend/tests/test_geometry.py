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
