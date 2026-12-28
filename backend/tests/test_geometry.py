import math

import numpy as np
import pytest

from app.errors import InvalidInputError
from app.services import geometry as g
from app.services.pipeline import AnalysisPipeline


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


def _box_scene(size, dist, yaw_deg, cam_h=1.6, pitch_deg=15.0, w=640, h=480, f=440.0, noise=0.01, seed=0):
    """Ray-cast z-depth and mask of a box (length, depth, height) standing on a floor, `dist` m ahead and turned
    `yaw_deg`, seen from a camera `cam_h` m up and pitched down by `pitch_deg`."""
    length, deep, tall = size
    p, yw = math.radians(pitch_deg), math.radians(yaw_deg)
    vs, us = np.mgrid[0:h, 0:w]
    rays = np.stack([(us + 0.5 - w / 2) / f, -(vs + 0.5 - h / 2) / f, np.ones((h, w))], -1)  # y up, z = 1
    pitch = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    d = rays @ pitch.T
    t_floor = np.where(d[..., 1] < -1e-6, cam_h / np.maximum(-d[..., 1], 1e-6), np.inf).clip(max=60)
    yaw = np.array([[math.cos(yw), 0, math.sin(yw)], [0, 1, 0], [-math.sin(yw), 0, math.cos(yw)]])
    o = (np.array([0.0, cam_h, 0.0]) - [0.0, tall / 2, dist]) @ yaw
    db = d @ yaw
    half = np.array([length, tall, deep]) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (-half - o) / db, (half - o) / db
    t_in, t_out = np.nanmax(np.minimum(t1, t2), -1), np.nanmin(np.maximum(t1, t2), -1)
    mask = (t_out >= t_in) & (t_out > 0) & (t_in < t_floor)
    z = np.where(mask, t_in, t_floor)  # the ray's z component is 1, so t is the z-depth
    z = z * (1 + noise * np.random.default_rng(seed).standard_normal(z.shape))
    return z.astype(np.float32), mask


def test_object_box_follows_an_angled_wall():
    # A 10 m wall running away from the camera at 60 degrees: its flat width badly underestimates it.
    w, h, f = 640, 480, 400.0
    x_a, z_a = -1.0, 5.0
    x_b, z_b = x_a + 10 * math.cos(math.radians(60)), z_a + 10 * math.sin(math.radians(60))
    depth, mask = _plane_depth(w, h, f, x_a, z_a, x_b, z_b)
    flat = g.metric_size(g.mask_bbox(mask), float(np.median(depth[mask])), f)[0]
    box = g.object_box(depth, mask, f)
    assert flat < 6
    assert box.width == pytest.approx(10, rel=0.08)
    assert box.depth is None  # a flat wall has no depth


def test_object_box_matches_flat_width_when_facing_the_camera():
    depth, mask = _plane_depth(640, 480, 400.0, -1.0, 4.0, 1.0, 4.0)
    box = g.object_box(depth, mask, 400.0)
    assert box.width == pytest.approx(2.0, rel=0.05)
    assert box.depth is None


def test_estimate_up_finds_the_floor_and_ignores_walls():
    depth, _ = _box_scene((0.5, 0.5, 0.9), 2.0, 30, pitch_deg=20)
    up = g.estimate_up(depth, 440.0)
    # The camera is pitched down 20 degrees, so in its coordinates the floor normal leans away from the view (-z).
    expected = np.array([0.0, -math.cos(math.radians(20)), -math.sin(math.radians(20))])
    assert up is not None and float(up @ expected) > math.cos(math.radians(3))

    wall = np.tile(np.linspace(2.0, 6.0, 640, dtype=np.float32), (480, 1))  # a wall seen at an angle, no floor
    assert g.estimate_up(wall, 440.0) is None


@pytest.mark.parametrize("yaw", [20, 40, 60])
def test_measure_3d_sizes_a_box_seen_from_its_corner(yaw):
    # 0.5 x 0.5 x 0.9 m box (chair-sized) from eye height: flat width is its diagonal, flat height includes its top.
    f = 440.0
    depth, mask = _box_scene((0.5, 0.5, 0.9), 2.0, yaw)
    flat = g.metric_size(g.mask_bbox(mask), float(np.median(depth[mask])), f)
    (w, h), d, status = AnalysisPipeline._measure_3d(depth, mask, f, flat)
    assert flat[0] > 0.6 and flat[1] > 1.0
    assert w == pytest.approx(0.5, rel=0.1)
    assert h == pytest.approx(0.9, rel=0.06)
    assert d == pytest.approx(0.5, rel=0.12) and status == "measured"


def test_measure_3d_table_seen_from_above():
    # A 1.8 x 0.9 x 0.75 m table: from eye height its top makes it look 1.2+ m tall.
    f = 440.0
    depth, mask = _box_scene((1.8, 0.9, 0.75), 2.5, 30, pitch_deg=25)
    flat = g.metric_size(g.mask_bbox(mask), float(np.median(depth[mask])), f)
    (w, h), d, status = AnalysisPipeline._measure_3d(depth, mask, f, flat)
    assert flat[1] > 1.1
    assert (w, h, d) == (pytest.approx(1.8, rel=0.06), pytest.approx(0.75, rel=0.08), pytest.approx(0.9, rel=0.1))


def test_measure_3d_face_on_object_reports_no_depth():
    f = 440.0
    depth, mask = _box_scene((0.9, 0.75, 1.8), 2.5, 0, pitch_deg=10)  # fridge, front face only
    flat = g.metric_size(g.mask_bbox(mask), float(np.median(depth[mask])), f)
    (w, h), d, status = AnalysisPipeline._measure_3d(depth, mask, f, flat)
    assert w == pytest.approx(0.9, rel=0.05) and h == pytest.approx(1.8, rel=0.05)
    assert d is None and status == "face_on"


def test_measure_3d_reports_fit_failed_for_a_tiny_mask():
    depth = np.full((100, 100), 2.0, np.float32)
    mask = np.zeros((100, 100), bool)
    mask[50:53, 50:53] = True  # 9 pixels: too few to fit a box
    assert AnalysisPipeline._measure_3d(depth, mask, 100.0, (0.06, 0.06)) == ((0.06, 0.06), None, "fit_failed")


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
