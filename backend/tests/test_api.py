import base64

import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.base import Detection
from app.models.registry import DETECTORS
from tests.conftest import make_image_bytes, short_side_fov

CONTRACT_KEYS = {
    "answer", "spoken_answer", "distance_meters", "distance_feet",
    "estimated_dimensions_meters", "confidence_note", "pipeline", "measured", "bbox",
}


def test_health(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "depth_model": "mock-constant-depth", "device": "cpu", "detectors_enabled": []}


def test_analyze_multipart_center(client):
    r = client.post(
        "/analyze",
        files={"image": ("photo.jpg", make_image_bytes(), "image/jpeg")},
        data={"prompt": "How far away is that?"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == CONTRACT_KEYS
    assert body["distance_meters"] == 1.98
    assert body["distance_feet"] == 6.5
    assert body["estimated_dimensions_meters"] is None
    assert body["answer"] == "About 6.5 feet away in the center of your view."
    assert body["spoken_answer"] == "About six and a half feet away in the center."
    assert body["confidence_note"] == (
        "Single-image metric depth estimate, measured at the center of the view with no object mask. "
        "Field of view 75 deg assumed (calibrated default; no fov_deg sent)."
    )
    assert body["measured"] == "center"
    assert body["bbox"] == [288, 216, 352, 264]  # center 10% box of 640x480
    assert body["pipeline"]["fov_deg"] == 75.0 and body["pipeline"]["fov_source"] == "default"
    assert body["pipeline"]["depth_model"] == "mock-constant-depth"
    assert body["pipeline"]["detector_model"] is None
    assert isinstance(body["pipeline"]["latency_ms"], int)


def test_analyze_with_roi_and_fov_gives_dimensions(client):
    # 640px wide, 90 deg hfov -> focal 320px; ROI 0.25 x 0.25 -> 160 x 120 px at 1.98 m
    r = client.post(
        "/analyze",
        files={"image": ("photo.png", make_image_bytes("PNG"), "image/png")},
        data={"fov_deg": "90", "roi_json": '{"x":0.375,"y":0.375,"w":0.25,"h":0.25}'},
    )
    assert r.status_code == 200, r.text
    dims = r.json()["estimated_dimensions_meters"]
    assert dims == {"width": 0.99, "height": 0.74, "depth": None, "depth_status": "no_outline"}
    assert "area you selected" in r.json()["answer"]


def test_empty_fov_field_is_ignored(client):
    r = client.post("/analyze", files={"image": ("a.jpg", make_image_bytes(), "image/jpeg")}, data={"fov_deg": ""})
    assert r.status_code == 200


def test_analyze_json_base64(client):
    b64 = "data:image/jpeg;base64," + base64.b64encode(make_image_bytes()).decode()
    r = client.post("/analyze/json", json={"image_base64": b64, "prompt": "distance in meters?"})
    assert r.status_code == 200, r.text
    assert r.json()["answer"] == "About 2 meters away in the center of your view."


def test_bad_inputs(client):
    jpg = make_image_bytes()
    assert client.post("/analyze", files={"image": ("a.gif", make_image_bytes("GIF"), "image/gif")}).status_code == 415
    assert client.post("/analyze", files={"image": ("a.jpg", b"not an image", "image/jpeg")}).status_code == 415
    r = client.post("/analyze", files={"image": ("a.jpg", jpg, "image/jpeg")}, data={"roi_json": "{bad"})
    assert r.status_code == 422 and "roi_json" in r.json()["detail"]
    r = client.post("/analyze", files={"image": ("a.jpg", jpg, "image/jpeg")}, data={"fov_deg": "500"})
    assert r.status_code == 422
    assert client.post("/analyze/json", json={"image_base64": "!!!"}).status_code == 400


def test_too_large():
    s = Settings(_env_file=None, depth_backend="mock", max_upload_mb=0.001)
    with TestClient(create_app(s)) as c:
        r = c.post("/analyze", files={"image": ("a.png", make_image_bytes("PNG", (800, 800)), "image/png")})
        assert r.status_code == 413


def test_api_key_required_when_configured():
    s = Settings(_env_file=None, depth_backend="mock", api_key="s3cret")
    files = lambda: {"image": ("a.jpg", make_image_bytes(), "image/jpeg")}  # noqa: E731
    with TestClient(create_app(s)) as c:
        assert c.get("/health").status_code == 200  # health stays open
        assert c.post("/analyze", files=files()).status_code == 401
        assert c.post("/analyze", files=files(), headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.post("/analyze", files=files(), headers={"X-API-Key": "s3cret"}).status_code == 200
        assert c.post("/analyze", files=files(), headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_model_load_failure_reports_degraded():
    s = Settings(_env_file=None, depth_backend="does-not-exist")
    with TestClient(create_app(s)) as c:
        assert c.get("/health").json()["status"] == "degraded"
        r = c.post("/analyze", files={"image": ("a.jpg", make_image_bytes(), "image/jpeg")})
        assert r.status_code == 503


def test_detector_plugin_is_used():
    class FakeDetector:
        name = "fake"
        model_id = "fake-detector-v0"

        def detect(self, image, prompt):
            w, h = image.size
            mask = np.zeros((h, w), dtype=bool)
            mask[200:280, 280:360] = True
            return [
                Detection("chair", 0.9, (0, 0, 50, 50)),
                Detection("coffee mug", 0.6, (280, 200, 360, 280), mask),
            ]

    DETECTORS["fake"] = lambda settings: FakeDetector()
    try:
        s = Settings(_env_file=None, depth_backend="mock", detectors="fake", mock_distance_m=1.0)
        with TestClient(create_app(s)) as c:
            assert c.get("/health").json()["detectors_enabled"] == ["fake"]
            r = c.post(
                "/analyze",
                files={"image": ("a.jpg", make_image_bytes(), "image/jpeg")},
                data={"prompt": "how big is the mug?"},
            )
            body = r.json()
            assert body["pipeline"]["detector_model"] == "fake-detector-v0"
            assert body["answer"].startswith("The coffee mug is roughly")
            assert body["estimated_dimensions_meters"] is not None
            assert "object mask" in body["confidence_note"]
    finally:
        DETECTORS.pop("fake", None)


# --------------------------------------------------------------------------- detector + segmenter

class BoxDetector:
    """Finds a 'cat' box in the middle of the image; finds nothing for other queries."""

    name = "boxdet"
    model_id = "box-detector"

    def __init__(self):
        self.queries = []

    def detect(self, image, query):
        self.queries.append(query)
        w, h = image.size
        if "cat" not in query:
            return []
        return [
            Detection("cat", 0.8, (w * 0.25, h * 0.25, w * 0.75, h * 0.75)),
            Detection("cat", 0.7, (0, h * 0.4, w * 0.2, h * 0.6)),  # small cat at the far left
        ]


class SquareSegmenter:
    """Returns a 100x100 px mask around the box center or point."""

    name = "squareseg"
    model_id = "square-seg"

    def __init__(self, fail=False):
        self.fail = fail

    def segment(self, image, *, box=None, point=None):
        if self.fail:
            raise RuntimeError("boom")
        w, h = image.size
        cx, cy = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2) if box else point
        mask = np.zeros((h, w), dtype=bool)
        mask[int(cy) - 50 : int(cy) + 50, int(cx) - 50 : int(cx) + 50] = True
        return mask


import contextlib  # noqa: E402

from app.models.registry import SEGMENTERS  # noqa: E402


@contextlib.contextmanager
def detection_client(seg_fail=False, segmenter=True):
    det = BoxDetector()
    DETECTORS["boxdet"] = lambda s: det
    SEGMENTERS["squareseg"] = lambda s: SquareSegmenter(fail=seg_fail)
    try:
        s = Settings(
            _env_file=None, depth_backend="mock", mock_distance_m=2.0, default_hfov_deg=short_side_fov(90.0),
            detectors="boxdet", segmenter="squareseg" if segmenter else "",
        )
        with TestClient(create_app(s)) as c:
            c.detector = det
            yield c
    finally:
        DETECTORS.pop("boxdet", None)
        SEGMENTERS.pop("squareseg", None)


def _ask(c, prompt, **data):
    r = c.post("/analyze", files={"image": ("a.jpg", make_image_bytes(), "image/jpeg")}, data={"prompt": prompt, **data})
    assert r.status_code == 200, r.text
    return r.json()


def test_named_object_is_detected_then_segmented():
    with detection_client() as c:
        assert c.get("/health").json()["detectors_enabled"] == ["boxdet", "squareseg"]
        body = _ask(c, "How big is the cat?")
        assert c.detector.queries == ["cat"]
        assert body["answer"] == "The cat is roughly 2 by 2 feet. It's about 6.5 feet away."
        assert body["pipeline"]["detector_model"] == "box-detector + square-seg"
        # 100 px mask at 2 m with focal 320 px (640 px wide, 90 deg) -> 0.625 m
        assert body["estimated_dimensions_meters"] == {"width": 0.63, "height": 0.62, "depth": None, "depth_status": "face_on"}
        assert "object mask" in body["confidence_note"]


def test_target_field_overrides_prompt():
    with detection_client() as c:
        body = _ask(c, "how far is the dog?", target="cat")
        assert c.detector.queries == ["cat"]
        assert body["answer"].startswith("The cat")


def test_object_not_found_falls_back_to_center():
    with detection_client() as c:
        body = _ask(c, "How far is the giraffe?")
        assert body["answer"] == "I couldn't find a giraffe. The center of your view is about 6.5 feet away."
        assert body["estimated_dimensions_meters"] is None
        assert body["pipeline"]["detector_model"] is None
        assert "giraffe" in body["confidence_note"]


def test_unnamed_object_uses_center_point_segmentation():
    with detection_client() as c:
        body = _ask(c, "how big is that?")
        assert c.detector.queries == []  # nothing to search for
        assert body["answer"].startswith("The object in the center of your view is roughly 2 by 2 feet.")
        assert body["spoken_answer"].startswith("That's roughly two by two feet.")
        assert body["estimated_dimensions_meters"] == {"width": 0.63, "height": 0.62, "depth": None, "depth_status": "face_on"}
        assert body["pipeline"]["detector_model"] == "square-seg"


def test_roi_is_refined_by_segmenter():
    with detection_client() as c:
        body = _ask(c, "how big is this", roi_json='{"x":0.25,"y":0.25,"w":0.5,"h":0.5}')
        assert body["estimated_dimensions_meters"] == {"width": 0.63, "height": 0.62, "depth": None, "depth_status": "face_on"}
        assert "mask inside the selected box" in body["confidence_note"]


def test_segmenter_failure_degrades_to_box():
    with detection_client(seg_fail=True) as c:
        body = _ask(c, "How big is the cat?")
        assert body["pipeline"]["detector_model"] == "box-detector"
        # box is half the image: 320 x 240 px at 2 m, focal 320 -> 2.0 x 1.5 m
        assert body["estimated_dimensions_meters"] == {"width": 2.0, "height": 1.5, "depth": None, "depth_status": "no_outline"}
        assert "bounding box" in body["confidence_note"]


def test_side_word_picks_leftmost_object():
    with detection_client(segmenter=False) as c:
        center = _ask(c, "How big is the cat?")
        left = _ask(c, "How big is the cat on the left?")
        assert center["estimated_dimensions_meters"] == {"width": 2.0, "height": 1.5, "depth": None, "depth_status": "no_outline"}
        # left cat box: 128 x 96 px at 2 m, focal 320 -> 0.8 x 0.6 m
        assert left["estimated_dimensions_meters"] == {"width": 0.8, "height": 0.6, "depth": None, "depth_status": "no_outline"}


def test_large_photo_is_shrunk_without_changing_the_answer():
    big = make_image_bytes(size=(3200, 2400))
    roi = '{"x":1200,"y":900,"w":800,"h":600,"units":"px"}'  # pixel ROI in original-photo coordinates
    results = []
    for limit in (0, 800):
        s = Settings(_env_file=None, depth_backend="mock", mock_distance_m=2.0, default_hfov_deg=short_side_fov(90.0), max_image_side=limit)
        with TestClient(create_app(s)) as c:
            r = c.post("/analyze", files={"image": ("a.jpg", big, "image/jpeg")}, data={"roi_json": roi})
            assert r.status_code == 200, r.text
            results.append(r.json())
    full, small = results
    # same straight-line distance either way (slightly over the 2 m z-depth: the box spans off-center pixels)
    assert full["distance_meters"] == small["distance_meters"] == 2.03
    # 800 px of 3200 at 90 deg (focal 1600 px) and 2 m -> 1.0 x 0.75 m, whatever the resolution
    assert full["estimated_dimensions_meters"] == small["estimated_dimensions_meters"] == {"width": 1.0, "height": 0.75, "depth": None, "depth_status": "no_outline"}


def test_off_center_object_distance_is_straight_line_and_size_uses_depth():
    # Mock depth is a flat wall 2 m away (z). An ROI near the left edge is farther in a straight line.
    s = Settings(_env_file=None, depth_backend="mock", mock_distance_m=2.0, default_hfov_deg=short_side_fov(90.0))
    with TestClient(create_app(s)) as c:
        r = c.post("/analyze", files={"image": ("a.jpg", make_image_bytes(), "image/jpeg")},
                   data={"roi_json": '{"x":0,"y":0.45,"w":0.1,"h":0.1}'})
        body = r.json()
    # 640 px wide, 90 deg -> focal 320; box center ~288 px left of center -> factor ~1.35
    assert 2.6 < body["distance_meters"] < 2.75
    # size from z = 2 m: 64 x 48 px -> 0.4 x 0.3 m
    assert body["estimated_dimensions_meters"] == {"width": 0.4, "height": 0.3, "depth": None, "depth_status": "no_outline"}


def test_fov_from_request_is_reported():
    s = Settings(_env_file=None, depth_backend="mock")
    with TestClient(create_app(s)) as c:
        body = c.post("/analyze", files={"image": ("a.jpg", make_image_bytes(), "image/jpeg")},
                      data={"fov_deg": "68.5"}).json()
    assert body["pipeline"]["fov_deg"] == 68.5 and body["pipeline"]["fov_source"] == "request"
    assert "Field of view 68.5 deg from the app (fov_deg)." in body["confidence_note"]


def test_bbox_is_in_original_photo_pixels_after_shrinking():
    s = Settings(_env_file=None, depth_backend="mock", max_image_side=800)
    with TestClient(create_app(s)) as c:
        body = c.post("/analyze", files={"image": ("a.jpg", make_image_bytes(size=(3200, 2400)), "image/jpeg")},
                      data={"roi_json": '{"x":0.25,"y":0.25,"w":0.5,"h":0.5}'}).json()
    assert body["measured"] == "roi"
    assert body["bbox"] == [800, 600, 2400, 1800]


def test_detection_bbox_is_the_tight_mask_box():
    with detection_client() as c:
        body = _ask(c, "How big is the cat?")
    # SquareSegmenter: 100 px square around the 640x480 image center
    assert body["measured"] == "detection"
    assert body["bbox"] == [270, 190, 370, 290]


def test_default_fov_follows_photo_orientation():
    # The calibrated default spans the photo's short side: portrait photos use it as-is, landscape ones get the
    # wider horizontal FOV of the same camera turned sideways.
    s = Settings(_env_file=None, depth_backend="mock", default_hfov_deg=72.0)
    with TestClient(create_app(s)) as c:
        portrait = c.post("/analyze", files={"image": ("a.jpg", make_image_bytes(size=(480, 640)), "image/jpeg")}).json()
        landscape = c.post("/analyze", files={"image": ("a.jpg", make_image_bytes(size=(640, 480)), "image/jpeg")}).json()
        sent = c.post("/analyze", files={"image": ("a.jpg", make_image_bytes(size=(640, 480)), "image/jpeg")},
                      data={"fov_deg": "72"}).json()
    assert portrait["pipeline"]["fov_deg"] == 72.0
    assert landscape["pipeline"]["fov_deg"] == 88.2
    assert landscape["pipeline"]["fov_source"] == "default"
    assert sent["pipeline"]["fov_deg"] == 72.0  # an explicit fov_deg is used exactly as sent
