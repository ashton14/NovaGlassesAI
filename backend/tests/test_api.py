import base64

import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.base import Detection
from app.models.registry import DETECTORS
from tests.conftest import make_image_bytes

CONTRACT_KEYS = {
    "answer", "spoken_answer", "distance_meters", "distance_feet",
    "estimated_dimensions_meters", "confidence_note", "pipeline",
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
    assert body["confidence_note"] == "Single-image metric depth estimate without camera calibration or object mask."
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
    assert dims == {"width": 0.99, "height": 0.74}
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
            assert body["answer"].startswith("The coffee mug is about")
            assert body["estimated_dimensions_meters"] is not None
            assert "object mask" in body["confidence_note"]
    finally:
        DETECTORS.pop("fake", None)
