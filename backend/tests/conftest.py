from __future__ import annotations

import io
import math

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app


def make_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (640, 480)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 140, 160)).save(buf, format=fmt)
    return buf.getvalue()


def short_side_fov(landscape_hfov_deg: float) -> float:
    """The short-side default FOV that gives `landscape_hfov_deg` horizontally on the 4:3 landscape test images,
    so geometry tests can keep reasoning in round numbers ("640 px wide at 90 deg -> focal 320")."""
    return math.degrees(2 * math.atan(math.tan(math.radians(landscape_hfov_deg) / 2) * 3 / 4))


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, depth_backend="mock", mock_distance_m=1.98, default_hfov_deg=short_side_fov(75.0))


@pytest.fixture
def client(settings: Settings):
    with TestClient(create_app(settings)) as c:
        yield c
