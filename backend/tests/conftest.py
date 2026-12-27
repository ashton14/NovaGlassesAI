from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app


def make_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (640, 480)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 140, 160)).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, depth_backend="mock", mock_distance_m=1.98, default_hfov_deg=75.0)


@pytest.fixture
def client(settings: Settings):
    with TestClient(create_app(settings)) as c:
        yield c
