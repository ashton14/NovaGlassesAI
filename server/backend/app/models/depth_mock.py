"""Constant-depth backend for tests and for developing the API without a GPU or model download."""

from __future__ import annotations

import numpy as np
from PIL import Image

from app.models.base import DepthResult


class MockDepthEstimator:
    model_id = "mock-constant-depth"
    device = "cpu"

    def __init__(self, distance_m: float = 2.0):
        self.distance_m = distance_m

    def predict(self, image: Image.Image, focal_px: float) -> DepthResult:
        width, height = image.size
        return DepthResult(
            depth_m=np.full((height, width), self.distance_m, dtype=np.float32),
            model_id=self.model_id,
        )
