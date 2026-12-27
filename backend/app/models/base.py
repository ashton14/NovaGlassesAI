"""Model interfaces. Anything implementing these protocols can be plugged into the pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from PIL import Image


@dataclass
class DepthResult:
    depth_m: np.ndarray  # (H, W) float32 metric depth in meters, aligned with the input image
    model_id: str


@runtime_checkable
class DepthEstimator(Protocol):
    model_id: str
    device: str

    def predict(self, image: Image.Image, focal_px: float) -> DepthResult:
        """Return metric depth for ``image``. ``focal_px`` is the focal length at the image's resolution."""
        ...


@dataclass
class Detection:
    label: str
    score: float
    box_xyxy: tuple[float, float, float, float]  # pixel coords in the input image
    mask: np.ndarray | None = None  # optional (H, W) bool mask in the input image


@runtime_checkable
class Detector(Protocol):
    """Object detector or segmenter. ``prompt`` lets open-vocabulary models focus on what the user asked."""

    name: str
    model_id: str

    def detect(self, image: Image.Image, prompt: str) -> list[Detection]: ...
