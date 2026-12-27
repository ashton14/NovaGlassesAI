"""Depth Anything 3 metric depth backend (https://github.com/ByteDance-Seed/Depth-Anything-3)."""

from __future__ import annotations

import inspect
import logging
import threading

import numpy as np
from PIL import Image

from app.models.base import DepthResult

log = logging.getLogger(__name__)

# DA3METRIC outputs a canonical depth; meters = focal_px * output / CANONICAL_FOCAL,
# with focal_px measured at the resolution the network processed.
CANONICAL_FOCAL = 300.0


def resolve_device(requested: str) -> str:
    import torch

    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DA3DepthEstimator:
    def __init__(self, model_id: str, device: str = "auto", process_res: int = 504):
        import torch
        from depth_anything_3.api import DepthAnything3

        self.model_id = model_id
        self.device = resolve_device(device)
        self.process_res = process_res
        # Metric checkpoints emit canonical depth that must be scaled by focal length;
        # the nested/giant checkpoints already emit meters.
        self.needs_focal_scaling = "METRIC" in model_id.upper()

        log.info("Loading %s on %s", model_id, self.device)
        self._torch = torch
        self.model = DepthAnything3.from_pretrained(model_id).to(device=torch.device(self.device)).eval()
        self._accepts_process_res = "process_res" in inspect.signature(self.model.inference).parameters
        self._lock = threading.Lock()  # one inference at a time on the accelerator

    def predict(self, image: Image.Image, focal_px: float) -> DepthResult:
        width, height = image.size
        kwargs = {"process_res": self.process_res} if self._accepts_process_res else {}

        with self._lock, self._torch.inference_mode():
            prediction = self.model.inference([image], **kwargs)

        raw = np.asarray(prediction.depth[0], dtype=np.float32)
        proc_h, proc_w = raw.shape

        if self.needs_focal_scaling:
            scale = 0.5 * (proc_w / width + proc_h / height)
            depth = raw * (focal_px * scale) / CANONICAL_FOCAL
        else:
            depth = raw

        if (proc_w, proc_h) != (width, height):
            depth = np.asarray(
                Image.fromarray(depth, mode="F").resize((width, height), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
        return DepthResult(depth_m=depth, model_id=self.model_id)
