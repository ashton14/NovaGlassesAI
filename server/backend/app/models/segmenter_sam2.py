"""SAM 2 promptable segmenter (box or point prompt) via Hugging Face transformers."""

from __future__ import annotations

import logging
import threading

import numpy as np
from PIL import Image

from app.models.device import resolve_device

log = logging.getLogger(__name__)


class Sam2Segmenter:
    name = "sam2"

    def __init__(self, model_id: str = "facebook/sam2.1-hiera-small", device: str = "auto"):
        import torch
        from transformers import Sam2Model, Sam2Processor

        self.model_id = model_id
        self.device = resolve_device(device)
        log.info("Loading %s on %s", model_id, self.device)
        self._torch = torch
        self.processor = Sam2Processor.from_pretrained(model_id)
        self.model = Sam2Model.from_pretrained(model_id).to(self.device).eval()
        self._lock = threading.Lock()

    def segment(
        self,
        image: Image.Image,
        *,
        box: tuple[float, float, float, float] | None = None,
        point: tuple[float, float] | None = None,
    ) -> np.ndarray | None:
        if box is None and point is None:
            return None
        kwargs: dict = {}
        if box is not None:
            kwargs["input_boxes"] = [[[float(v) for v in box]]]
        else:
            kwargs["input_points"] = [[[[float(point[0]), float(point[1])]]]]
            kwargs["input_labels"] = [[[1]]]
        inputs = self.processor(images=image, return_tensors="pt", **kwargs).to(self.device)
        # A box is unambiguous; a single point benefits from several candidate masks.
        multimask = box is None
        with self._lock, self._torch.inference_mode():
            outputs = self.model(**inputs, multimask_output=multimask)
        masks = self.processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
        masks = masks[0]  # first (only) prompted object -> (num_masks, H, W)
        scores = outputs.iou_scores[0, 0].float().cpu()
        best = int(scores.argmax()) if masks.shape[0] > 1 else 0
        mask = masks[best].numpy().astype(bool)
        return mask if mask.any() else None
