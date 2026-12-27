"""Grounding DINO open-vocabulary detector via Hugging Face transformers."""

from __future__ import annotations

import inspect
import logging
import re
import threading

from PIL import Image

from app.models.base import Detection
from app.models.device import resolve_device

log = logging.getLogger(__name__)

# Grounding DINO matches *something* to any single phrase ("giraffe" -> the cat). Asking for common objects
# alongside the query lets each object take its own label, so look-alikes stop answering to the query.
CONTRAST_CLASSES = (
    "person", "dog", "cat", "car", "chair", "couch", "table", "bed", "door", "window", "tv", "laptop", "phone",
    "bottle", "cup", "book", "plant", "bag", "bicycle", "sign", "tree", "building", "wall", "floor", "box",
    "shoe", "remote", "pillow", "blanket", "lamp", "keyboard", "clock",
)

_WORD_RE = re.compile(r"[a-z]+")


def _words(text: str) -> set[str]:
    """Lowercase words with a plural 's' stripped, so 'cats' matches 'cat'."""
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in _WORD_RE.findall(text.lower())}


class GroundingDinoDetector:
    name = "grounding_dino"

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-base",
        device: str = "auto",
        box_threshold: float = 0.3,
        text_threshold: float = 0.25,
        contrast_classes: tuple[str, ...] = CONTRAST_CLASSES,
    ):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.model_id = model_id
        self.device = resolve_device(device)
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.contrast_classes = contrast_classes
        log.info("Loading %s on %s", model_id, self.device)
        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()
        # The box-threshold kwarg was renamed across transformers versions.
        params = inspect.signature(self.processor.post_process_grounded_object_detection).parameters
        self._threshold_kw = "threshold" if "threshold" in params else "box_threshold"
        self._lock = threading.Lock()

    def detect(self, image: Image.Image, query: str) -> list[Detection]:
        query = query.strip().lower().rstrip(".")
        if not query:
            return []
        query_words = _words(query)
        others = [c for c in self.contrast_classes if not (_words(c) & query_words)]
        text = " . ".join([query, *others]) + " ."  # Grounding DINO expects "phrase one . phrase two ."
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.device)
        with self._lock, self._torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            text_threshold=self.text_threshold,
            target_sizes=[(image.height, image.width)],
            **{self._threshold_kw: self.box_threshold},
        )[0]
        labels = result.get("text_labels", result.get("labels"))
        detections = []
        for box, score, label in zip(result["boxes"].tolist(), result["scores"].tolist(), labels):
            label = label.strip() if isinstance(label, str) else ""
            # Keep only boxes labelled with (part of) the query and nothing else.
            if not label or not _words(label) or not _words(label) <= query_words:
                continue
            detections.append(Detection(label=query, score=float(score), box_xyxy=tuple(box)))
        return detections
