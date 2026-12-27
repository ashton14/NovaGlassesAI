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
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        contrast_classes: tuple[str, ...] = CONTRAST_CLASSES,
        verify_threshold: float = 0.15,
        rival_margin: float = 0.05,
    ):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.model_id = model_id
        self.device = resolve_device(device)
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.contrast_classes = contrast_classes
        self.verify_threshold = verify_threshold
        self.rival_margin = rival_margin
        log.info("Loading %s on %s", model_id, self.device)
        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()
        # The box-threshold kwarg was renamed across transformers versions.
        params = inspect.signature(self.processor.post_process_grounded_object_detection).parameters
        self._threshold_kw = "threshold" if "threshold" in params else "box_threshold"
        self._lock = threading.Lock()

    def _run(
        self, image: Image.Image, prompts: list[list[str]], thresholds: list[float]
    ) -> list[list[tuple[str, float, tuple]]]:
        """Run several text prompts against one image in a single batched forward pass."""
        texts = [" . ".join(phrases) + " ." for phrases in prompts]  # Grounding DINO expects "a . b ."
        inputs = self.processor(
            images=[image] * len(texts), text=texts, padding="longest", return_tensors="pt"
        ).to(self.device)
        with self._lock, self._torch.inference_mode():
            outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            text_threshold=self.text_threshold,
            target_sizes=[(image.height, image.width)] * len(texts),
            **{self._threshold_kw: min(thresholds)},
        )
        out = []
        for result, threshold in zip(results, thresholds):
            labels = result.get("text_labels", result.get("labels"))
            out.append([
                ((label.strip() if isinstance(label, str) else ""), float(score), tuple(box))
                for box, score, label in zip(result["boxes"].tolist(), result["scores"].tolist(), labels)
                if score >= threshold
            ])
        return out

    def detect(self, image: Image.Image, query: str) -> list[Detection]:
        """Two prompts (batched). 1: the query alone, for recall. 2: the query among common objects; a candidate is
        dropped only if pass 2 confidently gives its spot a different label (a cat asked for as "giraffe")."""
        query = query.strip().lower().rstrip(".")
        if not query:
            return []
        query_words = _words(query)

        others = [c for c in self.contrast_classes if not (_words(c) & query_words)]
        # Both passes in one batch: on a GPU this costs little more than one pass.
        candidates, verify = self._run(
            image, [[query], [query, *others]], [self.box_threshold, self.verify_threshold]
        )
        log.info("gdino %r pass1: %s", query, [(round(s, 2), l) for l, s, _ in candidates[:5]])
        if not candidates:
            return []
        log.info("gdino %r pass2: %s", query, [(round(s, 2), l) for l, s, _ in verify[:8]])

        detections = []
        for _, score, box in candidates:
            own = rival = 0.0
            rival_label = ""
            for label, v_score, v_box in verify:
                if _iou(box, v_box) < 0.5:
                    continue
                words = _words(label)
                if words and words <= query_words:
                    own = max(own, v_score)
                elif v_score > rival:
                    rival, rival_label = v_score, label
            if rival > own + self.rival_margin:
                log.info("gdino %r: dropped box %.2f, looks more like %r (%.2f vs %.2f)",
                         query, score, rival_label, rival, own)
                continue
            detections.append(Detection(label=query, score=score, box_xyxy=box))
        return detections


def _iou(a: tuple, b: tuple) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
