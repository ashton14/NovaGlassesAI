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

_WORD_RE = re.compile(r"[a-z0-9]+")

# Background surfaces: kept in the contrast prompt but never allowed to veto a detection.
SURFACES = {"wall", "floor", "building"}

# Things that are a kind of (or another name for) a contrast class, so that class winning the double-check
# doesn't mean the object is absent ("sandal" vs "shoe"). Anything not listed is asked of the LLM, if any.
KIND_OF: dict[str, set[str]] = {
    "shoe": {"sandal", "slipper", "sneaker", "boot", "heel", "loafer", "cleat", "croc", "flip flop", "trainer",
             "footwear", "flat", "moccasin"},
    "person": {"man", "woman", "guy", "girl", "boy", "kid", "child", "baby", "toddler", "people", "lady", "dude",
               "human", "adult", "teenager", "friend", "player"},
    "cat": {"kitten", "kitty"},
    "dog": {"puppy", "pup"},
    "cup": {"mug", "glass", "teacup", "tumbler"},
    "couch": {"sofa", "loveseat", "settee"},
    "chair": {"armchair", "stool", "seat", "recliner"},
    "phone": {"iphone", "smartphone", "cellphone", "cell phone", "mobile"},
    "tv": {"television", "monitor", "screen"},
    "laptop": {"computer", "notebook", "macbook"},
    "bag": {"backpack", "purse", "handbag", "suitcase", "tote"},
    "bottle": {"water bottle", "flask", "jar"},
    "table": {"desk", "counter", "nightstand"},
    "car": {"truck", "van", "suv", "taxi", "vehicle", "jeep"},
    "bicycle": {"bike"},
    "plant": {"flower", "succulent", "cactus"},
    "book": {"notebook", "magazine"},
    "box": {"package", "crate", "carton"},
    "sign": {"stop sign", "street sign"},
    "door": {"doorway", "gate"},
    "lamp": {"light"},
    "pillow": {"cushion"},
}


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
        retry_threshold: float = 0.18,
        own_weight: float = 0.75,
        rival_margin: float = 0.05,
        same_kind=None,
    ):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.model_id = model_id
        self.device = resolve_device(device)
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.contrast_classes = contrast_classes
        self.verify_threshold = verify_threshold
        self.retry_threshold = retry_threshold
        self.own_weight = own_weight
        self.rival_margin = rival_margin
        # Optional callable(query, rival) -> bool | None, e.g. backed by the LLM parser; set after construction.
        self.same_kind = same_kind
        self._kin_cache: dict[tuple[str, str], bool] = {}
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
            # Newer transformers return names under text_labels and warn when labels is read, so read labels
            # only on versions that don't have text_labels.
            labels = result["text_labels"] if "text_labels" in result else result["labels"]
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
        # Fallback search term: the last word ("ai4 sign" -> "sign"), in case the full phrase confuses the model.
        head = _WORD_RE.findall(query)[-1:] or [query]
        head = head[0] if head[0] != query else None
        prompts = [[query], [query, *others]] + ([[head]] if head else [])
        # Everything in one batch (on a GPU this costs little more than one pass), at the lowest threshold any
        # attempt needs; the attempts below then filter by their own threshold.
        floor = min(self.box_threshold, self.retry_threshold, self.verify_threshold)
        results = self._run(image, prompts, [floor] * len(prompts))
        primary, verify = results[0], results[1]
        fallback = results[2] if head else []
        log.info("gdino %r pass1: %s", query, [(round(s, 2), l) for l, s, _ in primary[:5]])
        if head:
            log.info("gdino %r head %r: %s", query, head, [(round(s, 2), l) for l, s, _ in fallback[:5]])
        log.info("gdino %r pass2: %s", query, [(round(s, 2), l) for l, s, _ in verify[:8]])

        # Attempts in order: full phrase, last word, then both again at a lower threshold.
        attempts = [(primary, self.box_threshold), (fallback, self.box_threshold),
                    (primary, self.retry_threshold), (fallback, self.retry_threshold)]
        for i, (found, threshold) in enumerate(attempts):
            candidates = [c for c in found if c[1] >= threshold]
            if not candidates:
                continue
            detections = self._verify(query, query_words, candidates, verify)
            if detections:
                if i:
                    log.info("gdino %r: found on fallback attempt %d", query, i)
                return detections
        return []

    def _verify(self, query, query_words, candidates, verify) -> list[Detection]:
        """Drop a candidate only if the contrast pass confidently labels the same spot as a different object."""
        detections = []
        for _, score, box in candidates:
            # A strong match on its own counts for the object too (scaled: single-phrase scores run higher).
            own = self.own_weight * score
            rival = 0.0
            rival_label = ""
            for label, v_score, v_box in verify:
                if _iou(box, v_box) < 0.5:
                    continue
                words = _words(label)
                if words and words <= query_words:
                    own = max(own, v_score)
                elif words & SURFACES:
                    # Walls, floors and buildings sit behind everything large (a sign on a wall); they help
                    # the model label other things but never veto an object.
                    continue
                elif v_score > rival:
                    rival, rival_label = v_score, label
            if rival > own + self.rival_margin:
                if self._is_kind(query, rival_label):
                    log.info("gdino %r: kept box %.2f; %r is the same kind of thing", query, score, rival_label)
                else:
                    log.info("gdino %r: dropped box %.2f, looks more like %r (%.2f vs %.2f)",
                             query, score, rival_label, rival, own)
                    continue
            detections.append(Detection(label=query, score=score, box_xyxy=box))
        return detections

    def _is_kind(self, query: str, rival: str) -> bool:
        """Is the query a kind of / another name for the rival label ("sandal" vs "shoe")? Cached."""
        key = (query, rival)
        if key in self._kin_cache:
            return self._kin_cache[key]
        query_words, rival_words = _words(query), _words(rival)
        answer = None
        for cls, kinds in KIND_OF.items():
            if _words(cls) == rival_words:
                answer = any(_words(k) <= query_words for k in kinds) or None
        if answer is None and self.same_kind is not None:
            try:
                answer = self.same_kind(query, rival)
            except Exception:
                log.exception("same_kind check failed")
        self._kin_cache[key] = bool(answer)
        return bool(answer)


def _iou(a: tuple, b: tuple) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
