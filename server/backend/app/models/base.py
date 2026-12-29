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
    """Open-vocabulary object detector. ``query`` is the object phrase, e.g. "red chair"."""

    name: str
    model_id: str

    def detect(self, image: Image.Image, query: str) -> list[Detection]: ...


MEASURES = ("distance", "height", "width", "length", "size", "elevation")
RELATIONS = ("compare_distance", "compare_size", "gap", "fit")


@dataclass(frozen=True)
class ObjectQuery:
    """One object the user asked about."""

    name: str  # e.g. "red chair"
    side: str | None = None  # "left" | "right" | "top" | "bottom" | None
    alternates: tuple[str, ...] = ()  # other names a detector may know it by ("sofa" for "couch")
    all: bool = False  # "both chairs", "all the cups": measure every one found


@dataclass
class ParsedQuery:
    """What the user asked. ``target``/``side`` mirror the first object, so single-object code can ignore
    ``objects``. Pass either ``target`` (one object) or ``objects`` (one or more)."""

    target: str | None  # object phrase to look for, e.g. "red chair"; None = "that"/"this"/nothing named
    side: str | None = None  # "left" | "right" | "top" | "bottom" | None
    objects: tuple[ObjectQuery, ...] = ()
    # Measurements asked for, in order (see MEASURES). Empty = work them out from the prompt's words.
    measures: tuple[str, ...] = ()
    relation: str | None = None  # see RELATIONS; None = just measure each object
    units: str | None = None  # "metric" | "imperial" | None (not said)

    def __post_init__(self) -> None:
        if self.objects:
            self.target, self.side = self.objects[0].name, self.objects[0].side
        elif self.target:
            self.objects = (ObjectQuery(self.target, self.side),)


@runtime_checkable
class QueryParser(Protocol):
    """Understands the user's question. Returns None if it can't, so the caller falls back to rules."""

    name: str
    model_id: str

    def parse(self, prompt: str) -> ParsedQuery | None: ...


@runtime_checkable
class Segmenter(Protocol):
    """Promptable segmenter: returns an (H, W) bool mask for the object at ``box`` or ``point``, or None."""

    name: str
    model_id: str

    def segment(
        self,
        image: Image.Image,
        *,
        box: tuple[float, float, float, float] | None = None,
        point: tuple[float, float] | None = None,
    ) -> np.ndarray | None: ...
