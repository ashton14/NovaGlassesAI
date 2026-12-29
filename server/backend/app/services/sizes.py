"""What sizes things usually are: used to correct the depth scale and to catch answers that can't be right.

A single photo's metric depth is often off by a constant factor (10-20% is common). If the photo shows something
whose size barely varies, such as a door or a stop sign, the measured size of that thing reveals the factor, and
every distance and size in the photo can be corrected by it.
"""

from __future__ import annotations

import re
from collections.abc import Callable

_WORD_RE = re.compile(r"[a-z0-9]+")

# name -> (which measured side, standard size in meters). Only things whose size varies by a few percent.
STANDARD_SIZES: dict[str, tuple[str, float]] = {
    "door": ("height", 2.03),  # US interior/exterior 80 in; most of Europe is 1.98-2.1 m
    "doorway": ("height", 2.03),
    "front door": ("height", 2.03),
    "stop sign": ("width", 0.76),  # 30 in, US and most of the world (75 cm)
    "soda can": ("height", 0.122),
    "can of soda": ("height", 0.122),
    "basketball": ("max", 0.24),
    "soccer ball": ("max", 0.22),
    "football": ("max", 0.22),
    "tennis ball": ("max", 0.067),
    "credit card": ("max", 0.0856),
    "dollar bill": ("max", 0.156),
    "sheet of paper": ("max", 0.29),
    "piece of paper": ("max", 0.29),
}

# Range of the largest visible side (max of width and height) for common things, in meters. Deliberately loose:
# it only has to catch answers that are clearly impossible, not judge good ones.
TYPICAL_SIZES: dict[str, tuple[float, float]] = {
    "person": (0.5, 2.2), "man": (1.4, 2.1), "woman": (1.4, 2.0), "child": (0.5, 1.7), "kid": (0.5, 1.7),
    "baby": (0.4, 0.9), "cat": (0.25, 1.0), "kitten": (0.12, 0.5), "dog": (0.2, 1.3), "puppy": (0.15, 0.7),
    "car": (1.3, 6.0), "truck": (1.8, 20.0), "bus": (2.5, 18.0), "bicycle": (0.9, 2.0), "bike": (0.9, 2.0),
    "motorcycle": (1.0, 2.5), "chair": (0.4, 1.3), "couch": (0.7, 3.5), "sofa": (0.7, 3.5),
    "table": (0.4, 3.5), "coffee table": (0.4, 1.8), "desk": (0.6, 2.4), "bed": (0.9, 2.5),
    "door": (1.8, 2.6), "doorway": (1.8, 2.6), "window": (0.3, 3.5), "tv": (0.3, 2.2), "television": (0.3, 2.2),
    "monitor": (0.3, 1.0), "laptop": (0.25, 0.45), "phone": (0.1, 0.2), "keyboard": (0.25, 0.5),
    "mouse": (0.08, 0.14), "bottle": (0.1, 0.5), "water bottle": (0.15, 0.35), "cup": (0.06, 0.2),
    "mug": (0.07, 0.15), "glass": (0.06, 0.25), "book": (0.12, 0.45), "backpack": (0.3, 0.7),
    "bag": (0.2, 0.9), "suitcase": (0.4, 1.0), "shoe": (0.15, 0.35), "lamp": (0.2, 2.0), "clock": (0.1, 1.0),
    "fridge": (1.2, 2.0), "refrigerator": (1.2, 2.0), "microwave": (0.4, 0.65), "toilet": (0.6, 0.85),
    "sink": (0.3, 1.2), "oven": (0.5, 1.0), "pillow": (0.3, 1.0), "plant": (0.1, 4.0), "tree": (1.0, 60.0),
    "stop sign": (0.6, 0.95), "basketball": (0.22, 0.26), "soccer ball": (0.2, 0.24), "tennis ball": (0.06, 0.075),
    "remote": (0.12, 0.25), "box": (0.05, 2.0), "trash can": (0.3, 1.3), "fire hydrant": (0.5, 1.1),
    "traffic light": (0.7, 1.5), "bench": (0.8, 2.5), "shelf": (0.3, 2.5), "bookshelf": (0.6, 2.4),
    "guitar": (0.8, 1.1), "pizza": (0.2, 0.5), "banana": (0.12, 0.25), "apple": (0.06, 0.1),
    "orange": (0.06, 0.1), "horse": (1.4, 2.6), "cow": (1.3, 2.6), "bird": (0.08, 1.2),
}


def _words(text: str) -> tuple[str, ...]:
    """Lowercase words with a plural 's' dropped ('doors' -> 'door')."""
    return tuple(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
                 for w in _WORD_RE.findall(text.lower()))


def _lookup(table: dict, label: str):
    """Exact name first, then the longest table name that ends the label ("red door" -> "door").
    "garage door" doesn't match "door" for standard sizes: callers pass exact=True there."""
    words = _words(label)
    for n in range(len(words), 0, -1):
        key = " ".join(words[-n:])
        if key in table:
            return key, table[key]
    return None, None


def standard_size(label: str | None) -> tuple[str, float] | None:
    """(side, meters) when ``label`` is something of a standard size. Colour words are fine ("red stop sign");
    other kinds aren't ("garage door", "cabinet door" are not 2.03 m tall)."""
    if not label:
        return None
    words = _words(label)
    key, value = _lookup(STANDARD_SIZES, label)
    if key is None:
        return None
    extra = words[: len(words) - len(key.split())]
    if any(w not in _HARMLESS for w in extra):
        return None
    return value


# Words in front of a standard-size name that don't change its size.
_HARMLESS = {
    "red", "white", "black", "blue", "green", "yellow", "brown", "gray", "grey", "wooden", "wood", "metal",
    "glass", "open", "closed", "front", "back", "main", "left", "right", "that", "this", "the", "old", "new",
}


def typical_size(label: str | None, ask: Callable[[str], tuple[float, float] | None] | None = None
                 ) -> tuple[float, float] | None:
    """(min, max) of the largest side of a typical ``label``, from the table or else ``ask`` (e.g. the LLM)."""
    if not label:
        return None
    _, value = _lookup(TYPICAL_SIZES, label)
    if value is None and ask is not None:
        try:
            value = ask(label)
        except Exception:  # a failed lookup just means no check
            value = None
    return value


def plausibility(label: str | None, dims: tuple[float, float] | None, cut_off: bool,
                 ask: Callable[[str], tuple[float, float] | None] | None = None) -> tuple[str | None, bool]:
    """("big" | "small" | None, sure). The verdict says a measured size is far outside what a ``label`` can be;
    ``sure`` is True when the range came from the table rather than ``ask``.

    Loose on purpose: an object can be partly hidden (looks small), so it takes more than 2x the largest typical
    size, or under 0.4x the smallest, to object. A small LLM's ranges are often wrong (it put a 3 m zorb ball at
    0.1 m), so they need 5x / 0.2x, and callers should only mention them in the fine print.
    """
    if dims is None or not label:
        return None, False
    _, rng = _lookup(TYPICAL_SIZES, label)
    sure = rng is not None
    if rng is None:
        rng = typical_size(label, ask)
    if rng is None:
        return None, False
    lo, hi = rng
    big, small = (2.0, 0.4) if sure else (5.0, 0.2)
    largest = max(dims)
    if largest > big * hi:
        return "big", sure
    if not cut_off and largest < small * lo:  # a cut-off object is meant to look small
        return "small", sure
    return None, False


def scale_factor(label: str | None, dims: tuple[float, float] | None, lo: float = 0.7, hi: float = 1.4
                 ) -> float | None:
    """How much to scale depth so a standard-size object comes out its standard size; None if it isn't one or the
    factor is so far from 1 that the detection is probably something else (a cabinet door called a door)."""
    std = standard_size(label)
    if std is None or dims is None:
        return None
    side, meters = std
    measured = {"width": dims[0], "height": dims[1], "max": max(dims)}[side]
    if measured <= 0:
        return None
    factor = meters / measured
    return factor if lo <= factor <= hi else None
