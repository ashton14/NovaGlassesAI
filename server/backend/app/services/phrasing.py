"""Turn measurements into short display text and text-to-speech friendly text."""

from __future__ import annotations

import re
from dataclasses import dataclass

M_TO_FT = 3.28084
M_TO_IN = 39.3701

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()

_METRIC_RE = re.compile(r"\b(meters?|metres?|metric|cm|centimet(?:er|re)s?|mm)\b", re.IGNORECASE)


def int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return f"{_ONES[hundreds]} hundred" + (f" {int_to_words(rest)}" if rest else "")
    thousands, rest = divmod(n, 1000)
    return f"{int_to_words(thousands)} thousand" + (f" {int_to_words(rest)}" if rest else "")


def number_to_words(x: float) -> str:
    """Speak a number with at most one decimal: 6.5 -> 'six and a half', 1.8 -> 'one point eight'."""
    tenths = round(x * 10)
    whole, frac = divmod(tenths, 10)
    if frac == 0:
        return int_to_words(whole)
    if frac == 5:
        return "a half" if whole == 0 else f"{int_to_words(whole)} and a half"
    return f"{int_to_words(whole)} point {_ONES[frac]}"


def wants_metric(prompt: str) -> bool:
    return bool(_METRIC_RE.search(prompt or ""))


def _fmt(v: float) -> str:
    return f"{v:g}"


@dataclass(frozen=True)
class Quantity:
    text: str  # "6.5 feet"
    spoken: str  # "six and a half feet"


def _unit(value: float, singular: str, plural: str) -> str:
    return singular if value == 1 else plural


def format_distance(meters: float, metric: bool = False) -> Quantity:
    if metric:
        if meters < 1.0:
            cm = max(5, round(meters * 100 / 5) * 5)
            return Quantity(f"{cm} centimeters", f"{int_to_words(cm)} centimeters")
        v = round(meters, 1) if meters < 10 else float(round(meters))
        unit = _unit(v, "meter", "meters")
        return Quantity(f"{_fmt(v)} {unit}", f"{number_to_words(v)} {unit}")

    feet = meters * M_TO_FT
    if feet < 3:
        inches = max(1, round(meters * M_TO_IN))
        unit = _unit(inches, "inch", "inches")
        return Quantity(f"{inches} {unit}", f"{int_to_words(inches)} {unit}")
    if feet < 10:
        v = round(feet * 2) / 2
    elif feet < 50:
        v = float(round(feet))
    else:
        v = float(round(feet / 5) * 5)
    unit = _unit(v, "foot", "feet")
    return Quantity(f"{_fmt(v)} {unit}", f"{number_to_words(v)} {unit}")


def format_dimensions(width_m: float, height_m: float, metric: bool = False, depth_m: float | None = None) -> Quantity:
    """'14 by 9 inches', or '14 by 9 by 8 inches' with a depth. Every side shares the unit chosen by the width and
    height (depth doesn't change the unit, so the first two numbers read the same with or without it)."""
    larger = max(width_m, height_m)
    sides = [width_m, height_m] + ([depth_m] if depth_m is not None else [])
    if metric and larger < 1.0:
        vals, unit = [round(s * 100) for s in sides], "centimeters"
    elif metric:
        vals, unit = [round(s, 1) for s in sides], "meters"
    elif larger * M_TO_IN < 24:
        vals, unit = [round(s * M_TO_IN) for s in sides], "inches"
    else:
        vals, unit = [round(s * M_TO_FT * 2) / 2 for s in sides], "feet"
    floor = 0.5 if unit in ("feet", "meters") else 1
    vals = [max(v, floor) for v in vals]
    return Quantity(
        " by ".join(_fmt(v) for v in vals) + f" {unit}",
        " by ".join(number_to_words(v) for v in vals) + f" {unit}",
    )


def _with_article(phrase: str) -> str:
    if phrase.endswith("s") and not phrase.endswith("ss"):
        return f"any {phrase}"
    return f"{'an' if phrase[:1] in 'aeiou' else 'a'} {phrase}"


# What the user wants measured, keyed by the words that ask for it. Order of first mention decides which
# measurement the answer leads with ("how tall is the tree" -> height first, distance second).
_INTENT_WORDS = {
    "height": r"tall|taller|tallest|height|heights|high|higher|short|shorter",
    "width": r"wide|wider|width|widths|narrow|narrower",
    "length": r"long|longer|length|lengths",
    "size": r"big|bigger|biggest|large|larger|small|smaller|tiny|huge|size|sized|sizes|dimensions?|fit",
    "distance": r"far|farther|further|away|distance|distances|close|closer|near|nearer|reach",
}
_INTENT_RE = re.compile(
    "|".join(rf"(?P<{name}>\b(?:{words})\b)" for name, words in _INTENT_WORDS.items()), re.IGNORECASE
)
_DIMENSION_WORD = {"height": "tall", "width": "wide", "length": "long"}
_DIMENSION_NOUN = {"height": "height", "width": "width", "length": "length", "size": "size"}


def measurement_intents(prompt: str) -> list[str]:
    """The measurements asked for, in order of first mention: "how tall is it and how far" -> [height, distance].
    Empty when the prompt names none, which callers treat as a distance question."""
    seen: list[str] = []
    for m in _INTENT_RE.finditer(prompt or ""):
        if m.lastgroup not in seen:
            seen.append(m.lastgroup)
    return seen


def format_length(meters: float, metric: bool = False) -> Quantity:
    """One object dimension, e.g. '5.5 feet' or '14 inches', using the same units as format_dimensions."""
    if metric:
        if meters < 1.0:
            v, unit = max(1, round(meters * 100)), "centimeters"
        else:
            v = round(meters, 1)
            unit = _unit(v, "meter", "meters")
    elif meters * M_TO_IN < 24:
        v = max(1, round(meters * M_TO_IN))
        unit = _unit(v, "inch", "inches")
    else:
        v = max(0.5, round(meters * M_TO_FT * 2) / 2)
        unit = _unit(v, "foot", "feet")
    return Quantity(f"{_fmt(v)} {unit}", f"{number_to_words(v)} {unit}")


@dataclass(frozen=True)
class Phrasing:
    answer: str
    spoken_answer: str


def _dimension_sentence(
    intent: str, dims: tuple[float, float], metric: bool, depth_m: float | None = None
) -> tuple[str, str]:
    """('5.5 feet tall', 'five and a half feet tall') for height/width/length; ('roughly 14 by 9 inches', ...) for size.

    With a measured depth, the written size becomes 'roughly 14 by 9 by 8 inches (width by height by depth)' in the
    same unit; the spoken size stays width by height, since depth is only what's visible and can come out short.
    """
    if intent == "size":
        q = format_dimensions(*dims, metric=metric)
        if depth_m is None:
            return f"roughly {q.text}", f"roughly {q.spoken}"
        t = format_dimensions(*dims, metric=metric, depth_m=depth_m)
        return f"roughly {t.text} (width by height by depth)", f"roughly {q.spoken}"
    meters = {"height": dims[1], "width": dims[0], "length": max(dims)}[intent]
    q = format_length(meters, metric)
    word = _DIMENSION_WORD[intent]
    return f"about {q.text} {word}", f"about {q.spoken} {word}"


def build_answer(
    *,
    distance_m: float | None,
    target_kind: str,  # "center" | "center_object" | "roi" | "detection"
    label: str | None = None,
    dimensions_m: tuple[float, float] | None = None,
    depth_m: float | None = None,
    prompt: str = "",
    mixed_depth: bool = False,
    not_found: str | None = None,
    cut_off: bool = False,
) -> Phrasing:
    intents = measurement_intents(prompt)
    primary = intents[0] if intents else "distance"
    missing = f"I couldn't find {_with_article(not_found)}." if not_found else ""
    if distance_m is None:
        what = "distance" if primary == "distance" else "measurement"
        msg = (missing + " " if missing else "") + f"I couldn't get a reliable {what} there."
        return Phrasing(msg, msg)

    metric = wants_metric(prompt)
    d = format_distance(distance_m, metric)

    if primary != "distance" and dimensions_m is not None:
        # Lead with the measurement they asked for, then add the distance.
        dim_text, dim_spoken = _dimension_sentence(primary, dimensions_m, metric, depth_m)
        if target_kind == "detection" and label:
            text = spoken = f"The {label} is {{}}."
        elif target_kind == "center_object":
            text, spoken = "The object in the center of your view is {}.", "That's {}."
        elif target_kind == "roi":
            text, spoken = "The object in the area you selected is {}.", "That's {}."
        else:
            text = spoken = "It's {}."
        text, spoken = text.format(dim_text), spoken.format(dim_spoken)
        # Any other dimension they asked about too ("how tall and wide").
        for extra in intents[1:]:
            if extra not in ("distance", primary):
                et, es = _dimension_sentence(extra, dimensions_m, metric, depth_m)
                text += f" It's {et}."
                spoken += f" It's {es}."
        text += f" It's about {d.text} away."
        spoken += f" It's about {d.spoken} away."
    elif primary != "distance":
        # They asked for a size but there's no object outline to measure.
        noun = _DIMENSION_NOUN[primary]
        if missing:
            lead = f"{missing} I can't measure its {noun} without seeing it."
        else:
            lead = f"I couldn't make out a single object to measure its {noun}."
        text = f"{lead} The center of your view is about {d.text} away."
        spoken = f"{lead} The center of your view is about {d.spoken} away."
    else:
        if target_kind == "detection" and label:
            text = f"The {label} is about {d.text} away."
            spoken = f"The {label} is about {d.spoken} away."
        elif target_kind == "center_object":
            text = f"The object in the center of your view is about {d.text} away."
            spoken = f"That's about {d.spoken} away."
        elif target_kind == "roi":
            text = f"About {d.text} away in the area you selected."
            spoken = f"About {d.spoken} away in that area."
        elif missing:
            text = f"{missing} The center of your view is about {d.text} away."
            spoken = f"{missing} The center of your view is about {d.spoken} away."
        else:
            text = f"About {d.text} away in the center of your view."
            spoken = f"About {d.spoken} away in the center."

        if dimensions_m is not None:
            # Answer the specific dimension asked about after the distance ("how far and how tall").
            asked = [i for i in intents if i != "distance"]
            for intent in asked or ["size"]:
                dt, ds = _dimension_sentence(intent, dimensions_m, metric, depth_m)
                text += f" It's {dt}."
                spoken += f" It's {ds}."

    if cut_off and dimensions_m is not None:
        text += " It runs off the edge of the photo, so it's probably bigger than that."
        spoken += " It runs off the edge of the photo, so it's probably bigger."
    if mixed_depth:
        text += " Depth varies a lot there, so treat this as rough."
        spoken += " That's a rough guess."
    return Phrasing(text, spoken)
