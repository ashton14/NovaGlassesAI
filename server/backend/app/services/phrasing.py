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
_DIMENSION_NOUN = {"height": "height", "width": "width", "length": "length", "size": "size",
                   "elevation": "height off the floor"}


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


def _elevation_sentence(label: str | None, elevation_m: float | None, metric: bool) -> tuple[str, str]:
    name = f"the {label}" if label else "it"
    if elevation_m is None:
        msg = f"I couldn't see the floor, so I can't tell how high {name} is off it."
        return msg, msg
    if elevation_m < 0.05:
        msg = f"{name[0].upper()}{name[1:]} looks like it's sitting on the floor."
        return msg, msg
    q = format_length(elevation_m, metric)
    lead = f"The {label} is" if label else "It's"
    return f"{lead} about {q.text} off the floor.", f"{lead} about {q.spoken} off the floor."


def build_answer(
    *,
    distance_m: float | None,
    target_kind: str,  # "center" | "center_object" | "roi" | "detection"
    label: str | None = None,
    dimensions_m: tuple[float, float] | None = None,
    depth_m: float | None = None,
    prompt: str = "",
    mixed_depth: bool = False,
    not_found: str | list[str] | None = None,
    cut_off: bool = False,
    intents: list[str] | None = None,  # from the question parser; default: read from the prompt's words
    metric: bool | None = None,  # default: metric if the prompt names a metric unit
    elevation_m: float | None = None,
    implausible: str | None = None,  # "big" | "small": the size is far off what a `label` can be
    scaled_to: str | None = None,  # label of the standard-size object the depth was scaled to
    add_size: bool = True,  # after a distance answer, add the size even if it wasn't asked
) -> Phrasing:
    intents = list(intents) if intents else measurement_intents(prompt)
    primary = intents[0] if intents else "distance"
    if isinstance(not_found, (list, tuple)):
        missing = f"I couldn't find {' or '.join(_with_article(m) for m in not_found)}." if not_found else ""
    else:
        missing = f"I couldn't find {_with_article(not_found)}." if not_found else ""
    if distance_m is None:
        what = "distance" if primary == "distance" else "measurement"
        msg = (missing + " " if missing else "") + f"I couldn't get a reliable {what} there."
        return Phrasing(msg, msg)

    metric = wants_metric(prompt) if metric is None else metric
    d = format_distance(distance_m, metric)
    named = label if target_kind == "detection" else None

    if primary == "elevation":
        text, spoken = _elevation_sentence(named, elevation_m, metric)
        if dimensions_m is not None:
            for extra in intents[1:]:
                if extra not in ("distance", "elevation"):
                    et, es = _dimension_sentence(extra, dimensions_m, metric, depth_m)
                    text += f" It's {et}."
                    spoken += f" It's {es}."
        text += f" It's about {d.text} away."
        spoken += f" It's about {d.spoken} away."
    elif primary != "distance" and dimensions_m is not None:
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
            if extra == "elevation":
                et, es = _elevation_sentence(None, elevation_m, metric)
                text += f" {et}"
                spoken += f" {es}"
            elif extra not in ("distance", primary):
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
            for intent in asked or (["size"] if add_size else []):
                if intent == "elevation":
                    dt, ds = _elevation_sentence(None, elevation_m, metric)
                    text += f" {dt}"
                    spoken += f" {ds}"
                    continue
                dt, ds = _dimension_sentence(intent, dimensions_m, metric, depth_m)
                text += f" It's {dt}."
                spoken += f" It's {ds}."

    return _caveats(Phrasing(text, spoken), cut_off and dimensions_m is not None, mixed_depth,
                    implausible if dimensions_m is not None else None, named, scaled_to)


def _caveats(p: Phrasing, cut_off: bool, mixed: bool, implausible: str | None, label: str | None,
             scaled_to: str | None) -> Phrasing:
    text, spoken = p.answer, p.spoken_answer
    if cut_off:
        text += " It runs off the edge of the photo, so it's probably bigger than that."
        spoken += " It runs off the edge of the photo, so it's probably bigger."
    if implausible and label:
        word = "big" if implausible == "big" else "small"
        text += f" That seems too {word} for {_with_article(label)}, so the depth estimate may be off."
        spoken += f" That seems {word} for {_with_article(label)}, so it may be off."
    elif mixed:
        text += " Depth varies a lot there, so treat this as rough."
        spoken += " That's a rough guess."
    if scaled_to:
        text += f" (Scaled using the standard size of the {scaled_to}.)"
    return Phrasing(text, spoken)


# --------------------------------------------------------------------------- several objects


@dataclass(frozen=True)
class Item:
    """One measured object, for the multi-object answers."""

    label: str
    distance_m: float | None
    dimensions_m: tuple[float, float] | None = None
    depth_m: float | None = None
    elevation_m: float | None = None
    cut_off: bool = False
    mixed: bool = False
    implausible: str | None = None


_SIZE_SIDE = {"height": 1, "width": 0}
_SAME = 0.1  # within 10% counts as "about the same"


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _size_key(item: Item, dimension: str) -> float:
    w, h = item.dimensions_m
    if dimension in _SIZE_SIDE:
        return (w, h)[_SIZE_SIDE[dimension]]
    if dimension == "length":
        return max(w, h, item.depth_m or 0.0)
    return w * h  # overall size: the visible area


def _compare_distance(items: list[Item], metric: bool) -> Phrasing | None:
    have = sorted((i for i in items if i.distance_m is not None), key=lambda i: i.distance_m)
    if len(have) < 2:
        return None
    near, far = have[0], have[-1]
    dn, df = format_distance(near.distance_m, metric), format_distance(far.distance_m, metric)
    if far.distance_m - near.distance_m <= _SAME * far.distance_m:
        text = (f"They're about the same distance: the {near.label} is about {dn.text} away and the {far.label} "
                f"about {df.text}.")
        spoken = (f"They're about the same distance: the {near.label} is about {dn.spoken} away and the "
                  f"{far.label} about {df.spoken}.")
    else:
        text = f"The {near.label} is closer: about {dn.text} away, versus {df.text} for the {far.label}."
        spoken = f"The {near.label} is closer: about {dn.spoken} away, versus {df.spoken} for the {far.label}."
    middle = have[1:-1]
    for i in middle:
        d = format_distance(i.distance_m, metric)
        text += f" The {i.label} is about {d.text} away."
        spoken += f" The {i.label} is about {d.spoken} away."
    return Phrasing(text, spoken)


def _compare_size(items: list[Item], dimension: str, metric: bool) -> Phrasing | None:
    have = sorted((i for i in items if i.dimensions_m is not None), key=lambda i: -_size_key(i, dimension))
    if len(have) < 2:
        return None
    big, small = have[0], have[-1]
    word = {"height": "taller", "width": "wider", "length": "longer"}.get(dimension, "bigger")

    def describe(item: Item) -> tuple[str, str]:
        if dimension in ("height", "width", "length"):
            return _dimension_sentence(dimension, item.dimensions_m, metric, item.depth_m)
        q = format_dimensions(*item.dimensions_m, metric=metric)
        return f"roughly {q.text}", f"roughly {q.spoken}"

    bt, bs = describe(big)
    st, ss = describe(small)
    kb, ks = _size_key(big, dimension), _size_key(small, dimension)
    if kb - ks <= _SAME * kb:
        lead = f"They're about the same {'size' if word == 'bigger' else _DIMENSION_NOUN[dimension]}: "
        text = lead + f"the {big.label} is {bt} and the {small.label} {st}."
        spoken = lead + f"the {big.label} is {bs} and the {small.label} {ss}."
    else:
        text = f"The {big.label} is {word}: {bt}, versus {st} for the {small.label}."
        spoken = f"The {big.label} is {word}: {bs}, versus {ss} for the {small.label}."
    return Phrasing(text, spoken)


def _gap(items: list[Item], gap_m: float | None, metric: bool) -> Phrasing | None:
    if gap_m is None or len(items) < 2:
        return None
    a, b = items[0].label, items[1].label
    if gap_m < 0.05:
        msg = f"The {a} and the {b} look like they're touching."
        return Phrasing(msg, msg)
    q = format_length(gap_m, metric)
    return Phrasing(f"The {a} and the {b} are about {q.text} apart.", f"The {a} and the {b} are about {q.spoken} apart.")


def _fit(items: list[Item], metric: bool) -> Phrasing | None:
    """Does the first object fit through/in the second? Compares the thing's two smallest sides with the
    opening's width and height, so a long thing can go through lengthwise."""
    if len(items) < 2 or items[0].dimensions_m is None or items[1].dimensions_m is None:
        return None
    thing, opening = items[0], items[1]
    sides = sorted([*thing.dimensions_m] + ([thing.depth_m] if thing.depth_m else []))[:2]
    room = sorted(opening.dimensions_m)
    ratios = [s / r for s, r in zip(sides, room)]
    if max(ratios) <= 0.9:
        verdict = "Probably yes"
    elif max(ratios) > 1.05:
        verdict = "Probably not"
    else:
        verdict = "It's close"
    qt = format_dimensions(*sides, metric=metric)
    qo = format_dimensions(*opening.dimensions_m, metric=metric)
    text = (f"{verdict}: the {thing.label} is about {qt.text} at its narrowest, and the {opening.label} is about "
            f"{qo.text}.")
    spoken = (f"{verdict}: the {thing.label} is about {qt.spoken} at its narrowest, and the {opening.label} "
              f"about {qo.spoken}.")
    return Phrasing(text, spoken)


def build_multi_answer(
    items: list[Item],
    *,
    relation: str | None,
    intents: list[str],
    metric: bool,
    missing: list[str] = (),
    gap_m: float | None = None,
    scaled_to: str | None = None,
) -> Phrasing:
    """Answer about several objects: a comparison when one was asked for, else each object in turn."""
    dimension = next((i for i in intents if i in ("height", "width", "length", "size")), "size")
    answer = None
    if relation == "compare_distance":
        answer = _compare_distance(items, metric)
    elif relation == "compare_size":
        answer = _compare_size(items, dimension, metric)
    elif relation == "gap":
        answer = _gap(items, gap_m, metric)
    elif relation == "fit":
        answer = _fit(items, metric)

    if answer is None:  # no relation, or not enough measured to answer it: describe each object
        texts, spokens = [], []
        for i in items:
            one = build_answer(
                distance_m=i.distance_m, target_kind="detection", label=i.label, dimensions_m=i.dimensions_m,
                depth_m=i.depth_m, intents=intents, metric=metric, elevation_m=i.elevation_m,
                mixed_depth=i.mixed, cut_off=i.cut_off, implausible=i.implausible, add_size=False,
            )
            texts.append(one.answer)
            spokens.append(one.spoken_answer)
        answer = Phrasing(" ".join(texts), " ".join(spokens))
    else:
        for i in items:  # caveats still matter in a comparison
            if i.implausible and i.dimensions_m is not None:
                answer = _caveats(answer, False, False, i.implausible, i.label, None)

    if missing:
        names = " or ".join(_with_article(m) for m in missing)
        lead = f"I couldn't find {names}."
        answer = Phrasing(f"{lead} {answer.answer}", f"{lead} {answer.spoken_answer}")
    if scaled_to:
        answer = Phrasing(answer.answer + f" (Scaled using the standard size of the {scaled_to}.)",
                          answer.spoken_answer)
    return answer
