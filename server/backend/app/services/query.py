"""Pull the object phrase out of a spoken question: "how far is the red chair?" -> "red chair"."""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

# Words that carry the question, not the object. Anything left over is treated as the object phrase.
_FILLER = set(
    """
    how far away big large small tall wide long high deep close near nearby much many size sized dimension
    dimensions distance distances estimate estimated measure measurement measurements approximately roughly
    about around exactly what what's whats which where where's is are was be am it it's its that that's this
    these those there there's here the a an my your our me i i'm you we us of from to for and or please can
    could would will tell give show let let's know want need do does check see look looking view center centre
    middle front object thing stuff something item feet foot ft meters meter metres metre m inches inch
    centimeters cm yards yard miles units unit hey nova ok okay just really up straight ahead now
    left leftmost right rightmost top upper bottom lower side
    closer closest nearer nearest farther farthest further furthest bigger biggest smaller smallest taller
    tallest shorter shortest wider widest narrower longer longest larger largest higher highest
    apart gap fit fits each
    """.split()
)

# "both chairs", "all the cups", "the two cats": measure every one found.
_ALL_WORDS = {"both", "all", "each", "every", "two", "three", "four"}

# Words that start a location clause; the object phrase ends before them ("the cup on the table" -> "cup").
_STOP_AT = {"in", "on", "at", "by", "near", "next", "behind", "under", "over", "above", "below", "beside", "across",
            "with", "inside", "outside", "between", "against", "toward", "towards", "into", "onto", "past", "through"}

_DETERMINERS = {"the", "a", "an", "that", "this", "those", "these", "my", "your"}

# Words that separate several objects in one question ("the chair and the table", "the car than the tree").
_SPLIT_RE = re.compile(r"\s*(?:,|\band\b|\bor\b|\bvs\.?|\bversus\b|\bthan\b)\s*", re.IGNORECASE)

_RELATION_RES = (
    ("gap", re.compile(r"\b(between|apart|gap)\b", re.IGNORECASE)),
    ("fit", re.compile(r"\bfits?\b", re.IGNORECASE)),
    ("compare_distance", re.compile(
        r"\b(closer|closest|nearer|nearest|farther|farthest|further|furthest)\b|\bwhich\b.*\b(close|far|near)\b",
        re.IGNORECASE)),
    ("compare_size", re.compile(
        r"\b(bigger|biggest|smaller|smallest|taller|tallest|shorter|shortest|wider|widest|narrower|longer|longest"
        r"|larger|largest)\b|\bwhich\b.*\b(big|tall|wide|long|large|small)\b", re.IGNORECASE)),
)


def extract_target(prompt: str | None) -> str | None:
    """Return the object phrase the user asked about, or None for "that"/"this"/no object."""
    if not prompt:
        return None
    words = _WORD_RE.findall(prompt.lower())
    kept: list[str] = []
    for i, w in enumerate(words):
        # A location word only ends the phrase once we have an object ("how far is the cup on the table").
        if w in _STOP_AT and kept:
            break
        if w in _FILLER or w in _STOP_AT or w in _ALL_WORDS:
            # "the" etc. between object words ("bottle of the wine") is dropped; that's fine for detection.
            continue
        if w in _DETERMINERS:
            continue
        kept.append(w)
    phrase = " ".join(kept).strip()
    return phrase or None


_SIDES = {"left": "left", "leftmost": "left", "right": "right", "rightmost": "right",
          "top": "top", "upper": "top", "bottom": "bottom", "lower": "bottom"}


def extract_side(prompt: str | None) -> str | None:
    """'the cat on the left' -> 'left'. Returns left/right/top/bottom or None."""
    for w in _WORD_RE.findall((prompt or "").lower()):
        if w in _SIDES:
            return _SIDES[w]
    return None


def extract_objects(prompt: str | None):
    """Every object named, in order: "is the car closer than the tree" -> [car, tree]."""
    from app.models.base import ObjectQuery

    objects: list[ObjectQuery] = []
    for part in _SPLIT_RE.split(prompt or ""):
        name = extract_target(part)
        if name and all(o.name != name or o.side != extract_side(part) for o in objects):
            every = bool(set(_WORD_RE.findall(part.lower())) & _ALL_WORDS)
            objects.append(ObjectQuery(name, extract_side(part), all=every))
    return objects


def extract_relation(prompt: str | None) -> str | None:
    for name, pattern in _RELATION_RES:
        if pattern.search(prompt or ""):
            return name
    return None


class RuleQueryParser:
    """Word-rule parser: no model, used by default and as the fallback for the LLM parser."""

    name = "rules"
    model_id = "rules"

    def parse(self, prompt: str):
        from app.models.base import ParsedQuery
        from app.services.phrasing import measurement_intents, wants_metric

        objects = extract_objects(prompt)
        if not objects:
            return ParsedQuery(None, extract_side(prompt), measures=tuple(measurement_intents(prompt)))
        return ParsedQuery(
            None,
            objects=tuple(objects),
            measures=tuple(measurement_intents(prompt)),
            relation=extract_relation(prompt),
            units="metric" if wants_metric(prompt) else None,
        )
