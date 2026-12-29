"""Several objects per question, other names, standard-size scaling, size sanity checks and the parsed intents."""

import contextlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.base import Detection, ObjectQuery, ParsedQuery
from app.models.parser_llm import parse_reply, parse_size_reply
from app.models.registry import DETECTORS, PARSERS
from app.services import geometry, sizes
from app.services import phrasing as p
from app.services.query import RuleQueryParser, extract_objects, extract_relation
from tests.conftest import make_image_bytes, short_side_fov

# 640x480 test photo at 90 deg -> focal 320 px; mock depth is a flat wall 2 m away, so 160 px = 1 m.
BOXES = {
    "cat": (240, 180, 400, 300),  # in the middle
    "dog": (20, 200, 100, 280),  # near the left edge (farther in a straight line)
    "sofa": (300, 150, 500, 300),
    "door": (248, 96, 392, 384),  # 0.9 x 1.8 m: a door measured 1.8 m tall -> depth scaled by 2.03/1.8
    "mug": (160, 120, 480, 360),  # 2 x 1.5 m: no mug is that big
    "zorb": (160, 120, 480, 360),  # not in the size table
}


class NamedBoxDetector:
    """Finds the boxes above by name; 'cat' also finds a second, small cat at the far left."""

    name = "namedbox"
    model_id = "named-box"

    def __init__(self):
        self.queries = []

    def detect(self, image, query):
        self.queries.append(query)
        out = [Detection(query, 0.8, BOXES[k]) for k in BOXES if k in query]
        if "cat" in query:
            out.append(Detection(query, 0.6, (5, 200, 60, 260)))
        return out


class FixedParser:
    name = "fixed"
    model_id = "fixed-parser"

    def __init__(self, result):
        self.result = result

    def parse(self, prompt):
        return self.result

    def typical_size(self, label):
        return None


@contextlib.contextmanager
def client(parser=None, **settings):
    det = NamedBoxDetector()
    DETECTORS["namedbox"] = lambda s: det
    if parser is not None:
        PARSERS["fixed"] = lambda s: parser
    try:
        s = Settings(_env_file=None, depth_backend="mock", mock_distance_m=2.0, default_hfov_deg=short_side_fov(90.0),
                     detectors="namedbox", query_parser="fixed" if parser else "rules", **settings)
        with TestClient(create_app(s)) as c:
            c.detector = det
            yield c
    finally:
        DETECTORS.pop("namedbox", None)
        PARSERS.pop("fixed", None)


def ask(c, prompt):
    r = c.post("/analyze", files={"image": ("a.jpg", make_image_bytes(), "image/jpeg")}, data={"prompt": prompt})
    assert r.status_code == 200, r.text
    return r.json()


# --------------------------------------------------------------------------- parsing


def test_llm_reply_with_several_objects_and_a_relation():
    reply = ('{"objects":[{"name":"The Couch","alternates":["sofa","couch","bad;name"]},{"name":"coffee table"}],'
             '"measure":["distance","nonsense"],"relation":"gap","units":"metric"}')
    q = parse_reply(reply)
    assert q.objects == (ObjectQuery("couch", None, ("sofa",)), ObjectQuery("coffee table"))
    assert (q.target, q.measures, q.relation, q.units) == ("couch", ("distance",), "gap", "metric")


def test_llm_reply_all_and_elevation():
    q = parse_reply('{"objects":[{"name":"plants","all":true}],"measure":["elevation"],"relation":"teleport"}')
    assert q.objects == (ObjectQuery("plants", all=True),) and q.measures == ("elevation",) and q.relation is None


def test_llm_reply_nothing_named_keeps_the_measure():
    q = parse_reply('{"measure":["size"]}')
    assert q == ParsedQuery(None, None, measures=("size",))


def test_size_reply():
    assert parse_size_reply('{"min_m": 0.5, "max_m": 1.2}') == (0.5, 1.2)
    assert parse_size_reply('{"min_m": 2, "max_m": 1}') is None
    assert parse_size_reply("about a meter") is None


@pytest.mark.parametrize(
    "prompt, names",
    [
        ("is the car closer than the tree", ["car", "tree"]),
        ("how far apart are the couch and the coffee table", ["couch", "coffee table"]),
        ("how tall and wide is the door", ["door"]),
        ("how far is the cup on the table", ["cup"]),
        ("can I fit my couch through that doorway", ["couch"]),
    ],
)
def test_rules_find_every_object(prompt, names):
    assert [o.name for o in extract_objects(prompt)] == names


def test_rules_relation_and_all():
    assert extract_relation("is the car closer than the tree") == "compare_distance"
    assert extract_relation("which box is bigger") == "compare_size"
    assert extract_relation("distance between the chair and the table") == "gap"
    assert extract_relation("will it fit") == "fit"
    assert extract_relation("how far is the chair") is None
    q = RuleQueryParser().parse("how far away are both chairs in meters")
    assert q.objects == (ObjectQuery("chairs", all=True),) and q.units == "metric" and q.measures == ("distance",)


# --------------------------------------------------------------------------- several objects


def test_two_named_objects_are_both_measured():
    with client() as c:
        body = ask(c, "how far are the cat and the dog")
    assert [o["label"] for o in body["objects"]] == ["cat", "dog"]
    assert body["answer"].startswith("The cat is about 6.5 feet away. The dog is about")
    assert body["distance_meters"] == body["objects"][0]["distance_meters"]
    assert body["bbox"] == body["objects"][0]["bbox"] == list(BOXES["cat"])


def test_which_is_closer():
    with client() as c:
        body = ask(c, "is the dog closer than the cat")
    assert body["relation"] == "compare_distance"
    assert body["answer"].startswith("The cat is closer: about 6.5 feet away, versus")


def test_both_of_one_kind_are_named_by_position():
    with client() as c:
        body = ask(c, "how far are both cats")
    assert [o["label"] for o in body["objects"]] == ["cat on the left", "cat on the right"]
    assert "The cat on the left is about" in body["answer"]


def test_which_one_implies_all_of_them():
    with client(FixedParser(ParsedQuery(None, objects=(ObjectQuery("cat"),), relation="compare_distance"))) as c:
        body = ask(c, "which cat is closer")
    assert len(body["objects"]) == 2 and body["answer"].startswith("The cat on the right is closer")


def test_gap_between_two_objects():
    with client() as c:
        body = ask(c, "how far apart are the cat and the dog")
    # cat center (320, 240) and dog center (60, 240), both on rays to a wall 2 m away: about 1.6 m apart
    assert body["gap_meters"] == pytest.approx(1.62, abs=0.05)
    assert "The cat and the dog are about 5.5 feet apart." in body["answer"]


def test_missing_one_of_two():
    with client() as c:
        body = ask(c, "how far are the cat and the giraffe")
    assert body["answer"].startswith("I couldn't find a giraffe. The cat is about 6.5 feet away.")


def test_missing_all_falls_back_to_center():
    with client() as c:
        body = ask(c, "how far are the giraffe and the zebra")
    assert body["measured"] == "center"
    assert body["answer"].startswith("I couldn't find a giraffe or a zebra. The center of your view")


def test_other_name_is_tried_when_the_first_finds_nothing():
    parsed = ParsedQuery(None, objects=(ObjectQuery("couch", alternates=("sofa",)),), measures=("distance",))
    with client(FixedParser(parsed)) as c:
        body = ask(c, "how far is the couch")
        assert c.detector.queries == ["couch", "sofa"]
    assert body["measured"] == "detection" and body["answer"].startswith("The couch is about")


def test_parsed_intent_overrides_the_prompt_words():
    # "short" would read as a height question; the parser knows it's filler.
    parsed = ParsedQuery(None, objects=(ObjectQuery("cat"),), measures=("distance",), units="metric")
    with client(FixedParser(parsed)) as c:
        body = ask(c, "how far is the cat in meters, short answer")
    assert body["answer"].startswith("The cat is about 2 meters away.")


def test_elevation_without_a_floor_says_so():
    parsed = ParsedQuery(None, objects=(ObjectQuery("cat"),), measures=("elevation",))
    with client(FixedParser(parsed)) as c:
        body = ask(c, "how high off the floor is the cat")
    assert body["answer"].startswith("I couldn't see the floor")


# --------------------------------------------------------------------------- sizes


def test_standard_size_object_scales_the_whole_photo():
    with client(reference_scaling=False) as c:
        plain = ask(c, "how far are the door and the cat")
    with client() as c:
        body = ask(c, "how far are the door and the cat")
    assert body["depth_scale"] == pytest.approx(2.03 / 1.8, abs=0.005)
    door, cat = body["objects"]
    assert door["estimated_dimensions_meters"]["height"] == 2.03
    assert cat["distance_meters"] == pytest.approx(plain["objects"][1]["distance_meters"] * 2.03 / 1.8, abs=0.02)
    assert "standard size of the door" in body["answer"] and "Depth scaled by 1.13" in body["confidence_note"]


def test_scaling_can_be_turned_off():
    with client(reference_scaling=False) as c:
        body = ask(c, "how tall is the door")
    assert body["depth_scale"] is None and body["estimated_dimensions_meters"]["height"] == 1.8


def test_impossible_size_is_flagged():
    with client() as c:
        body = ask(c, "how big is the mug")
    assert "seems too big for a mug" in body["answer"]
    assert "too big" in body["confidence_note"]


def test_standard_and_typical_sizes():
    assert sizes.standard_size("red stop sign") == ("width", 0.76)
    assert sizes.standard_size("garage door") is None  # not a 2.03 m door
    assert sizes.scale_factor("door", (0.9, 2.0)) == pytest.approx(1.015)
    assert sizes.scale_factor("door", (0.4, 0.7)) is None  # a cabinet door, not a reference
    assert sizes.typical_size("coffee mug") == (0.07, 0.15)
    assert sizes.typical_size("zorb", ask=lambda label: (1.0, 3.0)) == (1.0, 3.0)
    assert sizes.plausibility("cat", (3.0, 2.5), False) == ("big", True)
    assert sizes.plausibility("cat", (0.05, 0.05), False) == ("small", True)
    assert sizes.plausibility("cat", (0.05, 0.05), True) == (None, False)  # cut off: meant to look small
    assert sizes.plausibility("cat", (0.5, 0.3), False) == (None, False)
    # A range from the LLM needs a much bigger miss, and isn't "sure".
    llm = lambda label: (0.05, 0.1)  # noqa: E731  (what Qwen 1.5B said for a 3 m zorb ball)
    assert sizes.plausibility("zorb ball", (0.4, 0.4), False, llm) == (None, False)
    assert sizes.plausibility("zorb ball", (3.0, 3.0), False, llm) == ("big", False)


def test_llm_size_doubt_stays_in_the_fine_print():
    class Doubtful(FixedParser):
        def typical_size(self, label):
            return (0.05, 0.1)

    with client(Doubtful(ParsedQuery(None, objects=(ObjectQuery("zorb"),), measures=("size",)))) as c:
        body = ask(c, "how big is the zorb")  # 2 x 1.5 m, 20x the LLM's range
    assert "seems" not in body["answer"]
    assert "too big" in body["confidence_note"] and "language model" in body["confidence_note"]


def test_made_up_relation_and_location_objects_are_dropped():
    parsed = ParsedQuery(None, objects=(ObjectQuery("cat"), ObjectQuery("dog")), measures=("distance",),
                         relation="compare_distance")
    with client(FixedParser(parsed)) as c:
        body = ask(c, "what's the distance to the cat across the dog")
    assert body["relation"] is None
    assert [o["label"] for o in body["objects"]] == ["cat"]


# --------------------------------------------------------------------------- phrasing and geometry


def test_fit_answers():
    box, door = p.Item("box", 2.0, (0.6, 0.5)), p.Item("doorway", 3.0, (0.9, 2.0))
    out = p.build_multi_answer([box, door], relation="fit", intents=["size"], metric=False)
    assert out.answer.startswith("Probably yes: the box is about")
    couch = p.Item("couch", 2.0, (2.1, 0.95), depth_m=0.95)
    out = p.build_multi_answer([couch, p.Item("doorway", 3.0, (0.8, 2.0))], relation="fit", intents=[], metric=True)
    assert out.answer.startswith("Probably not")


def test_compare_size():
    a, b = p.Item("couch", 2.0, (2.0, 0.9)), p.Item("chair", 2.0, (0.6, 1.1))
    assert p.build_multi_answer([b, a], relation="compare_size", intents=["size"], metric=False).answer.startswith(
        "The couch is bigger")
    assert p.build_multi_answer([a, b], relation="compare_size", intents=["height"], metric=False).answer.startswith(
        "The chair is taller")


def test_gap_and_elevation_geometry():
    a = np.array([[0.0, 0, 2], [0.1, 0, 2]])
    b = np.array([[0.6, 0, 2], [0.9, 0, 2]])
    assert geometry.gap_between(a, b) == pytest.approx(0.5, abs=0.01)
    floor = (np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.5, 2.0]))  # 1.5 m below the camera (y points down)
    shelf = np.array([[0.0, 0.5, 2.0], [0.0, 0.2, 2.0]])
    assert geometry.elevation(shelf, floor) == pytest.approx(1.0, abs=0.01)


def test_relation_filed_under_measure_is_recovered():
    q = parse_reply('{"objects":[{"name":"remote"},{"name":"cat","side":"left"}],"measure":["gap"]}')
    assert q.relation == "gap" and q.measures == ()


def test_units_the_question_never_said_are_ignored():
    parsed = ParsedQuery(None, objects=(ObjectQuery("cat"),), measures=("distance",), units="metric")
    with client(FixedParser(parsed)) as c:
        assert ask(c, "how far is the cat")["answer"].startswith("The cat is about 6.5 feet away.")
        assert ask(c, "how far is the cat in meters")["answer"].startswith("The cat is about 2 meters away.")


def test_objects_not_in_the_question_are_dropped():
    parsed = ParsedQuery(None, objects=(ObjectQuery("cat"), ObjectQuery("device"), ObjectQuery("control panel")),
                         measures=("distance",))
    with client(FixedParser(parsed)) as c:
        body = ask(c, "How far is the cat?")
    assert body["answer"].startswith("The cat is about") and "couldn't find" not in body["answer"]


def test_asked_says_what_the_answer_leads_with():
    with client() as c:
        assert ask(c, "how tall are both cats")["asked"] == ["height"]
        assert ask(c, "how far is the cat and how wide is it")["asked"] == ["distance", "width"]
        assert ask(c, "what's that")["asked"] == ["distance"]
