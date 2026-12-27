from app.services import phrasing as p


def test_number_words():
    assert p.int_to_words(0) == "zero"
    assert p.int_to_words(42) == "forty-two"
    assert p.int_to_words(115) == "one hundred fifteen"
    assert p.number_to_words(6.5) == "six and a half"
    assert p.number_to_words(1.8) == "one point eight"
    assert p.number_to_words(7.0) == "seven"


def test_contract_example():
    out = p.build_answer(distance_m=1.98, target_kind="center")
    assert out.answer == "About 6.5 feet away in the center of your view."
    assert out.spoken_answer == "About six and a half feet away in the center."


def test_short_distances_use_inches_and_metric_prompt():
    assert p.format_distance(0.5).text == "20 inches"
    assert p.format_distance(1.98, metric=True).spoken == "two meters"
    assert p.format_distance(0.42, metric=True).text == "40 centimeters"
    assert p.wants_metric("how far in meters?")
    assert not p.wants_metric("how far is that?")


def test_far_distance_rounding():
    assert p.format_distance(5.0).text == "16 feet"
    assert p.format_distance(30.0).text == "100 feet"


def test_dimensions_and_detection_phrase():
    out = p.build_answer(distance_m=1.0, target_kind="detection", label="mug", dimensions_m=(0.35, 0.23))
    assert out.answer == "The mug is about 3.5 feet away. It's roughly 14 by 9 inches."
    assert out.spoken_answer.endswith("roughly fourteen by nine inches.")


def test_no_distance():
    out = p.build_answer(distance_m=None, target_kind="center")
    assert "couldn't" in out.answer
