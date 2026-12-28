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


def test_intents_in_order_of_mention():
    assert p.measurement_intents("How tall is that tree?") == ["height"]
    assert p.measurement_intents("how far away is the door and how wide is it") == ["distance", "width"]
    assert p.measurement_intents("how long is the couch") == ["length"]
    assert p.measurement_intents("how big is the mug") == ["size"]
    assert p.measurement_intents("what's that?") == []
    assert p.measurement_intents("Estimate distance and size of what is in the center of my view.") == [
        "distance", "size"]


def test_height_question_leads_with_height():
    out = p.build_answer(distance_m=5.0, target_kind="detection", label="person", dimensions_m=(0.5, 1.75),
                         prompt="how tall is the guy in the blue shirt")
    assert out.answer == "The person is about 5.5 feet tall. It's about 16 feet away."
    assert out.spoken_answer == "The person is about five and a half feet tall. It's about sixteen feet away."


def test_other_dimension_questions_lead_with_that_dimension():
    dims = (0.9, 2.0)
    wide = p.build_answer(distance_m=3.0, target_kind="detection", label="door", dimensions_m=dims,
                          prompt="How wide is the door?")
    assert wide.answer.startswith("The door is about 3 feet wide.")
    long = p.build_answer(distance_m=3.0, target_kind="detection", label="door", dimensions_m=dims,
                          prompt="how long is it", )
    assert long.answer.startswith("The door is about 6.5 feet long.")
    big = p.build_answer(distance_m=1.0, target_kind="detection", label="mug", dimensions_m=(0.35, 0.23),
                         prompt="how big is the mug")
    assert big.answer == "The mug is roughly 14 by 9 inches. It's about 3.5 feet away."
    metric = p.build_answer(distance_m=2.0, target_kind="center_object", dimensions_m=(0.4, 0.8),
                            prompt="how high is that in centimeters")
    assert metric.answer.startswith("The object in the center of your view is about 80 centimeters tall.")
    assert metric.spoken_answer.startswith("That's about eighty centimeters tall.")


def test_distance_first_when_asked_first():
    out = p.build_answer(distance_m=5.0, target_kind="detection", label="tree", dimensions_m=(2.0, 6.0),
                         prompt="how far is the tree and how tall is it")
    assert out.answer == "The tree is about 16 feet away. It's about 19.5 feet tall."


def test_height_question_without_an_object():
    out = p.build_answer(distance_m=2.0, target_kind="center", prompt="how tall is the giraffe", not_found="giraffe")
    assert out.answer.startswith("I couldn't find a giraffe. I can't measure its height")
    plain = p.build_answer(distance_m=2.0, target_kind="center", prompt="how tall is that")
    assert plain.answer.startswith("I couldn't make out a single object to measure its height.")


def test_cut_off_object_is_flagged():
    r = p.build_answer(distance_m=3.0, target_kind="detection", label="fridge", dimensions_m=(0.5, 1.1),
                       prompt="how tall is the fridge", cut_off=True)
    assert r.answer.startswith("The fridge is about 3.5 feet tall.")
    assert "runs off the edge of the photo" in r.answer
    plain = p.build_answer(distance_m=3.0, target_kind="detection", label="fridge", dimensions_m=(0.5, 1.1),
                           prompt="how tall is the fridge")
    assert "edge" not in plain.answer


def test_measured_depth_is_written_but_not_spoken():
    out = p.build_answer(distance_m=2.0, target_kind="detection", label="chair", dimensions_m=(0.52, 0.93),
                         depth_m=0.48, prompt="How big is the chair?")
    assert out.answer == ("The chair is roughly 1.5 by 3 by 1.5 feet (width by height by depth). "
                          "It's about 6.5 feet away.")
    assert out.spoken_answer == ("The chair is roughly one and a half by three feet. "
                                 "It's about six and a half feet away.")
    metric = p.build_answer(distance_m=1.0, target_kind="detection", label="pillow", dimensions_m=(0.37, 0.12),
                            depth_m=0.28, prompt="How big is the pillow? (in meters)")
    assert metric.answer.startswith("The pillow is roughly 37 by 12 by 28 centimeters (width by height by depth).")
    # Distance questions append the size, with depth written there too.
    far = p.build_answer(distance_m=2.0, target_kind="detection", label="chair", dimensions_m=(0.52, 0.93),
                         depth_m=0.48, prompt="How far is the chair?")
    assert far.answer.endswith("It's roughly 1.5 by 3 by 1.5 feet (width by height by depth).")
    # Single dimensions don't mention depth.
    tall = p.build_answer(distance_m=2.0, target_kind="detection", label="chair", dimensions_m=(0.52, 0.93),
                          depth_m=0.48, prompt="How tall is the chair?")
    assert "depth" not in tall.answer


def test_no_depth_keeps_the_answer_unchanged():
    kw = dict(distance_m=2.0, target_kind="detection", label="chair", dimensions_m=(0.52, 0.93),
              prompt="How big is the chair?")
    assert p.build_answer(**kw) == p.build_answer(**kw, depth_m=None)
    assert p.build_answer(**kw).answer == "The chair is roughly 1.5 by 3 feet. It's about 6.5 feet away."
