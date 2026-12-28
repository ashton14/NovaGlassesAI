import pytest

from app.services.query import extract_side, extract_target


@pytest.mark.parametrize(
    "prompt, expected",
    [
        ("How far is the red chair?", "red chair"),
        ("how far away is that car from me", "car"),
        ("How big is the coffee mug on the table?", "coffee mug"),
        ("What's the distance to the stop sign across the street?", "stop sign"),
        ("How tall is that tree over there", "tree"),
        ("how wide is the doorway in meters", "doorway"),
        ("Hey Nova, how far is the bus stop?", "bus stop"),
        ("how far is the Ai4 sign", "ai4 sign"),
        ("How far is the cat on the left?", "cat"),
        ("how big is the left cat", "cat"),
        ("How far is that?", None),
        ("How big is this thing", None),
        ("Estimate distance and size of what is in the center of my view.", None),
        ("", None),
        (None, None),
    ],
)
def test_extract_target(prompt, expected):
    assert extract_target(prompt) == expected


@pytest.mark.parametrize(
    "prompt, expected",
    [("the cat on the left", "left"), ("rightmost car", "right"), ("the top shelf", "top"), ("how far is it", None)],
)
def test_extract_side(prompt, expected):
    assert extract_side(prompt) == expected
