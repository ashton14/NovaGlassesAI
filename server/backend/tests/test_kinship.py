from app.models.detector_gdino import GroundingDinoDetector


def _detector(same_kind=None):
    d = GroundingDinoDetector.__new__(GroundingDinoDetector)  # skip model loading
    d.same_kind, d._kin_cache = same_kind, {}
    return d


def test_table_covers_common_kinds_without_llm():
    d = _detector()
    assert d._is_kind("sandal", "shoe")
    assert d._is_kind("brown slipper", "shoe")
    assert d._is_kind("kitten", "cat")
    assert not d._is_kind("giraffe", "cat")
    assert not d._is_kind("dog", "cat")


def test_llm_is_asked_only_when_table_has_no_answer_and_is_cached():
    calls = []

    def llm(q, r):
        calls.append((q, r))
        return q == "espadrille"

    d = _detector(llm)
    assert d._is_kind("sandal", "shoe")  # table, no LLM call
    assert d._is_kind("espadrille", "shoe")
    assert d._is_kind("espadrille", "shoe")  # cached
    assert not d._is_kind("giraffe", "cat")
    assert calls == [("espadrille", "shoe"), ("giraffe", "cat")]


def test_llm_failure_means_not_same_kind():
    def boom(q, r):
        raise RuntimeError("x")

    assert not _detector(boom)._is_kind("giraffe", "cat")
