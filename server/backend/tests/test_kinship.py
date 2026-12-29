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


class _Inputs(dict):
    def to(self, device):
        return self


class _Result(dict):
    """Like newer transformers: reading the deprecated `labels` key warns."""

    def __getitem__(self, key):
        if key == "labels":
            raise AssertionError("read deprecated 'labels' key")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key == "labels":
            raise AssertionError("read deprecated 'labels' key")
        return super().get(key, default)


class _Tensor(list):
    def tolist(self):
        return list(self)


def test_run_reads_text_labels_without_touching_deprecated_labels():
    import contextlib
    import threading
    import types

    from PIL import Image

    d = _detector()
    d.device, d.text_threshold, d._threshold_kw, d._lock = "cpu", 0.25, "threshold", threading.Lock()
    d._torch = types.SimpleNamespace(inference_mode=contextlib.nullcontext)
    d.model = lambda **kw: "outputs"
    result = _Result(boxes=_Tensor([[1, 2, 3, 4], [5, 6, 7, 8]]), scores=_Tensor([0.9, 0.1]),
                     text_labels=[" remote ", "cat"], labels=[0, 1])
    d.processor = type("P", (), {
        "__call__": lambda self, **kw: _Inputs(input_ids=[[0]]),
        "post_process_grounded_object_detection": lambda self, *a, **kw: [result],
    })()
    out = d._run(Image.new("RGB", (8, 8)), [["remote"]], [0.3])
    assert out == [[("remote", 0.9, (1, 2, 3, 4))]]
