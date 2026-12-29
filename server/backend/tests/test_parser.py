import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.base import ParsedQuery
from app.models.parser_llm import parse_reply
from app.models.registry import DETECTORS, PARSERS
from tests.conftest import make_image_bytes
from tests.test_api import BoxDetector


@pytest.mark.parametrize(
    "reply, expected",
    [
        ('{"object": "red chair", "side": null}', ParsedQuery("red chair", None)),
        ('Sure! {"object": "The Cat", "side": "LEFT"} hope that helps', ParsedQuery("cat", "left")),
        ('{"object": null, "side": null}', ParsedQuery(None, None)),
        ('{"object": "that", "side": "sideways"}', ParsedQuery(None, None)),
        ('{"object": "furry thing on the couch", "side": null}', ParsedQuery("furry thing", None)),
    ],
)
def test_parse_reply_valid(reply, expected):
    assert parse_reply(reply) == expected


@pytest.mark.parametrize(
    "reply",
    ["no json here", '{"object": 5}', '{"object": "a very long phrase that is clearly not an object name"}',
     '{"object": "chair; DROP TABLE"}', "{not json}"],
)
def test_parse_reply_rejects_garbage(reply):
    assert parse_reply(reply) is None


class FakeLlm:
    name = "llm"
    model_id = "fake-llm"

    def __init__(self, result=None, fail=False):
        self.result, self.fail, self.prompts = result, fail, []

    def parse(self, prompt):
        self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError("boom")
        return self.result


def _client(parser):
    det = BoxDetector()
    DETECTORS["boxdet"] = lambda s: det
    PARSERS["fakellm"] = lambda s: parser
    s = Settings(_env_file=None, depth_backend="mock", detectors="boxdet", query_parser="fakellm")
    return TestClient(create_app(s)), det


def _ask(c, prompt):
    r = c.post("/analyze", files={"image": ("a.jpg", make_image_bytes(), "image/jpeg")}, data={"prompt": prompt})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture(autouse=True)
def _cleanup():
    yield
    DETECTORS.pop("boxdet", None)
    PARSERS.pop("fakellm", None)


def test_llm_parser_result_is_used():
    llm = FakeLlm(ParsedQuery("cat", None))
    client, det = _client(llm)
    with client as c:
        body = _ask(c, "how far is the furry thing on the couch")  # rules would get this wrong
        assert llm.prompts == ["how far is the furry thing on the couch"]
        assert det.queries == ["cat"]
        assert body["answer"].startswith("The cat")


@pytest.mark.parametrize("llm", [FakeLlm(None), FakeLlm(fail=True)])
def test_llm_parser_failure_falls_back_to_rules(llm):
    client, det = _client(llm)
    with client as c:
        body = _ask(c, "How far is the cat?")
        assert det.queries == ["cat"]
        assert body["answer"].startswith("The cat")
