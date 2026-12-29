"""Small open-weight LLM (default Qwen2.5-1.5B-Instruct) that reads a spoken question: which objects to measure,
what to measure about them, how they relate ("is the car closer than the tree") and which units to answer in.

Runs locally on the server's GPU: no account, API key or per-request fee. It never writes the answer: the numbers
and sentences come from the measurements, so a small model can't garble them.
"""

from __future__ import annotations

import json
import logging
import re
import threading

from app.models.base import MEASURES, RELATIONS, ObjectQuery, ParsedQuery
from app.models.device import resolve_device

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You help a smart-glasses assistant that measures objects in the camera view.
Read the user's question and reply with ONLY a compact JSON object, no other text. Leave out keys that would be
empty, null or false.
{"objects": [{"name": <str>, "side": <"left"|"right"|"top"|"bottom">, "alternates": [<str>], "all": true}],
 "measure": [<"distance"|"height"|"width"|"length"|"size"|"elevation">],
 "relation": <"compare_distance"|"compare_size"|"gap"|"fit">,
 "units": <"metric"|"imperial">}

objects: every physical thing they ask about that the camera should find, in the order they say them.
- name: a short noun phrase of 1-4 words a camera could detect. Keep colour or material ("red chair"). Drop
  location phrases ("the cup on the table" -> "cup"), units and filler. Leave objects empty if they only say
  "this", "that", "it", "here", or name nothing.
- side: only if they pick one by position ("the left cat").
- alternates: up to 3 other common names for the same thing ("couch" -> ["sofa"]).
- all: they want every one ("both chairs", "the two cats", "all the cups").
- Something they mention but that is not in view ("my couch" they want to move) is not an object.
measure: what they want, in the order asked. distance = how far away. height = how tall the object is.
  elevation = how high off the floor or ground it sits. size = overall size or dimensions. Skip filler words:
  "short answer" asks for nothing.
relation: compare_distance = which is closer/farther. compare_size = which is bigger/taller/wider.
  gap = how far apart two things are. fit = whether something fits through, in or under something.
units: only if they say a unit (meters, cm, feet, inches)."""

EXAMPLES = [
    ("How far is the red chair?", {"objects": [{"name": "red chair", "alternates": ["chair"]}],
                                   "measure": ["distance"]}),
    ("how big is that", {"measure": ["size"]}),
    ("how high off the ground is that shelf", {"objects": [{"name": "shelf", "alternates": ["shelving"]}],
                                               "measure": ["elevation"]}),
    ("is the car closer than the tree", {"objects": [{"name": "car"}, {"name": "tree"}],
                                         "measure": ["distance"], "relation": "compare_distance"}),
    ("how far apart are the couch and the coffee table in meters",
     {"objects": [{"name": "couch", "alternates": ["sofa"]}, {"name": "coffee table", "alternates": ["table"]}],
      "relation": "gap", "units": "metric"}),
    ("can I fit my couch through that doorway", {"objects": [{"name": "doorway", "alternates": ["door"]}],
                                                 "measure": ["size"], "relation": "fit"}),
    ("how tall are the two plants, short answer", {"objects": [{"name": "plant", "all": True}],
                                                   "measure": ["height"]}),
    ("how far away is the cat on the left", {"objects": [{"name": "cat", "side": "left", "alternates": ["kitten"]}],
                                             "measure": ["distance"]}),
]

SIZE_SYSTEM = """Given an object, reply with ONLY JSON giving the usual range of its largest dimension in meters:
{"min_m": <number>, "max_m": <number>}. No other text."""
SIZE_EXAMPLES = [
    ("chair", {"min_m": 0.4, "max_m": 1.3}),
    ("phone", {"min_m": 0.1, "max_m": 0.2}),
    ("bus", {"min_m": 8, "max_m": 18}),
]

_SIDES = {"left", "right", "top", "bottom"}
_ARTICLES = re.compile(r"^(the|a|an|that|this|my|your)\s+")
# The model sometimes keeps a location clause ("furry thing on the couch"); the detector wants just the object.
_LOCATION_RE = re.compile(
    r"\s+(?:on|in|at|by|near|next to|behind|under|over|above|below|beside|across|with|inside|outside|between)\s+.*$"
)
_NAME_RE = re.compile(r"[a-z0-9 '\-]+")
_MAX_OBJECTS = 4


class LlmQueryParser:
    name = "llm"

    def __init__(self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct", device: str = "auto", max_new_tokens: int = 96):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.device = resolve_device(device)
        self.max_new_tokens = max_new_tokens
        log.info("Loading %s on %s", model_id, self.device)
        self._torch = torch
        # fp16 works on every CUDA GPU (T4 has no bf16); fp32 on CPU.
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(self.device).eval()
        self._lock = threading.Lock()
        self._sizes: dict[str, tuple[float, float] | None] = {}

    def _messages(self, prompt: str) -> list[dict]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for question, answer in EXAMPLES:
            messages.append({"role": "user", "content": question})
            messages.append({"role": "assistant", "content": json.dumps(answer, separators=(",", ":"))})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _generate(self, messages: list[dict], max_new_tokens: int) -> str:
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with self._lock, self._torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id
            )
        return self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def parse(self, prompt: str) -> ParsedQuery | None:
        if not prompt or not prompt.strip():
            return ParsedQuery(None, None)
        reply = self._generate(self._messages(prompt[:500]), self.max_new_tokens)
        parsed = parse_reply(reply)
        if parsed is None:
            log.warning("LLM parser gave an unusable reply for %r: %r", prompt, reply)
        return parsed

    def same_kind(self, query: str, rival: str) -> bool | None:
        """Ask the LLM whether a detection labelled ``rival`` could be the ``query`` object."""
        reply = self._generate([{"role": "user", "content": KIND_PROMPT.format(query=query, rival=rival)}], 3)
        word = reply.strip().lower()
        log.info("same_kind(%r, %r) -> %r", query, rival, word)
        if word.startswith("yes"):
            return True
        if word.startswith("no"):
            return False
        return None

    def typical_size(self, label: str) -> tuple[float, float] | None:
        """(min, max) of a typical ``label``'s largest dimension in meters, or None if the model can't say. Cached."""
        key = label.strip().lower()
        if key not in self._sizes:
            messages = [{"role": "system", "content": SIZE_SYSTEM}]
            for name, answer in SIZE_EXAMPLES:
                messages += [{"role": "user", "content": name}, {"role": "assistant", "content": json.dumps(answer)}]
            reply = self._generate(messages + [{"role": "user", "content": key}], 24)
            self._sizes[key] = parse_size_reply(reply)
            log.info("typical_size(%r) -> %s (%r)", key, self._sizes[key], reply)
            if len(self._sizes) > 1000:
                self._sizes.pop(next(iter(self._sizes)))
        return self._sizes[key]


KIND_PROMPT = """An object detector labelled something in a photo as "{rival}". The user asked about "{query}".
Could that detected thing be the "{query}"? Answer yes only if a {query} is a kind of {rival} or another name for it.
Examples: sandal vs shoe -> yes. kitten vs cat -> yes. mug vs cup -> yes. dog vs cat -> no. giraffe vs cat -> no.
cup vs bottle -> no. Answer with one word: yes or no."""


def _first_json_object(reply: str):
    start = reply.find("{")
    if start < 0:
        return None
    try:
        data, _ = json.JSONDecoder().raw_decode(reply[start:])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


class _Unusable(Exception):
    pass


def _clean_name(raw) -> str | None:
    """A detector-ready object name, None for "that"/"it", or _Unusable for anything malformed."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise _Unusable
    name = _ARTICLES.sub("", raw.strip().lower()).strip(" .?!")
    name = _LOCATION_RE.sub("", name).strip()
    if name in ("", "null", "none", "this", "that", "it", "object", "thing"):
        return None
    if len(name.split()) > 5 or not _NAME_RE.fullmatch(name):
        raise _Unusable
    return name


def _side(raw) -> str | None:
    return raw.lower() if isinstance(raw, str) and raw.lower() in _SIDES else None


def _object(item) -> ObjectQuery | None:
    if isinstance(item, str):
        item = {"name": item}
    if not isinstance(item, dict):
        raise _Unusable
    name = _clean_name(item.get("name", item.get("object")))
    if name is None:
        return None
    alternates: list[str] = []
    raw_alts = item.get("alternates") or []
    for alt in raw_alts if isinstance(raw_alts, list) else []:
        try:
            alt = _clean_name(alt)
        except _Unusable:
            continue  # a bad synonym is no reason to throw the whole answer away
        if alt and alt != name and alt not in alternates:
            alternates.append(alt)
    return ObjectQuery(name, _side(item.get("side")), tuple(alternates[:3]), item.get("all") is True)


def parse_reply(reply: str) -> ParsedQuery | None:
    """Validate the model's JSON. Anything malformed returns None so the caller falls back to rules.

    Also accepts the older single-object form {"object": ..., "side": ...}.
    """
    data = _first_json_object(reply)
    if data is None:
        return None
    try:
        if "objects" in data:
            raw = data["objects"] or []
            if not isinstance(raw, list):
                return None
            objects = [o for o in (_object(item) for item in raw) if o is not None]
        else:
            one = _object({"name": data.get("object"), "side": data.get("side")})
            objects = [one] if one else []
    except _Unusable:
        return None

    deduped: list[ObjectQuery] = []
    for o in objects:
        if all((o.name, o.side) != (d.name, d.side) for d in deduped):
            deduped.append(o)

    measure = data.get("measure") or []
    if isinstance(measure, str):
        measure = [measure]
    words = [m.lower() for m in measure if isinstance(m, str)]
    measures = tuple(dict.fromkeys(m for m in words if m in MEASURES))
    relation = data.get("relation")
    relation = relation if relation in RELATIONS else None
    if relation is None:  # the model sometimes files the relation under measure: {"measure": ["gap"]}
        relation = next((m for m in words if m in RELATIONS or m == "apart"), None)
        relation = "gap" if relation == "apart" else relation
    units = data.get("units")
    units = units if units in ("metric", "imperial") else None
    side = _side(data.get("side")) if not deduped else None
    return ParsedQuery(None, side, tuple(deduped[:_MAX_OBJECTS]), measures, relation, units)


def parse_size_reply(reply: str) -> tuple[float, float] | None:
    data = _first_json_object(reply)
    if data is None:
        return None
    lo, hi = data.get("min_m"), data.get("max_m")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (lo, hi)):
        return None
    lo, hi = float(lo), float(hi)
    if not 0 < lo <= hi < 1000:
        return None
    return lo, hi
