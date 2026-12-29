"""Small open-weight LLM (default Qwen2.5-1.5B-Instruct) that turns a spoken question into a target object.

Runs locally on the server's GPU: no account, API key or per-request fee.
"""

from __future__ import annotations

import json
import logging
import re
import threading

from app.models.base import ParsedQuery
from app.models.device import resolve_device

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You help a smart-glasses assistant that measures distance and size of objects in the camera view.
Read the user's question and reply with ONLY a JSON object, no other text:
{"object": <string or null>, "side": <"left" | "right" | "top" | "bottom" | null>}

Rules for "object":
- The physical thing whose distance or size they want, as a short noun phrase of 1-4 words a camera could detect.
- Keep describing words such as colour or material ("red chair", "glass bottle").
- Drop location phrases ("the cup on the table" -> "cup"), units, and filler.
- If they refer to something only by position next to another object, use that other object's category only if it is
  what they are asking about; otherwise use null.
- Use null if they say "this", "that", "it", "here", or name no object.

Rules for "side": set it only if they say which one by position ("the left cat" -> "left"), else null."""

EXAMPLES = [
    ("How far is the red chair?", {"object": "red chair", "side": None}),
    ("how big is that", {"object": None, "side": None}),
    ("hey nova what's the distance to the stop sign across the street", {"object": "stop sign", "side": None}),
    ("how far away is the cat on the left", {"object": "cat", "side": "left"}),
    ("can I fit my couch through that doorway", {"object": "doorway", "side": None}),
    ("Estimate distance and size of what is in the center of my view.", {"object": None, "side": None}),
]

_SIDES = {"left", "right", "top", "bottom"}
_ARTICLES = re.compile(r"^(the|a|an|that|this|my|your)\s+")
_JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)
# The model sometimes keeps a location clause ("furry thing on the couch"); the detector wants just the object.
_LOCATION_RE = re.compile(
    r"\s+(?:on|in|at|by|near|next to|behind|under|over|above|below|beside|across|with|inside|outside|between)\s+.*$"
)


class LlmQueryParser:
    name = "llm"

    def __init__(self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct", device: str = "auto", max_new_tokens: int = 40):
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

    def _messages(self, prompt: str) -> list[dict]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for question, answer in EXAMPLES:
            messages.append({"role": "user", "content": question})
            messages.append({"role": "assistant", "content": json.dumps(answer)})
        messages.append({"role": "user", "content": prompt})
        return messages

    def parse(self, prompt: str) -> ParsedQuery | None:
        if not prompt or not prompt.strip():
            return ParsedQuery(None, None)
        text = self.tokenizer.apply_chat_template(self._messages(prompt[:500]), tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with self._lock, self._torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        reply = self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        parsed = parse_reply(reply)
        if parsed is None:
            log.warning("LLM parser gave an unusable reply for %r: %r", prompt, reply)
        return parsed

    def same_kind(self, query: str, rival: str) -> bool | None:
        """Ask the LLM whether a detection labelled ``rival`` could be the ``query`` object."""
        messages = [{"role": "user", "content": KIND_PROMPT.format(query=query, rival=rival)}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with self._lock, self._torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=3, do_sample=False, pad_token_id=self.tokenizer.eos_token_id
            )
        reply = self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        word = reply.strip().lower()
        log.info("same_kind(%r, %r) -> %r", query, rival, word)
        if word.startswith("yes"):
            return True
        if word.startswith("no"):
            return False
        return None


KIND_PROMPT = """An object detector labelled something in a photo as "{rival}". The user asked about "{query}".
Could that detected thing be the "{query}"? Answer yes only if a {query} is a kind of {rival} or another name for it.
Examples: sandal vs shoe -> yes. kitten vs cat -> yes. mug vs cup -> yes. dog vs cat -> no. giraffe vs cat -> no.
cup vs bottle -> no. Answer with one word: yes or no."""


def parse_reply(reply: str) -> ParsedQuery | None:
    """Validate the model's JSON. Anything malformed returns None so the caller falls back to rules."""
    match = _JSON_RE.search(reply)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    obj = data.get("object")
    if obj is not None:
        if not isinstance(obj, str):
            return None
        obj = _ARTICLES.sub("", obj.strip().lower()).strip(" .?!")
        obj = _LOCATION_RE.sub("", obj).strip()
        if obj in ("", "null", "none", "this", "that", "it", "object", "thing"):
            obj = None
        elif len(obj.split()) > 5 or not re.fullmatch(r"[a-z0-9 '\-]+", obj):
            return None

    side = data.get("side")
    side = side.lower() if isinstance(side, str) and side.lower() in _SIDES else None
    return ParsedQuery(obj, side)
