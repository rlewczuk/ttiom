# SPDX-License-Identifier: Apache-2.0
"""A Sample -> its token ids and decode spans, cut at a line boundary; and the span rules of each category."""

import dataclasses
import re
from collections.abc import Callable

import numpy as np

from ttiom.ref.calibration.adapters import FILTER, Sample
from ttiom.ref.tokenizer import Tokenizer

SPECIAL = "special token"
NO_LINE = "no line boundary"
CONVERSATIONS = frozenset({"chat", "agent", "math"})  # the categories rendered with encode_messages
AGENT = "agent"
_BOS, _EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"


@dataclasses.dataclass(frozen=True)
class Rendered:
    ids: np.ndarray  # u32, starting with BOS
    spans: list[tuple[int, int]]  # decode spans [s, e), relative to ids[0]


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def production() -> "Renderer":
    """The checkpoint's tokenizer and DeepSeek's encode_messages, both verified against their pins."""
    from ttiom.ref import prompts

    return Renderer(prompts._tokenizer(), prompts._encoding().encode_messages)


class Renderer:
    """The production pair is prompts._tokenizer() and prompts._encoding().encode_messages; encode_messages may be
    None for a Renderer that only checks spans."""

    def __init__(self, tokenizer: Tokenizer, encode_messages: Callable[..., str] | None):
        self.tokenizer, self.encode_messages = tokenizer, encode_messages
        backend = tokenizer.backend_tokenizer
        added = backend.get_added_tokens_decoder()
        self._added = re.compile("|".join(re.escape(t.content) for t in added.values()))

        def control(s: str) -> int:
            i = backend.token_to_id(s)
            if i is None:
                raise ValueError(f"{tokenizer.path}: no token {s!r}")
            return i

        self.bos, self.eos = control(_BOS), control(_EOS)
        self.assistant, self.think, self.end_think = control("<｜Assistant｜>"), control("<think>"), control("</think>")
        self.dsml = control("｜DSML｜")
        n = len(tokenizer)
        texts = backend.decode_batch([[i] for i in range(n)], skip_special_tokens=False)
        self._newline = np.array([t.endswith("\n") for t in texts], dtype=bool)

    def encode(self, text: str) -> np.ndarray:
        """The ids of text, no BOS, as u32."""
        return np.array(self.tokenizer.encode(text), dtype=np.uint32)

    def spans(self, ids: np.ndarray) -> list[tuple[int, int]]:
        """Each <｜Assistant｜> followed by <think> or </think> opens a span after it; the next EOS, or the end of
        ids, closes it."""
        heads = np.flatnonzero((ids[:-1] == self.assistant) & np.isin(ids[1:], (self.think, self.end_think)))
        eos = np.flatnonzero(ids == self.eos)
        out = []
        for h in heads:
            s = int(h) + 2
            k = np.searchsorted(eos, s)
            out.append((s, int(eos[k]) if k < len(eos) else len(ids)))
        return out

    def render(self, sample: Sample, thinking_mode: str | None, max_tokens: int | None = None) -> Rendered | str:
        """The document of sample, or the reason it is dropped: SPECIAL when its source holds an added token's string,
        FILTER when encode_messages refuses it, NO_LINE when it needs a cut and has no line boundary."""
        if any(self._added.search(s) for s in _strings(sample.messages if sample.text is None else sample.text)):
            return SPECIAL
        if sample.text is not None:
            ids = np.concatenate([np.array([self.bos], dtype=np.uint32), self.encode(sample.text)])
            spans = []
        else:
            try:
                prompt = self.encode_messages(sample.messages, thinking_mode=thinking_mode)
            except AssertionError:  # e.g. a tool name with "::"
                return FILTER
            ids = self.encode(prompt)
            spans = self.spans(ids)
            turns = sum(m["role"] == "assistant" for m in sample.messages)
            if len(spans) != turns:
                raise RuntimeError(f"{len(spans)} decode spans for {turns} assistant messages")
        if max_tokens is not None and len(ids) > max_tokens:
            lines = np.flatnonzero(self._newline[ids[:max_tokens]])
            if not len(lines):
                return NO_LINE
            cut = int(lines[-1]) + 1
            ids = ids[:cut]
            spans = [(s, min(e, cut)) for s, e in spans if s < cut]
        return Rendered(ids, spans)

    def violations(self, category: str, ids: np.ndarray, spans: list[tuple[int, int]]) -> list[str]:
        """What breaks the category's span rules: conversations have >= 1 span, raw text none; each span follows a
        generation header and ends at an EOS or the end; an agent document has a DSML token inside a span and a
        <tool_result> outside every span."""
        if category not in CONVERSATIONS:
            return [f"{len(spans)} decode spans in a {category} document"] if spans else []
        if not spans:
            return ["no decode span"]
        out, end = [], 0
        for s, e in spans:
            if not (end <= s - 2 and s < e <= len(ids)):
                out.append(f"span [{s}, {e}) is out of order or out of range")
                continue
            if ids[s - 2] != self.assistant or ids[s - 1] not in (self.think, self.end_think):
                out.append(f"span [{s}, {e}) does not follow a generation header")
            if e < len(ids) and ids[e] != self.eos:
                out.append(f"span [{s}, {e}) does not end at an EOS")
            end = e
        if category == AGENT:
            if not any((ids[s:e] == self.dsml).any() for s, e in spans):
                out.append("no DSML token inside a span")
            bounds = [0, *(x for span in spans for x in span), len(ids)]
            gaps = zip(bounds[::2], bounds[1::2], strict=True)
            outside = "".join(self.tokenizer.decode(ids[a:b].tolist()) for a, b in gaps)
            if "<tool_result>" not in outside:
                out.append("no <tool_result> outside the spans")
        return out
