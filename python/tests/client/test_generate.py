# SPDX-License-Identifier: Apache-2.0
"""generate, complete and score against build/ttiom --fake-backend. One engine serves the module's cases: a fake
start is ~0.3 s (loading the binary), and these cases leave it usable."""

import contextlib
import json
import os
import signal
import subprocess
import time

import pytest

from ttiom.client import Engine, RequestError

from .conftest import T

PROMPT = {"text": "Hello", "max_tokens": 12, "temperature": 0}
STOP = "^"  # its first occurrence is mid-text in the fake's greedy answer to PROMPT (fake.salt 0)


@pytest.fixture(scope="module")
def engine(engine_bin):
    with Engine(engine=engine_bin, fake=True) as engine:
        engine.wait_ready(timeout=T)  # a count or a command before ready is a bad_request (ENGINE-JSONL § Requests)
        yield engine
        assert engine.close(timeout=T) == 0


def _raw_tokens(engine_bin, **fields):
    """fields override PROMPT's; a None drops that field."""
    request = {k: v for k, v in {"type": "generate", "id": "raw", **PROMPT, **fields}.items() if v is not None}
    line = json.dumps(request)
    run = subprocess.run(
        [engine_bin, "--fake-backend"], input=line + "\n", capture_output=True, text=True, timeout=T, check=True
    )
    events = [json.loads(out) for out in run.stdout.splitlines()]
    return [e for e in events if e["type"] == "token"]


@contextlib.contextmanager
def _stopped(engine):
    """The engine process stopped (SIGSTOP, and waited for: every thread is stopped), continued on exit."""
    os.kill(engine.pid, signal.SIGSTOP)
    try:
        _, status = os.waitpid(engine.pid, os.WUNTRACED)
        assert os.WIFSTOPPED(status)
        yield
    finally:
        os.kill(engine.pid, signal.SIGCONT)


@pytest.fixture(scope="module")
def raw(engine_bin):
    """The engine's own token events for PROMPT, from a run without the client."""
    return _raw_tokens(engine_bin)


@pytest.fixture(scope="module")
def raw_stop(engine_bin):
    """The engine's own token events for PROMPT with stop [STOP]."""
    return _raw_tokens(engine_bin, stop=[STOP])


def test_complete_matches_raw_token_events(engine, raw):
    done = engine.complete(**PROMPT, timeout=T)
    assert done.tokens == [e["token"] for e in raw]
    assert done.text == "".join(e["text"] for e in raw)
    assert done.final["finish_reason"] == "length" and done.final["completion_tokens"] == len(raw)


def test_complete_text_ends_before_stop(engine, raw, raw_stop):
    text = "".join(e["text"] for e in raw)
    at = text.index(STOP)
    assert 0 < at < len(text) - 1
    done = engine.complete(**PROMPT, stop=[STOP], timeout=T)
    assert done.final["finish_reason"] == "stop" and done.final["stop_text"] == STOP
    # The engine trims its own token events; the client joins them as they are.
    assert "".join(e["text"] for e in raw_stop) == text[:at] == done.text
    # The tokens are kept whole: up to the one whose text completed the stop string.
    n = next(i for i in range(len(raw)) if STOP in "".join(e["text"] for e in raw[: i + 1])) + 1
    assert done.tokens == [e["token"] for e in raw_stop] == [e["token"] for e in raw[:n]]


def test_generate_iterates_tokens_then_final(engine, raw):
    generation = engine.generate(**PROMPT, timeout=T)
    tokens = list(generation)
    assert [(t.token, t.text) for t in tokens] == [(e["token"], e["text"]) for e in raw]
    assert all(t.ms >= 0 for t in tokens)
    assert generation.tokens == tokens and generation.final["id"] == generation.id
    assert list(generation) == []


def test_generation_stamps_are_the_readers_not_the_iterations(engine):
    a = engine.generate(**PROMPT, timeout=T)
    engine.complete(**PROMPT, timeout=T)  # one session: every line of a's precedes b's
    t = time.monotonic()
    list(a)
    assert len(a.arrivals) == len(a.tokens) > 0
    assert a.arrivals == sorted(a.arrivals)
    assert a.arrivals[-1] <= a.final_at <= t
    assert "at" not in a.final and all(isinstance(v, (int, float)) for v in a.arrivals)


def test_three_requests_get_only_their_own_events(engine):
    generations = [
        engine.generate(text=prompt, max_tokens=n, temperature=0, timeout=T)
        for prompt, n in (("one", 5), ("two two", 9), ("three", 7))
    ]
    assert len({g.id for g in generations}) == 3
    for g, n in zip(reversed(generations), (7, 9, 5), strict=True):  # read in the reverse order of sending
        tokens = list(g)
        assert g.final["id"] == g.id
        assert g.final["completion_tokens"] == len(tokens) == n


def test_score(engine):
    ids = [3 + (i * 7919) % 256 for i in range(1000)]
    result = engine.score(ids, timeout=T)
    assert [e["pos"] for e in result.events] == list(range(999))
    assert all(e["id"] == result.final["id"] for e in result.events)
    assert [e["target"] for e in result.events] == ids[1:]
    assert result.final["finish_reason"] == "done" and result.final["positions"] == 999


def test_bad_request_raises_and_engine_goes_on(engine):
    with pytest.raises(RequestError) as caught:
        engine.complete(text="x", top_p=2, timeout=T)
    final = caught.value.final
    assert final["type"] == "final" and final["finish_reason"] == "error" and "top_p" in final["error"]["message"]
    assert engine.complete(text="x", max_tokens=2, timeout=T).final["finish_reason"] == "length"


def test_ids(engine):
    # A running engine can finish the 2-token request (and free its id) before the second call; a stopped one cannot.
    with _stopped(engine):
        generation = engine.generate(text="x", max_tokens=2, id="mine", timeout=T)
        with pytest.raises(ValueError, match="outstanding"):
            engine.generate(text="y", max_tokens=2, id="mine")
    list(generation)
    assert generation.final["id"] == "mine"
    for bad in ("", "x" * 129):
        with pytest.raises(ValueError):
            engine.generate(text="y", id=bad)
    with pytest.raises(ValueError, match="exactly one"):
        engine.generate()
    with pytest.raises(ValueError, match="exactly one"):
        engine.generate(text="x", tokens=[3])


def test_busy_lines_during_a_long_step_are_kept_in_events(engine_bin):
    # step 0 joins 4 fake fill reads 400 ms apart under the smallest step_timeout_ms: the engine writes busy lines
    # (id-less) between them, and the request still gets its tokens.
    sets = ("step_timeout_ms=1000", "fake.join_at_step=0", "fake.join_marks=4", "fake.join_every_ms=400")
    with Engine(engine=engine_bin, fake=True, sets=sets) as engine:
        done = engine.complete(**PROMPT, timeout=T)
        assert done.final["finish_reason"] == "length" and len(done.tokens) == 12
        assert any(e.get("type") == "busy" for e in engine.events)
        assert engine.close(timeout=T) == 0


# A protocol-2 parts prompt: a special item, then text holding a special token's text, which stays plain text.
PARTS = [{"special": "<｜begin▁of▁sentence｜>"}, "Hello <｜User｜>", {"special": "<｜User｜>"}, "there"]


def test_parts_generate_matches_raw_and_count_agrees(engine, engine_bin):
    raw = _raw_tokens(engine_bin, text=None, parts=PARTS)
    done = engine.complete(parts=PARTS, max_tokens=12, temperature=0, timeout=T)
    assert done.tokens == [e["token"] for e in raw]
    counted = engine.count(parts=PARTS, timeout=T)
    assert counted["finish_reason"] == "done" and counted["completion_tokens"] == 0
    assert counted["prompt_tokens"] == done.final["prompt_tokens"] > 0
    assert counted["timings"]["tokenize_ms"] >= 0
    # The text form parses the special token's text: one token fewer than the parts form's plain text of it.
    assert engine.count(text="Hello <｜User｜>", timeout=T)["prompt_tokens"] < len("Hello <｜User｜>".encode())


def test_eos_token_is_special(engine):
    # The fake ends with EOS once fake.eos_after (16) tokens were generated.
    generation = engine.generate(text="Hello", max_tokens=40, temperature=0, timeout=T)
    tokens = list(generation)
    assert generation.final["finish_reason"] == "stop" and len(tokens) == 17
    assert [t.special for t in tokens] == [False] * 16 + [True]


def test_count_over_context_raises_request_error(engine_bin):
    with Engine(engine=engine_bin, fake=True, sets=("context_length=8",)) as small:
        small.wait_ready(timeout=T)  # else the count can come before ready: a bad_request, not the length check
        with pytest.raises(RequestError) as caught:
            small.count(text="a longer prompt than eight bytes", timeout=T)
        final = caught.value.final
        assert final["error"]["code"] == "context_length_exceeded" and final["prompt_tokens"] > 8
        assert small.count(text="abc", timeout=T)["prompt_tokens"] == 3
        assert small.close(timeout=T) == 0


def test_prompt_forms_exactly_one(engine):
    for kwargs in ({}, {"text": "x", "parts": ["x"]}, {"tokens": [3], "parts": ["x"]}):
        with pytest.raises(ValueError, match="exactly one"):
            engine.count(**kwargs)
        with pytest.raises(ValueError, match="exactly one"):
            engine.generate(**kwargs)


def test_grammar_is_sent_and_unsupported_grammar_is_a_request_error(engine):
    # Refused by the engine before and after ENGINE-MASK: it does not parse and has no root rule.
    with pytest.raises(RequestError) as caught:
        list(engine.generate("Hello", grammar="not a grammar", timeout=T))
    assert caught.value.final["error"]["code"] == "unsupported_grammar"
    assert caught.value.final["prompt_tokens"] == 5
    with pytest.raises(RequestError) as caught:
        engine.complete("Hello", grammar="not a grammar", timeout=T)
    assert caught.value.final["error"]["code"] == "unsupported_grammar"
    assert engine.complete(**PROMPT, timeout=T).final["finish_reason"] in ("stop", "length")  # still usable


def test_cache_is_sent(engine):
    # An unknown cache field: the engine's arrival check names it.
    with pytest.raises(RequestError) as caught:
        list(engine.generate(parts=["Hello"], cache={"bogus": 1}, timeout=T))
    assert caught.value.final["error"]["code"] == "bad_request"
    assert "cache.bogus" in caught.value.final["error"]["message"]
    done = engine.complete(parts=["Hello"], max_tokens=4, cache={"entry": "e", "history_end": 1}, timeout=T)
    assert done.final["finish_reason"] in ("stop", "length")


def test_generation_keeps_stamped_progress_events(engine):
    # A 1,024-token prompt (over prompt_cache.min_tokens): its admission progress carries the lookup.
    ids = [3 + (i * 7919) % 256 for i in range(1024)]
    generation = engine.generate(tokens=ids, max_tokens=2, temperature=0, timeout=T)
    list(generation)
    assert generation.progress, "no progress kept"
    at, first = generation.progress[0]
    assert first["type"] == "progress" and first["id"] == generation.id
    assert {"matched_tokens", "cached_tokens", "restore_ms"} <= first["cache"].keys()
    assert at <= generation.arrivals[0]
    assert generation.progress[-1][1]["prefilled"] == 1024
