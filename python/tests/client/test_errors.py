# SPDX-License-Identifier: Apache-2.0
"""cancel, fatal errors, timeouts and the kill path, each against its own build/ttiom --fake-backend."""

import os
import time

import pytest

from ttiom.client import Engine, EngineError

from .conftest import T


def test_cancel_after_first_token(engine_bin):
    sets = [("fake.step_ms", 20), ("fake.eos_after", -1)]
    with Engine(engine=engine_bin, fake=True, sets=sets) as engine:
        generation = engine.generate(text="Hello", max_tokens=200, timeout=T)
        next(generation)
        generation.cancel()
        rest = list(generation)
        assert generation.final["finish_reason"] == "cancel"
        assert 1 + len(rest) == len(generation.tokens) < 200
        assert generation.final["completion_tokens"] == len(generation.tokens)


def test_backend_error_raises_engine_error(engine_bin):
    with Engine(engine=engine_bin, fake=True, sets=[("fake.throw_at_step", 0)]) as engine:
        with pytest.raises(EngineError) as caught:
            engine.complete(text="Hello", max_tokens=4, timeout=T)
        assert caught.value.exit_code == 4
        assert caught.value.events[-1]["type"] == "fatal" and caught.value.events[-1]["code"] == "backend_error"
        assert len(caught.value.events) <= 20
        with pytest.raises(EngineError):  # a request to a dead engine fails at once
            engine.score([3, 4], timeout=T)
        assert engine.close(timeout=T) == 4


def test_late_event_times_out_and_engine_still_closes(engine_bin):
    with Engine(engine=engine_bin, fake=True, sets=[("fake.step_ms", 500)]) as engine:
        engine.wait_ready(timeout=T)
        with pytest.raises(TimeoutError):
            engine.complete(text="Hello", max_tokens=2, timeout=0.1)
        assert engine.close(timeout=T) == 0


def test_hung_engine_is_killed(engine_bin):
    sets = [("fake.hang_at_step", 0), ("step_timeout_ms", 60000)]
    engine = Engine(engine=engine_bin, fake=True, sets=sets)
    generation = engine.generate(text="Hello", max_tokens=4, timeout=T)
    start = time.monotonic()
    code = engine.close(timeout=0.5, kill_grace_s=0.5)
    assert time.monotonic() - start < T
    assert code is not None
    with pytest.raises(ProcessLookupError):  # ended and reaped: no engine process is left
        os.kill(engine.pid, 0)
    for _ in range(2):  # the outstanding request was woken by the exit, and stays woken
        with pytest.raises(EngineError) as caught:
            next(generation)
        assert caught.value.exit_code == code


def test_exit_on_exception_does_not_drain_the_queue(engine_bin):
    sets = [("fake.step_ms", 20), ("fake.eos_after", -1)]
    start = time.monotonic()
    with pytest.raises(KeyError), Engine(engine=engine_bin, fake=True, sets=sets) as engine:
        engine.wait_ready(timeout=T)  # a SIGTERM before the engine's handlers are set ends it with -15
        for _ in range(3):
            engine.generate(text="Hello", max_tokens=200)  # 12 s of steps if drained
        raise KeyError("body failed")
    assert time.monotonic() - start < 4
    assert engine.close() == 0  # SIGTERM: the engine cancels its queue and exits 0


def test_reused_id_after_timeout_waits_for_the_old_final(engine_bin):
    sets = [("fake.step_ms", 100), ("fake.eos_after", -1)]
    with Engine(engine=engine_bin, fake=True, sets=sets) as engine:
        engine.wait_ready(timeout=T)
        with pytest.raises(TimeoutError):
            engine.complete(text="Hello", max_tokens=50, id="a", timeout=0.15)
        with pytest.raises(ValueError, match="outstanding"):  # the engine still holds "a" until its final
            engine.complete(text="Hello", max_tokens=2, id="a", timeout=T)
        deadline = time.monotonic() + T

        def late_finals():
            return [e for e in engine.events if e.get("id") == "a" and e.get("type") == "final"]

        while not late_finals() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert [e["finish_reason"] for e in late_finals()] == ["cancel"]  # the abandoned request's final, in events
        done = engine.complete(text="Hello", max_tokens=2, id="a", timeout=T)  # "a" is free again
        assert done.final["finish_reason"] == "length" and len(done.tokens) == 2
        assert not [e for e in engine.events if e.get("type") == "error"]  # no duplicate-id error
