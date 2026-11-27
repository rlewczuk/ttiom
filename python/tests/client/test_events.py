# SPDX-License-Identifier: Apache-2.0
"""Startup events, the stderr log and close, against the stub engine and build/ttiom --fake-backend."""

import json
import os

import pytest

from ttiom.client import PROTOCOL, Engine, EngineError

from .conftest import T, write_stub


def test_cache_loaded_before_ready_stub(stub_engine):
    with Engine(engine=stub_engine, fake=True) as engine:
        assert engine.wait_ready(timeout=T)["type"] == "ready"
        assert engine.wait_cache_loaded(timeout=0)["type"] == "cache_loaded"
        assert engine.ready_event["type"] == "ready" and engine.cache_loaded_event["type"] == "cache_loaded"
        assert engine.close(timeout=T) == 0
    assert {"type": "client_unparsed", "text": "not json"} in engine.events
    assert engine.events[0]["type"] == "config"


def test_protocol_3_against_the_fake_backend(engine_bin):
    assert PROTOCOL == 3
    with Engine(engine=engine_bin, fake=True) as engine:
        assert engine.wait_ready(timeout=T)["protocol"] == 3
        assert engine.close(timeout=T) == 0


def test_wait_ready_raises_on_another_protocol_stub(stub_engine_v1):
    with Engine(engine=stub_engine_v1, fake=True) as engine:
        with pytest.raises(EngineError, match="protocol 1, expected 3"):
            engine.wait_ready(timeout=T)
        assert engine.close(timeout=T) == 0


def test_wait_ready_accepts_an_older_protocol_from_oldest_stub(stub_engine_v1):
    with Engine(engine=stub_engine_v1, fake=True) as engine:
        assert engine.wait_ready(timeout=T, oldest=1)["protocol"] == 1
        assert engine.close(timeout=T) == 0


def test_wait_ready_refuses_a_newer_protocol_with_oldest_stub(tmp_path):
    with Engine(engine=write_stub(tmp_path / "stub-engine-v4", 4), fake=True) as engine:
        with pytest.raises(EngineError, match="protocol 4, expected 1–3"):
            engine.wait_ready(timeout=T, oldest=1)
        assert engine.close(timeout=T) == 0


def test_engine_runs_in_its_own_process_group_stub(stub_engine):
    # A terminal's Ctrl-C (SIGINT to the foreground group) must reach only the client; the engine takes SIGINT as
    # shutdown (docs/ENGINE-JSONL.md § Lifecycle).
    with Engine(engine=stub_engine, fake=True) as engine:
        engine.wait_ready(timeout=T)
        assert os.getpgid(engine.pid) == engine.pid != os.getpgrp()
        assert engine.close(timeout=T) == 0


def test_ready_and_cache_loaded_reproducible(engine_bin):
    with Engine(engine=engine_bin, fake=True, sets=[("reproducible", True)]) as engine:
        engine.wait_ready(timeout=T)
        engine.wait_cache_loaded(timeout=T)
        assert engine.config["config"]["reproducible"] is True
        types = [e["type"] for e in engine.events]
        assert types.index("cache_loaded") < types.index("ready")


def test_log_dir_and_close_twice(engine_bin, tmp_path):
    log_dir = tmp_path / "logs" / "run"
    engine = Engine(engine=engine_bin, fake=True, log_dir=log_dir)
    engine.complete(text="Hi", max_tokens=3, timeout=T)
    assert engine.close(timeout=T) == 0
    assert engine.close(timeout=T) == 0
    lines = (log_dir / "engine.stderr.jsonl").read_text().splitlines()
    events = [json.loads(line) for line in lines]
    assert events == engine.events
    assert events[0]["type"] == "config" and engine.config == events[0]
    # cache_loaded and host_cache_loaded come from a background load, unordered against the request's events
    # (docs/engine.md § Startup).
    rest = [e for e in events if e["type"] not in ("cache_loaded", "host_cache_loaded")]
    assert rest[-1]["type"] == "diag" and "id" in rest[-1]
    assert [e["type"] for e in events].count("cache_loaded") == 1
    assert [e["type"] for e in events].count("host_cache_loaded") == 1


def test_host_cache_loaded_of_the_fake_backend(engine_bin):
    with Engine(engine=engine_bin, fake=True) as engine:
        event = engine.wait_host_cache_loaded(timeout=T)
        assert event == engine.host_cache_loaded_event
        assert {k: event[k] for k in ("type", "ms", "experts", "bytes", "failed")} == {
            "type": "host_cache_loaded",
            "ms": 0.0,
            "experts": 0,
            "bytes": 0,
            "failed": 0,
        }
        assert engine.close(timeout=T) == 0
    assert [e["type"] for e in engine.events].count("host_cache_loaded") == 1
