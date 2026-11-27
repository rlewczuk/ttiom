# SPDX-License-Identifier: Apache-2.0
"""Session.engine's deadline and failure paths, with stub engines (QUALITY review R1-1, R1-2)."""

import datetime
import time
import types

import pytest

from ttiom.client import ProtocolError
from ttiom.eval import cli, runs
from ttiom.eval.runs import Session, claim_dir, lock_wait_s

from .conftest import EXIT_1, NO_FILL_HEAD, OLD_HEAD, OLD_V1_HEAD, SILENT, SPEED, write_stub


def test_budget_adds_the_lock_waits_outside_fake(monkeypatch):
    monkeypatch.delenv("TTIOM_DEVICE_WAIT", raising=False)
    device = Session("speed", cli.parser().parse_args(["speed", "--model-dir", "/m", "--out", "/o"]))
    fake = Session("speed", cli.parser().parse_args(["speed", "--fake", "--out", "/o", "--timeout", "7"]))
    assert (device.timeout_s, device.budget_s()) == (3600, 3600 + 1200)
    assert fake.budget_s() == 7
    monkeypatch.setenv("TTIOM_DEVICE_WAIT", "1800")
    assert device.budget_s() == 3600 + 3600
    assert fake.budget_s() == 7


def test_lock_wait_s(monkeypatch):
    monkeypatch.delenv("TTIOM_DEVICE_WAIT", raising=False)
    assert lock_wait_s() == 1200
    monkeypatch.setenv("TTIOM_DEVICE_WAIT", "1800")
    assert lock_wait_s() == 3600
    for bad in ("0", "x", "", "-5", "07"):
        monkeypatch.setenv("TTIOM_DEVICE_WAIT", bad)
        with pytest.raises(ValueError):
            lock_wait_s()


def _speed(tmp_path, monkeypatch, engine, *extra) -> int:
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    return cli.main(["speed", "--fake", "--engine", str(engine), "--out", str(tmp_path / "out"), *extra])


def test_a_non_zero_exit_at_close_fails_the_run(tmp_path, monkeypatch, capsys):
    stub = write_stub(tmp_path / "exit-1", EXIT_1)
    assert _speed(tmp_path, monkeypatch, stub, "--timeout", "30") == 1
    assert "engine exited with 1" in capsys.readouterr().err
    assert not (tmp_path / "out" / "summary.json").exists()
    assert not (tmp_path / "data").exists()


def test_the_run_deadline_ends_a_silent_engine(tmp_path, monkeypatch, capsys):
    stub = write_stub(tmp_path / "silent", SILENT)
    t0 = time.monotonic()
    assert _speed(tmp_path, monkeypatch, stub, "--timeout", "1") == 1
    assert time.monotonic() - t0 < 3
    assert not (tmp_path / "out" / "summary.json").exists()
    assert not (tmp_path / "data").exists()


def test_no_request_before_host_cache_loaded(tmp_path, monkeypatch, capsys):
    """An engine that writes ready and cache_loaded but never host_cache_loaded: the run's deadline ends it, and no
    request reached it."""
    stub = write_stub(
        tmp_path / "no-fill",
        'for line in sys.stdin:\n    print("request", file=sys.stderr, flush=True)\n',
        head=NO_FILL_HEAD,
    )
    t0 = time.monotonic()
    assert _speed(tmp_path, monkeypatch, stub, "--timeout", "1") == 1
    assert time.monotonic() - t0 < 1 + 2
    assert "host_cache_loaded" in capsys.readouterr().err
    log = (tmp_path / "out" / "default" / "engine.stderr.jsonl").read_text()
    assert "request" not in log.splitlines()
    assert not (tmp_path / "out" / "summary.json").exists()


def test_an_older_build_is_served_without_host_cache_loaded(tmp_path, monkeypatch):
    """A build whose config event has no moe.host_fill (before the Host Cache fill) never writes host_cache_loaded:
    it is served after cache_loaded."""
    stub = write_stub(tmp_path / "old", SPEED, head=OLD_HEAD)
    assert _speed(tmp_path, monkeypatch, stub, "--timeout", "5") == 0
    assert (tmp_path / "out" / "summary.json").is_file()


def _v1_session(tmp_path, kind: str) -> Session:
    """A Session of `kind` on a stub engine speaking protocol 1, which answers nothing."""
    stub = write_stub(tmp_path / "v1", SILENT, head=OLD_V1_HEAD)
    argv = [kind, "--fake", "--engine", str(stub), "--out", str(tmp_path / "out"), "--timeout", "5"]
    return Session(kind, cli.parser().parse_args(argv))


@pytest.mark.parametrize("kind", sorted(runs.PROTOCOL_1_KINDS))
def test_the_protocol_1_kinds_serve_a_protocol_1_build(tmp_path, kind):
    session = _v1_session(tmp_path, kind)
    with session.engine("x") as run:
        assert run.engine.config["protocol"] == 1
    assert [r.name for r in session.records] == ["x"]


@pytest.mark.parametrize("kind", ["repro", "batch-quality"])
def test_other_kinds_refuse_a_protocol_1_build(tmp_path, kind):
    session = _v1_session(tmp_path, kind)
    with pytest.raises(ProtocolError, match="protocol 1, expected 3"):
        with session.engine("x"):
            pass


def test_same_second_sessions_get_distinct_dirs(tmp_path, monkeypatch):
    """Two invocations started in one second each claim their own directory; the first keeps today's name."""
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path))
    at = datetime.datetime(2026, 11, 13, 8, 37, 13, 500).astimezone()  # local, as Session names it

    class Fixed(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return at

    monkeypatch.setattr(runs, "datetime", types.SimpleNamespace(datetime=Fixed))
    outs = [Session("speed", cli.parser().parse_args(["speed", "--fake"])).out for _ in range(3)]
    base = tmp_path / "eval" / "20261113-083713-speed"
    assert outs == [base, base.with_name(base.name + "-2"), base.with_name(base.name + "-3")]
    for i, out in enumerate(outs):
        assert out.is_dir()
        (out / "marker").write_text(str(i))
    assert [(out / "marker").read_text() for out in outs] == ["0", "1", "2"]


def test_claim_dir_skips_taken_names(tmp_path):
    assert claim_dir(tmp_path / "empty", "x") == tmp_path / "empty" / "x"
    assert (tmp_path / "empty" / "x").is_dir()
    (tmp_path / "x").mkdir()
    (tmp_path / "x-2").write_text("a file takes the name too")
    assert claim_dir(tmp_path, "x") == tmp_path / "x-3"
    assert (tmp_path / "x-3").is_dir() and (tmp_path / "x-2").is_file()


def test_explicit_out_is_not_claimed(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    (tmp_path / "o").mkdir()
    session = Session("speed", cli.parser().parse_args(["speed", "--fake", "--out", str(tmp_path / "o")]))
    assert session.out == tmp_path / "o"
    assert not (tmp_path / "data").exists()
