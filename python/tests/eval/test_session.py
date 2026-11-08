# SPDX-License-Identifier: Apache-2.0
"""Session.engine's deadline and failure paths, with stub engines (QUALITY review R1-1, R1-2)."""

import time

from ttiom.eval import cli
from ttiom.eval.runs import LOCK_WAIT_S, Session

from .conftest import EXIT_1, SILENT, write_stub


def test_budget_adds_the_lock_waits_outside_fake():
    device = Session("speed", cli.parser().parse_args(["speed", "--model-dir", "/m", "--out", "/o"]))
    fake = Session("speed", cli.parser().parse_args(["speed", "--fake", "--out", "/o", "--timeout", "7"]))
    assert (device.timeout_s, device.budget_s()) == (3600, 3600 + LOCK_WAIT_S)
    assert LOCK_WAIT_S == 1200
    assert fake.budget_s() == 7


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
