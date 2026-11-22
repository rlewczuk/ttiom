# SPDX-License-Identifier: Apache-2.0
"""Cold-cache hygiene and the quiet gate (eval/hygiene.py) on fixture /proc and /sys trees and temp directories, and
--cold end to end with stub engines."""

import datetime
import json
import os
import time

import pytest

from ttiom.eval import cli, hygiene

from .conftest import SPEED, marker_head, write_stub


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _machine(root, load1="1.00", avg10="0.50", avg60="0.25"):
    """A fixture /proc (root/proc) with loadavg and pressure/io; returns it."""
    proc = root / "proc"
    _write(proc / "loadavg", f"{load1} 1.00 1.00 1/100 100\n")
    _write(
        proc / "pressure" / "io",
        f"some avg10=9.00 avg60=9.00 avg300=9.00 total=1\nfull avg10={avg10} avg60={avg60} avg300=0.00 total=1\n",
    )
    return proc


# machine_state


def test_machine_state_from_fixture_files(tmp_path):
    proc = _machine(tmp_path, "3.25", "1.50", "0.75")
    _write(proc / "meminfo", "MemTotal:       1000 kB\nCached:         4096 kB\n")
    sys = tmp_path / "sys"
    _write(sys / "class" / "nvme" / "nvme0" / "hwmon1" / "temp1_input", "44850\n")
    _write(sys / "class" / "nvme" / "nvme1" / "hwmon2" / "temp1_input", "60000\n")
    state = hygiene.machine_state(proc, sys)
    assert list(state) == ["time", "load1", "io_full_avg10", "io_full_avg60", "cached", "nvme_temp_c"]
    assert state["load1"] == 3.25
    assert (state["io_full_avg10"], state["io_full_avg60"]) == (1.5, 0.75)
    assert state["cached"] == 4096 * 1024
    assert state["nvme_temp_c"] == {"nvme0": 44.85, "nvme1": 60.0}
    at = datetime.datetime.fromisoformat(state["time"])
    assert at.tzinfo is not None and at.microsecond == 0
    assert abs((datetime.datetime.now().astimezone() - at).total_seconds()) < 5


def test_machine_state_nulls_what_it_cannot_read(tmp_path):
    proc = tmp_path / "proc"
    _write(proc / "meminfo", "MemTotal:       1000 kB\n")  # no Cached line
    state = hygiene.machine_state(proc, tmp_path / "sys")
    assert {k: v for k, v in state.items() if k != "time"} == {
        "load1": None,
        "io_full_avg10": None,
        "io_full_avg60": None,
        "cached": None,
        "nvme_temp_c": None,
    }


# fadvise_dirs


@pytest.fixture
def tree(tmp_path):
    """3 regular files (one 2 levels deep), a hard link to one of them, a symlink to a file outside, a FIFO and a
    symlink to a directory outside. Returns (root, {name: path} of the 4 files that must be advised)."""
    root = tmp_path / "model"
    outside = tmp_path / "outside"
    (root / "a" / "b").mkdir(parents=True)
    (outside / "dir").mkdir(parents=True)
    files = {"top": root / "top.bin", "mid": root / "a" / "mid.bin", "deep": root / "a" / "b" / "deep.bin"}
    for i, path in enumerate(files.values()):
        path.write_bytes(b"x" * (100 * (i + 1)))
    os.link(files["mid"], root / "hardlink.bin")
    target = outside / "target.bin"
    target.write_bytes(b"y" * 7)
    (root / "a" / "file-link.bin").symlink_to(target)
    os.mkfifo(root / "fifo")
    (outside / "dir" / "hidden.bin").write_bytes(b"z" * 11)
    (root / "dir-link").symlink_to(outside / "dir")
    return root, {**files, "target": target}


def test_fadvise_dirs_advises_each_file_once(tree, monkeypatch):
    root, expected = tree
    calls, opened = [], []
    real_open = os.open

    def recording_open(path, flags, *args, **kwargs):
        opened.append(os.path.realpath(path))
        return real_open(path, flags, *args, **kwargs)

    def recording_fadvise(fd, offset, length, advice):
        calls.append((os.fstat(fd).st_ino, offset, length, advice))

    monkeypatch.setattr(os, "open", recording_open)
    monkeypatch.setattr(os, "posix_fadvise", recording_fadvise)
    files, nbytes = hygiene.fadvise_dirs([root])
    inodes = {p.stat().st_ino for p in expected.values()}
    assert sorted(calls) == sorted((ino, 0, 0, os.POSIX_FADV_DONTNEED) for ino in inodes)
    assert (files, nbytes) == (4, 100 + 200 + 300 + 7)
    assert str(root / "fifo") not in opened
    assert not any("hidden.bin" in p for p in opened)


def test_fadvise_dirs_with_the_real_call(tree):
    root, _ = tree
    assert hygiene.fadvise_dirs([root]) == (4, 607)
    assert hygiene.fadvise_dirs([]) == (0, 0)


def test_fadvise_dirs_skips_what_it_cannot_open(tree, monkeypatch):
    root, expected = tree
    real_open = os.open

    def refusing_open(path, flags, *args, **kwargs):
        if os.path.realpath(path) == str(expected["top"]):
            raise PermissionError(13, "denied", path)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", refusing_open)
    assert hygiene.fadvise_dirs([root]) == (3, 607 - 100)


# check

SELF = 500  # the pid passed as this process's


def _proc(root, procs, load1="1.00", avg60="0.25"):
    """A fixture /proc with loadavg, pressure/io and one directory per process, each (pid, ppid, state, comm, argv);
    pid 1 (init), a kernel thread (empty cmdline) and SELF under init are always there. Returns the proc root."""
    proc = _machine(root, load1=load1, avg60=avg60)
    base = [(1, 0, "S", "systemd", ["/sbin/init"]), (2, 0, "S", "kthreadd", []), (SELF, 1, "S", "python3", ["x"])]
    for pid, ppid, state, comm, argv in [*base, *procs]:
        d = proc / str(pid)
        _write(d / "cmdline", "".join(a + "\0" for a in argv))
        _write(d / "stat", f"{pid} ({comm}) {state} {ppid} {pid} {pid} 0 -1 4194560 0 0 0\n")
        _write(d / "comm", f"{comm}\n")
    (proc / "self").mkdir()
    return proc


def _check(tmp_path, procs, **kw):
    return hygiene.check(_proc(tmp_path, procs, **kw), tmp_path / "sys", pid=SELF)


QUICKCHECK = (600, 1, "S", "quickcheck", ["bash", "/x/scripts/quickcheck"])


def test_quiet_just_under_the_thresholds(tmp_path):
    shell = (600, 1, "S", "bash", ["-bash"])
    editor = (601, 1, "R", "vim", ["vim", "notes.txt"])
    c = _check(tmp_path, [shell, editor], load1="15.99", avg60="4.99")
    assert c.quiet and c.busy == []
    assert (c.state["load1"], c.state["io_full_avg60"]) == (15.99, 4.99)


def test_not_quiet_at_load1_16(tmp_path):
    c = _check(tmp_path, [], load1="16.00", avg60="4.99")
    assert not c.quiet and c.busy == []


def test_not_quiet_at_io_full_avg60_5(tmp_path):
    assert not _check(tmp_path, [], load1="15.99", avg60="5.00").quiet


def test_not_quiet_when_unreadable(tmp_path):
    proc = _proc(tmp_path, [])
    (proc / "pressure" / "io").unlink()
    assert not hygiene.check(proc, tmp_path / "sys", pid=SELF).quiet


def test_a_sleeping_build_binary_is_busy(tmp_path):
    c = _check(tmp_path, [(700, 1, "S", "ttiom", ["build/ttiom", "--fake-backend", "--config", "c.json"])])
    assert not c.quiet
    assert c.busy == ["700 build/ttiom --fake-backend --config c.json"]


def test_ninja_is_busy(tmp_path):
    c = _check(tmp_path, [(700, 1, "S", "ninja", ["/usr/bin/ninja", "-C", "/x/build"])])
    assert c.busy == ["700 /usr/bin/ninja -C /x/build"]


def test_cmake_build_and_compilers_are_busy(tmp_path):
    procs = [
        (700, 1, "S", "cmake", ["cmake", "--build", "build"]),
        (701, 1, "S", "cc1plus", ["/usr/lib/gcc/x86_64-linux-gnu/13/cc1plus", "-quiet"]),
        (702, 1, "S", "cmake", ["cmake", "-S", ".", "-B", "out"]),  # configure, no --build
        (703, 1, "R", "python3", ["/usr/bin/python3", "/x/.venv/bin/pytest", "-q"]),  # comm python3: busy only running
        (704, 1, "S", "env", ["/usr/bin/env", "ttiom-eval", "speed"]),
    ]
    assert [b.split()[0] for b in _check(tmp_path, procs).busy] == ["700", "701", "703", "704"]


def test_quickcheck_with_a_running_child_is_busy(tmp_path):
    c = _check(tmp_path, [QUICKCHECK, (601, 600, "R", "ctest", ["ctest", "-L", "host"])])
    assert c.busy[0] == "600 bash /x/scripts/quickcheck"


def test_an_idle_quickcheck_tree_is_not_busy(tmp_path):
    c = _check(tmp_path, [QUICKCHECK, (601, 600, "S", "sleep", ["sleep", "5"])])
    assert c.quiet and c.busy == []


def test_libstdcxx_in_an_argument_is_no_candidate(tmp_path):
    c = _check(tmp_path, [(700, 1, "R", "ldd", ["ldd", "/usr/lib/x86_64-linux-gnu/libstdc++.so.6", "g++"])])
    assert c.quiet and c.busy == []


def test_a_device_run_waiting_in_flock_is_idle(tmp_path):
    run = (700, 1, "S", "device-run", ["bash", "/x/scripts/device-run", "--device", "--", "build/test/t"])
    lock = (701, 700, "S", "flock", ["flock", "-w", "600", "/run/lock/tt"])
    c = _check(tmp_path, [run, lock])
    assert c.quiet and c.busy == []


def test_a_device_run_with_a_running_child_is_busy(tmp_path):
    run = (700, 1, "S", "device-run", ["bash", "/x/scripts/device-run", "--device", "--", "build/test/t"])
    lock = (701, 700, "S", "flock", ["flock", "-w", "600", "/run/lock/tt"])
    job = (702, 701, "R", "timeout", ["timeout", "450", "/x/job"])
    assert [b.split()[0] for b in _check(tmp_path, [run, lock, job]).busy] == ["700"]


def test_a_device_run_with_a_stuck_child_is_busy(tmp_path):
    run = (700, 1, "S", "device-run", ["bash", "/x/scripts/device-run"])
    job = (701, 700, "D", "sleep", ["sleep", "1"])
    assert [b.split()[0] for b in _check(tmp_path, [run, job]).busy] == ["700"]


def test_own_ancestors_and_descendants_are_ignored(tmp_path):
    procs = [
        (400, 1, "S", "quickcheck", ["bash", "/x/scripts/quickcheck"]),  # SELF's parent, re-parented below
        (501, SELF, "R", "ttiom", ["build/ttiom", "--fake-backend"]),
        (502, 501, "R", "ninja", ["ninja"]),
    ]
    proc = _proc(tmp_path, procs)
    _write(proc / str(SELF) / "stat", f"{SELF} (python3) S 400 1 1 0 -1 0 0 0 0\n")
    c = hygiene.check(proc, tmp_path / "sys", pid=SELF)
    assert c.quiet and c.busy == []


def test_busy_args_are_cut_to_160_characters(tmp_path):
    argv = ["build/ttiom", *["--set=x"] * 60]
    [entry] = _check(tmp_path, [(700, 1, "S", "ttiom", argv)]).busy
    assert entry == "700 " + " ".join(argv)[:160]


def test_odd_proc_entries_are_skipped(tmp_path):
    proc = _proc(tmp_path, [(700, 1, "S", "ninja", ["ninja"])])
    (proc / "800").mkdir()  # vanished: no files
    _write(proc / "801" / "cmdline", "ninja\0")  # vanished after cmdline
    _write(proc / "802" / "stat", "garbage\n")
    _write(proc / "802" / "cmdline", "ninja\0")
    _write(proc / "803" / "cmdline", "build/x\0")
    _write(proc / "803" / "stat", "803 (a) b) c) R 1 0 0\n")  # comm with spaces and parens
    _write(proc / "803" / "comm", "a) b) c\n")
    assert [b.split()[0] for b in hygiene.check(proc, tmp_path / "sys", pid=SELF).busy] == ["700", "803"]


# prepare


def test_prepare_times_out_on_a_busy_machine(tmp_path, capsys):
    proc = _proc(tmp_path, [(700, 1, "S", "ninja", ["/usr/bin/ninja", "-C", "/x/build"])])
    t0 = time.monotonic()
    with pytest.raises(hygiene.GateTimeout) as e:
        hygiene.prepare([], limit_s=0.3, poll_s=0.1, proc=proc, sys=tmp_path / "sys")
    assert 0.3 <= time.monotonic() - t0 < 2
    assert str(e.value).startswith("gate_timeout:")
    assert "700 /usr/bin/ninja -C /x/build" in str(e.value)
    assert e.value.waited_s >= 0.3
    assert e.value.busy == ["700 /usr/bin/ninja -C /x/build"]
    assert e.value.state["load1"] == 1.0
    assert capsys.readouterr().err.count("ttiom-eval: gate: waiting") == 1


def test_prepare_waits_until_quiet_then_drops(tmp_path, monkeypatch, capsys):
    proc = _machine(tmp_path)
    _write(proc / "meminfo", "Cached:         2048 kB\n")
    calls = []

    def turns_quiet(proc, sys):
        calls.append(time.monotonic())
        quiet = len(calls) >= 3
        return hygiene.Check(quiet, {"load1": 20.0, "io_full_avg60": 0.1}, [] if quiet else ["9 build/ttiom"])

    dropped = []
    monkeypatch.setattr(hygiene, "check", turns_quiet)
    monkeypatch.setattr(hygiene, "fadvise_dirs", lambda dirs: dropped.append(list(dirs)) or (3, 1234))
    start = hygiene.prepare([tmp_path / "m"], limit_s=5, poll_s=0.1, proc=proc, sys=tmp_path / "sys")
    assert len(calls) == 3 and dropped == [[tmp_path / "m"]]
    assert start["cold"] is True
    assert start["gate_wait_s"] >= 0.2
    assert (start["fadvised_files"], start["fadvised_bytes"]) == (3, 1234)
    assert start["cached"] == 2048 * 1024  # read after the drop, not the gate's state
    assert start["load1"] == 1.0
    [line] = capsys.readouterr().err.splitlines()
    assert line == "ttiom-eval: gate: waiting (load1 20.00, io full avg60 0.10, busy: 9 build/ttiom)"


def test_prepare_reads_the_module_limits_at_call_time(tmp_path, monkeypatch):
    monkeypatch.setattr(hygiene, "check", lambda proc, sys: hygiene.Check(False, {"load1": None}, []))
    monkeypatch.setattr(hygiene, "GATE_LIMIT_S", 0.05)
    monkeypatch.setattr(hygiene, "GATE_POLL_S", 0.01)
    with pytest.raises(hygiene.GateTimeout, match=r"^gate_timeout: .*load1 n/a.*busy: none"):
        hygiene.prepare([])


# --cold through ttiom-eval

START_KEYS = {
    *("time", "load1", "io_full_avg10", "io_full_avg60", "cached", "nvme_temp_c"),
    *("cold", "gate_wait_s", "fadvised_files", "fadvised_bytes"),
}
END_KEYS = {"time", "load1", "io_full_avg10", "io_full_avg60", "cached", "nvme_temp_c"}


def test_every_command_accepts_cold():
    for name in cli.COMMANDS:
        required = ["--kind", "speed"] if name == "abba" else []
        assert cli.parser().parse_args([name, *required, "--fake", "--cold"]).cold is True, name
        assert cli.parser().parse_args([name, *required, "--fake"]).cold is False, name


def _speed(tmp_path, monkeypatch, engine, *extra) -> int:
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    return cli.main(
        ["speed", "--fake", "--engine", str(engine), "--out", str(tmp_path / "out"), "--timeout", "30", *extra]
    )


def _summary(tmp_path) -> dict:
    return json.loads((tmp_path / "out" / "summary.json").read_text())


def test_without_cold_no_gate_and_no_drop(tmp_path, monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("called without --cold")

    monkeypatch.setattr(hygiene, "prepare", never)
    monkeypatch.setattr(hygiene, "fadvise_dirs", never)
    monkeypatch.setattr(hygiene, "check", never)
    assert _speed(tmp_path, monkeypatch, write_stub(tmp_path / "speed", SPEED)) == 0
    [c] = _summary(tmp_path)["configs"]
    start = c["machine"]["start"]
    assert set(start) == START_KEYS and set(c["machine"]["end"]) == END_KEYS
    assert start["cold"] is False
    assert (start["gate_wait_s"], start["fadvised_files"], start["fadvised_bytes"]) == (None, None, None)


def test_a_gate_timeout_starts_no_engine(tmp_path, monkeypatch, capsys):
    marker = tmp_path / "started"
    stub = write_stub(tmp_path / "speed", SPEED, head=marker_head(marker))
    busy = hygiene.Check(False, {"load1": 30.0, "io_full_avg60": 0.0}, ["9 build/ttiom"])
    monkeypatch.setattr(hygiene, "check", lambda proc, sys: busy)
    monkeypatch.setattr(hygiene, "GATE_LIMIT_S", 0.2)
    monkeypatch.setattr(hygiene, "GATE_POLL_S", 0.05)
    assert _speed(tmp_path, monkeypatch, stub, "--cold") == 1
    assert "ttiom-eval: error: gate_timeout:" in capsys.readouterr().err
    assert not marker.exists()
    assert not (tmp_path / "out" / "summary.json").exists()
    assert not (tmp_path / "data").exists()


def test_cold_runs_record_the_machine(tmp_path, monkeypatch, quiet_machine):
    marker = tmp_path / "started"
    stub = write_stub(tmp_path / "speed", SPEED, head=marker_head(marker))
    assert _speed(tmp_path, monkeypatch, stub, "--cold", "--runs", "2") == 0
    assert marker.exists()
    [c] = _summary(tmp_path)["configs"]
    m = c["machine"]
    assert list(m) == ["start", "end", "per_run"] and len(m["per_run"]) == 2
    for run in m["per_run"]:
        assert set(run["start"]) == START_KEYS and set(run["end"]) == END_KEYS
        assert run["start"]["cold"] is True and run["start"]["fadvised_files"] == 0
        assert run["start"]["gate_wait_s"] >= 0
    assert m["start"] == m["per_run"][0]["start"] and m["end"] == m["per_run"][1]["end"]
    assert m["per_run"][0]["start"]["time"] <= m["per_run"][0]["end"]["time"] <= m["per_run"][1]["start"]["time"]
    md = (tmp_path / "out" / "summary.md").read_text()
    [line] = [x for x in md.splitlines() if x.startswith("- machine default:")]
    assert ", cold true, gate wait 0.0 s" in line and "load1 " in line and "Cached " in line and "NVMe max " in line
