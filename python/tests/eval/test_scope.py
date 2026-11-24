# SPDX-License-Identifier: Apache-2.0
"""The cgroup scope runner (RUNNER spec): cap and CPU rules, the sampler on fixture trees, OOM detection with
fake_systemd, the scope argv and options, and Session's memory records end to end with stub engines."""

import json
import os
import resource
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from ttiom.client import Engine, EngineError, build_command, scope_argv
from ttiom.eval import cli, default_cap, host, report, scope
from ttiom.eval.runs import Record, RunError, Session

from .conftest import ENGINE, ROOT, SPEED, marker_head, write_stub

GIB = 1 << 30
REAL_DEFAULT_CAP = scope.default_cap_bytes


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_scope_imports_first():
    """scope is a leaf of the Session: importing it first, in a fresh interpreter, works (no import cycle)."""
    for module in ("ttiom.eval.scope", "ttiom.eval.runs"):
        result = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr


# --- cap and CPU rules


def test_default_cap_bytes():
    assert scope.default_cap_bytes(160 * GIB, 180 * GIB) == 160 * GIB
    assert scope.default_cap_bytes(160 * GIB, 100 * GIB) == 92 * GIB
    assert scope.default_cap_bytes(resource.RLIM_INFINITY, 100 * GIB) == 92 * GIB
    with pytest.raises(RunError):
        scope.default_cap_bytes(160 * GIB, int(8.5 * GIB))
    with pytest.raises(RunError):
        scope.default_cap_bytes(160 * GIB, None)


def test_cpulists():
    assert scope.parse_cpulist("0-7,16-23\n") == [*range(8), *range(16, 24)]
    assert scope.parse_cpulist("3") == [3]
    assert scope.format_cpulist([16, 0, 1, 2, 5, 17]) == "0-2,5,16-17"


def _cpus(root: Path, l3: str, siblings) -> Path:
    """A fixture sysfs: CPU 0's caches index0-2 (levels 1, 1, 2) and index3 (level 3, shared by `l3`), and each L3
    CPU's thread_siblings_list from siblings(cpu)."""
    cpu = root / "devices" / "system" / "cpu"
    for i, level in enumerate((1, 1, 2, 3)):
        _write(cpu / "cpu0" / "cache" / f"index{i}" / "level", f"{level}\n")
        _write(cpu / "cpu0" / "cache" / f"index{i}" / "shared_cpu_list", l3 if level == 3 else "0,16\n")
    for n in scope.parse_cpulist(l3):
        _write(cpu / f"cpu{n}" / "topology" / "thread_siblings_list", f"{siblings(n)}\n")
    return root


def beha_sys(root: Path) -> Path:
    """beha: 16 cores, CPU n and n + 16 siblings, CPU 0's L3 shared by 0-7,16-23."""
    return _cpus(root, "0-7,16-23\n", lambda n: f"{n % 16},{n % 16 + 16}")


def test_cores8_cpus(tmp_path):
    assert scope.cores8_cpus(beha_sys(tmp_path / "beha")) == "0-7,16-23"
    assert scope.cores8_cpus(_cpus(tmp_path / "plain", "0-15", str)) == "0-7"
    with pytest.raises(RunError, match="6 cores"):
        scope.cores8_cpus(_cpus(tmp_path / "six", "0-5,16-21", lambda n: f"{n % 16},{n % 16 + 16}"))
    with pytest.raises(RunError):
        scope.cores8_cpus(tmp_path / "none")


# --- verdict


def _samples(rss_gib, fill_from=0, **extra):
    return [
        {"VmRSS": int(r * GIB), "anon": int(r * GIB), "shmem": 0, "after_fill": i >= fill_from, **extra}
        for i, r in enumerate(rss_gib)
    ]


def test_verdict():
    cap = 128 * GIB
    samples = _samples([20, 99, 100, 101], fill_from=1)  # the median after the fill: 100 GiB
    v = scope.verdict(samples, cap, {"anonymous": 102 * GIB}, False, memory_max=cap)
    assert v["ledger_ratio"] == pytest.approx(1.02, abs=0.0005)
    assert v["cap_honoured"] is True
    assert (v["cap_bytes"], v["memory_max"], v["peak_rss"], v["peak_anon"]) == (cap, cap, 101 * GIB, 101 * GIB)
    assert v["ledger_total"] == 102 * GIB and v["oom_killed"] is False
    v = scope.verdict(samples, cap, {"anonymous": 104 * GIB}, False)
    assert v["ledger_ratio"] == pytest.approx(1.04, abs=0.0005) and v["cap_honoured"] is False
    over = _samples([100, 100, 129, 100])
    assert scope.verdict(over, cap, {"anonymous": 100 * GIB}, False)["cap_honoured"] is False
    v = scope.verdict(samples, cap, None, False)
    assert (v["ledger_total"], v["ledger_ratio"], v["cap_honoured"]) == (None, None, None)
    assert scope.verdict(samples, cap, {"anonymous": 102 * GIB}, True)["cap_honoured"] is False
    assert set(v) == {*scope.MEMORY_KEYS}


# --- the sampler on fixture trees


def _trees(tmp_path: Path, unit: str) -> dict:
    """/proc, /sys and cgroup fixture roots: the scope app.slice/<unit>.scope with engine 4242 (and 4300)."""
    proc, sysfs, cgroup = tmp_path / "proc", tmp_path / "sys", tmp_path / "cgroup"
    _write(proc / "loadavg", "3.50 2.00 1.00 2/900 4300\n")
    _write(proc / "pressure" / "io", "some avg10=1.00 avg60=1.00 avg300=1.00 total=1\nfull avg10=0.25 avg60=0.50 x=1\n")
    _write(proc / "meminfo", "MemTotal: 2000 kB\nMemAvailable: 1000 kB\nCached: 300 kB\n")
    _write(
        proc / "4242" / "status", "Name:\tttiom\nVmLck:\t  64 kB\nVmRSS:\t 10485760 kB\nHugetlbPages:\t 4194304 kB\n"
    )
    _write(sysfs / "class" / "nvme" / "nvme0" / "hwmon1" / "temp1_input", "44850\n")
    _write(sysfs / "class" / "nvme" / "nvme1" / "hwmon2" / "temp1_input", "51000\n")
    s = cgroup / "user.slice" / "app.slice" / f"{unit}.scope"
    _write(s / "cgroup.procs", "4300\n4242\n")
    _write(s / "memory.current", "2048\n")
    _write(s / "memory.peak", "4096\n")
    _write(s / "memory.max", f"{64 * GIB}\n")
    _write(s / "memory.stat", "anon 1000\nfile 200\nkernel 7\nshmem 30\nunevictable 64\n")
    return {"proc": proc, "sys": sysfs, "cgroup": cgroup}


def _tsv(path: Path) -> list[dict]:
    header, *rows = path.read_text().splitlines()
    return [dict(zip(header.split("\t"), row.split("\t"), strict=True)) for row in rows]


def test_sampler_rows(tmp_path, fake_systemd):
    unit = "ttiom-eval-1-1"
    roots = _trees(tmp_path, unit)
    (fake_systemd / "show").write_text(f"ControlGroup=/user.slice/app.slice/{unit}.scope\n")
    tsv = tmp_path / "memory.tsv"
    sampler = scope.Sampler(unit, tsv, 3, **roots)
    first = sampler.sample()
    sampler.mark_fill()
    sampler.sample()
    assert [s["after_fill"] for s in sampler.samples] == [False, True]
    assert first["t"] == 0
    header = tsv.read_text().splitlines()[0].split("\t")
    assert header == [*scope.COLUMNS, "nvme0_temp", "nvme1_temp"]
    rows = _tsv(tsv)
    assert len(rows) == 2
    assert rows[0] == {
        "run": "3",
        "t": "0.00",
        "procs": "2",
        "VmRSS": str(10 * GIB),
        "VmLck": str(64 * 1024),
        "HugetlbPages": str(4 * GIB),
        "memory.current": "2048",
        "memory.peak": "4096",
        "anon": "1000",
        "file": "200",
        "shmem": "30",
        "unevictable": "64",
        "MemAvailable": str(1000 * 1024),
        "Cached": str(300 * 1024),
        "load1": "3.5",
        "io_full_avg10": "0.25",
        "nvme0_temp": "44.85",
        "nvme1_temp": "51",
    }
    assert sampler.memory_max == 64 * GIB
    # HugetlbPages is apart: the peak RSS is VmRSS alone
    assert scope.verdict(sampler.samples, 128 * GIB, None, False)["peak_rss"] == 10 * GIB
    assert sum("show ttiom-eval-1-1.scope -p ControlGroup" in c for c in (fake_systemd / "calls").open()) == 1

    # Missing files leave empty fields; a second sampler of the same file keeps its header.
    for name in ("memory.peak", "memory.stat"):
        (roots["cgroup"] / "user.slice" / "app.slice" / f"{unit}.scope" / name).unlink()
    (roots["proc"] / "loadavg").unlink()
    scope.Sampler(unit, tsv, 4, **roots).sample()
    rows = _tsv(tsv)
    assert len(rows) == 3 and rows[2]["run"] == "4"
    assert [rows[2][k] for k in ("memory.peak", "anon", "file", "shmem", "unevictable", "load1")] == [""] * 6
    assert rows[2]["VmRSS"] == str(10 * GIB)


def test_sampler_reads_only_its_own_scope(tmp_path, fake_systemd):
    """A ControlGroup not ending in /<unit>.scope (the caller's own cgroup) is never read."""
    unit = "ttiom-eval-1-1"
    roots = _trees(tmp_path, unit)
    (fake_systemd / "show").write_text("ControlGroup=/user.slice/app.slice\n")
    _write(roots["cgroup"] / "user.slice" / "app.slice" / "memory.current", "1\n")
    sampler = scope.Sampler(unit, tmp_path / "memory.tsv", 1, **roots)
    sampler.sample()
    (fake_systemd / "show").write_text("Result=success\n")  # no ControlGroup at all (--fake's default)
    sampler.sample()
    for row in _tsv(tmp_path / "memory.tsv"):
        assert [row[k] for k in scope.COLUMNS[2:12]] == [""] * 10
        assert row["MemAvailable"] == str(1000 * 1024)
    assert sampler.memory_max is None


def test_sampler_thread(tmp_path, fake_systemd):
    sampler = scope.Sampler("ttiom-eval-1-1", tmp_path / "memory.tsv", 1, interval_s=0.5, **_trees(tmp_path, "x"))
    sampler.start()
    time.sleep(0.7)
    sampler.stop()
    assert len(sampler.samples) == 2
    assert [s["t"] for s in sampler.samples][0] == 0
    assert 0.4 <= sampler.samples[1]["t"] <= 0.6
    assert not sampler._thread.is_alive()


# --- OOM detection


def _calls(d: Path) -> list[str]:
    return (d / "calls").read_text().splitlines()


def test_check_oom_signals(fake_systemd):
    d = fake_systemd
    unit = "ttiom-eval-1-1"
    reset = f"systemctl --user reset-failed {unit}.scope"
    assert not scope.check_oom(unit)
    assert _calls(d)[-1] == reset
    (d / "show").write_text("Result=oom-kill\nActiveState=failed\n")
    assert scope.check_oom(unit)
    assert _calls(d)[-1] == reset
    (d / "show_rc").write_text("1\n")
    (d / "journal").write_text(f"{unit}.scope: A process of this unit has been killed by the OOM killer.\n")
    assert scope.check_oom(unit)
    assert _calls(d)[-2] == f"journalctl --user -u {unit}.scope --no-pager" and _calls(d)[-1] == reset
    (d / "journal").write_text(f"{unit}.scope: Deactivated successfully.\n")
    assert not scope.check_oom(unit)
    assert _calls(d)[-1] == reset


def test_journal_fallback_reads_from_the_run_start(fake_systemd):
    (fake_systemd / "show_rc").write_text("1\n")
    scope.check_oom("u", since=1763770000.7)
    assert "journalctl --user -u u.scope --since @1763770000 --no-pager" in _calls(fake_systemd)


def test_session_bounds_the_journal_to_its_run(tmp_path, fake_systemd):
    (fake_systemd / "show_rc").write_text("1\n")
    t0 = int(time.time())
    _generate(_session(tmp_path, write_stub(tmp_path / "speed", SPEED), "--cap-gib", "1"))
    [line] = [c for c in _calls(fake_systemd) if c.startswith("journalctl")]
    since = int(line.split("--since @")[1].split()[0])
    assert t0 <= since <= time.time()


def test_check_oom_waits_while_active(fake_systemd):
    (fake_systemd / "show").write_text("Result=success\nActiveState=deactivating\n")
    t0 = time.monotonic()
    assert not scope.check_oom("u", wait_s=0.5, poll_s=0.1)
    assert 0.5 <= time.monotonic() - t0 < 2
    assert sum(" show u.scope" in c for c in _calls(fake_systemd)) >= 4


def _user_scopes_work() -> bool:
    try:
        argv = ["systemd-run", "--user", "--scope", "--quiet", "--", "true"]
        return subprocess.run(argv, capture_output=True, timeout=10, check=False).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _units(pattern: str) -> str:
    argv = ["systemctl", "--user", "list-units", "--all", "--plain", "--no-legend", pattern]
    return subprocess.run(argv, capture_output=True, text=True, timeout=10, check=False).stdout


def test_real_scope_oom_is_detected(tmp_path):
    """A 256 MiB allocation in a real 64 MiB scope: the user manager's Result=oom-kill, and no unit left."""
    if not _user_scopes_work():
        pytest.skip("systemd-run --user cannot start a scope here")
    stub = tmp_path / "alloc"
    stub.write_text(f"#!{sys.executable}\nx = b'\\1' * (256 << 20)\n")
    stub.chmod(0o755)
    unit = f"ttiom-eval-{os.getpid()}-test"
    t0 = time.monotonic()
    argv = build_command(fake=True, engine=stub, scope_unit=unit, memory_max=64 << 20)
    assert subprocess.run(argv, capture_output=True, timeout=10, check=False).returncode != 0
    assert scope.check_oom(unit)
    assert time.monotonic() - t0 < 10
    assert _units(f"ttiom-eval-{os.getpid()}-*") == ""


# --- options and argv


def test_every_command_takes_cap_and_cores():
    for name, command in cli.COMMANDS.items():
        cmd = [name, "--kind", "speed"] if name == "abba" else [name]
        if not command.cell:  # matrix: its own --cores list and --caps
            assert cli.main([*cmd, "--fake", "--dry-run", "--cap-gib", "64"]) == 2, name
            continue
        args = cli.parser().parse_args([*cmd, "--fake", "--cap-gib", "64", "--cores", "8"])
        assert (args.cap_gib, args.cores) == (64, 8), name
        args = cli.parser().parse_args([*cmd, "--fake", "--cap-gib", "default"])
        assert (args.cap_gib, args.cores) == ("default", 16), name
        args = cli.parser().parse_args([*cmd, "--fake"])
        assert (args.cap_gib, args.cores) == (None, 16), name
        for bad in (["--cap-gib", "0"], ["--cap-gib", "x"], ["--cores", "12"]):
            assert cli.main([*cmd, "--fake", *bad]) == 2, (name, bad)


@pytest.fixture
def beha_cores(tmp_path, monkeypatch):
    """scope.cores8_cpus on a fixture of beha's sysfs."""
    root = beha_sys(tmp_path / "beha-sys")
    real = scope.cores8_cpus
    monkeypatch.setattr(scope, "cores8_cpus", lambda sys=root: real(root))


def _argv(tmp_path, *options) -> list[str]:
    args = cli.parser().parse_args(["speed", "--out", str(tmp_path / "out"), *options])
    return Session("speed", args).command()


def test_scope_argv(tmp_path, beha_cores):
    scope_part = [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        f"--unit=ttiom-eval-{os.getpid()}-1",
        "-p",
        "MemoryMax=68719476736",
        "--",
        "taskset",
        "-c",
        "0-7,16-23",
        str(ENGINE),
    ]
    sets = ["--set", "memory.cap_mib=65536", "--set", "placement.profile.shipped_only=true"]
    device_run = [str(ROOT / "scripts" / "device-run"), "--device", "--ram", "--timeout", "3600", "--"]
    device = _argv(tmp_path, "--model-dir", "/m/d", "--cap-gib", "64", "--cores", "8")
    assert device == [*device_run, *scope_part, "--model-dir", "/m/d", *sets]
    fake = _argv(tmp_path, "--fake", "--cap-gib", "64", "--cores", "8")
    assert fake == [*scope_part, *sets, "--fake-backend"]
    # the cap key after a --set of the same key, so it wins
    overridden = _argv(tmp_path, "--fake", "--cap-gib", "64", "--set", "memory.cap_mib=1")
    assert overridden[overridden.index(str(ENGINE)) + 1 :] == ["--set", "memory.cap_mib=1", *sets, "--fake-backend"]
    # --cores 16: no taskset; no options: today's argv
    assert "taskset" not in _argv(tmp_path, "--fake", "--cap-gib", "64", "--cores", "16")
    assert _argv(tmp_path, "--model-dir", "/m/d") == [
        str(ROOT / "scripts" / "device-run"),
        *device_run[1:],
        str(ENGINE),
        "--model-dir",
        "/m/d",
        sets[2],
        sets[3],
    ]
    # --cores 8 alone: taskset without a scope
    assert _argv(tmp_path, "--fake", "--cores", "8")[:4] == ["taskset", "-c", "0-7,16-23", str(ENGINE)]


def test_a_scope_needs_a_memory_max():
    for bad in (None, 0, -1, "1G", 1.5):
        with pytest.raises(ValueError, match="memory_max"):
            build_command(fake=True, engine="e", scope_unit="u", memory_max=bad)
    assert "MemoryMax=1" in build_command(fake=True, engine="e", scope_unit="u", memory_max=1)


def test_scope_argv_alone():
    assert scope_argv("u", 5) == ["systemd-run", "--user", "--scope", "--quiet", "--unit=u", "-p", "MemoryMax=5", "--"]
    for bad in (None, 0, "default", 1.5):
        with pytest.raises(ValueError, match="memory_max"):
            scope_argv("u", bad)


def _helper(unit: str) -> list[str]:
    return [sys.executable, "-P", "-m", "ttiom.eval.default_cap", f"--unit={unit}", "--"]


def test_cap_default_argv(tmp_path, monkeypatch):
    """Under default the client computes no MemoryMax: the helper takes systemd-run's place and passes no cap key."""
    monkeypatch.setattr(host, "meminfo", lambda proc=None: pytest.fail("the client must not read meminfo"))
    argv = _argv(tmp_path, "--fake", "--cap-gib", "default")
    sets = ["--set", "placement.profile.shipped_only=true"]
    assert argv == [*_helper(f"ttiom-eval-{os.getpid()}-1"), str(ENGINE), *sets, "--fake-backend"]
    default = build_command(fake=True, engine="e", scope_unit="u", memory_max="default")
    assert default == [*_helper("u"), "e", "--fake-backend"]


def _meminfo(proc: Path, available: int) -> Path:
    _write(proc / "meminfo", f"MemTotal: {200 * GIB // 1024} kB\nMemAvailable: {available // 1024} kB\n")
    return proc


def _run_helper(argv, proc: Path, memlock: int):
    execs = []
    code = default_cap.main(
        argv, proc=proc, getrlimit=lambda which: (memlock, memlock), execvp=lambda f, a: execs.append((f, a))
    )
    return code, execs


def test_default_cap_helper(tmp_path, capsys):
    proc = _meminfo(tmp_path / "proc", 100 * GIB)
    code, [(file, argv)] = _run_helper(["--unit=u", "--", "e", "-x"], proc, resource.RLIM_INFINITY)
    assert (code, file, argv) == (0, "systemd-run", [*scope_argv("u", 92 * GIB), "e", "-x"])
    line = capsys.readouterr().err
    assert line == (
        f"ttiom-eval: --cap-gib default: MemoryMax={92 * GIB} at the start "
        f"(RLIMIT_MEMLOCK infinity, MemAvailable {100 * GIB})\n"
    )
    assert scope.started_cap([{"type": "ready"}, {"type": "client_unparsed", "text": line.rstrip()}]) == 92 * GIB
    assert scope.started_cap([{"type": "client_unparsed", "text": "other"}]) is None
    for bad in (["--", "e"], ["--unit=u", "e"], ["--unit=u", "--"], []):
        assert _run_helper(bad, proc, GIB * 4) == (3, []), bad
        assert capsys.readouterr().err.startswith("ttiom-eval: --cap-gib default: usage"), bad
    assert _run_helper(["--unit=u", "--", "e"], tmp_path / "none", GIB * 4) == (3, [])
    assert "MemAvailable is unreadable" in capsys.readouterr().err


def test_cap_default_follows_the_lock_grant(tmp_path, monkeypatch, capsys):
    """MemAvailable rises between the command's construction (34.5 GiB) and the lock grant (174 GiB): MemoryMax
    follows the value at the grant, read inside device-run's job (Spec of EVAL-DEFAULT-CAP-AT-START)."""
    monkeypatch.setattr(host, "meminfo", lambda proc=None: {"MemAvailable": int(34.5 * GIB)})
    argv = _argv(tmp_path, "--model-dir", "/m/d", "--cap-gib", "default")
    assert not any("MemoryMax=" in a for a in argv)
    after = argv.index("--") + 1
    assert argv[0] == str(ROOT / "scripts" / "device-run")
    unit = f"ttiom-eval-{os.getpid()}-1"
    assert argv[after : after + 6] == _helper(unit)
    engine_part = argv[after + 6 :]
    assert engine_part == [str(ENGINE), "--model-dir", "/m/d", "--set", "placement.profile.shipped_only=true"]
    # the locks granted: device-run runs the argv after its --
    monkeypatch.undo()
    granted = _meminfo(tmp_path / "granted", 174 * GIB)
    code, [(_, execd)] = _run_helper(argv[after + 4 :], granted, 160 * GIB)
    assert code == 0 and execd == [*scope_argv(unit, 160 * GIB), *engine_part]
    assert f"MemoryMax={int(26.5 * GIB)}" not in execd
    # under 9 GiB free at the grant the cap would be under 1 GiB: an error, and the engine never starts
    code, execs = _run_helper(argv[after + 4 :], _meminfo(tmp_path / "low", int(8.5 * GIB)), 160 * GIB)
    assert (code, execs) == (3, [])
    assert "under 1 GiB" in capsys.readouterr().err


def test_short_l3_fails_before_any_engine(tmp_path, monkeypatch):
    root = _cpus(tmp_path / "six", "0-5", str)
    real = scope.cores8_cpus
    monkeypatch.setattr(scope, "cores8_cpus", lambda sys=root: real(root))
    with pytest.raises(RunError):
        Session("speed", cli.parser().parse_args(["speed", "--fake", "--out", str(tmp_path), "--cores", "8"]))


# --- Session end to end, with stub engines and fake_systemd

# Answers the first generate with one token, then dies as an OOM kill does.
DIES_MID_REQUEST = """
for line in sys.stdin:
    req = json.loads(line)
    print(json.dumps({"type": "token", "id": req["id"], "token": 3, "text": "a", "ms": 1.0}), flush=True)
    os._exit(137)
"""


def _speed(tmp_path, monkeypatch, engine, *extra) -> int:
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    out = tmp_path / "out"
    return cli.main(["speed", "--fake", "--engine", str(engine), "--out", str(out), "--timeout", "30", *extra])


def _samplers() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("ttiom-eval-sampler")]


def test_speed_with_a_cap_records_memory(tmp_path, monkeypatch, fake_systemd):
    assert _speed(tmp_path, monkeypatch, write_stub(tmp_path / "speed", SPEED), "--cap-gib", "1") == 0
    assert not _samplers()
    tsv = (tmp_path / "out" / "default" / "memory.tsv").read_text().splitlines()
    assert tsv[0].startswith("run\tt\tprocs\t") and sum(line.startswith("run\t") for line in tsv) == 1
    rows = _tsv(tmp_path / "out" / "default" / "memory.tsv")
    assert len(rows) >= 1 and {r["run"] for r in rows} == {"1"}
    [c] = json.loads((tmp_path / "out" / "summary.json").read_text())["configs"]
    m = c["memory"]
    assert list(m) == [*scope.MEMORY_KEYS, "per_run"] and len(m["per_run"]) == 1
    assert (m["cap_bytes"], m["oom_killed"], m["ledger_total"], m["cap_honoured"]) == (GIB, False, None, None)
    md = (tmp_path / "out" / "summary.md").read_text()
    [line] = [x for x in md.splitlines() if x.startswith("- memory default:")]
    assert "cap 1.0 GiB" in line and "OOM false" in line and "cap honoured n/a" in line
    unit = f"ttiom-eval-{os.getpid()}-1"
    calls = _calls(fake_systemd)
    assert any(c.startswith(f"systemd-run --user --scope --quiet --unit={unit} -p MemoryMax={GIB} --") for c in calls)
    assert calls[-1] == f"systemctl --user reset-failed {unit}.scope"


def test_speed_with_default_cap_records_memory(tmp_path, monkeypatch, fake_systemd):
    """The helper really runs, as a subprocess, on a fixture meminfo: the scope's MemoryMax and the record's cap_bytes
    are the value it computed."""
    memlock = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    if memlock != resource.RLIM_INFINITY and memlock < 2 * GIB:
        pytest.skip("soft RLIMIT_MEMLOCK under 2 GiB: --cap-gib default would be an error")
    monkeypatch.setenv("TTIOM_EVAL_PROC_DIR", str(_meminfo(tmp_path / "proc", 20 * GIB)))
    cap = REAL_DEFAULT_CAP(memlock, 20 * GIB)
    assert _speed(tmp_path, monkeypatch, write_stub(tmp_path / "speed", SPEED), "--cap-gib", "default") == 0
    unit = f"ttiom-eval-{os.getpid()}-1"
    calls = _calls(fake_systemd)
    assert any(c.startswith(f"systemd-run --user --scope --quiet --unit={unit} -p MemoryMax={cap} --") for c in calls)
    [c] = json.loads((tmp_path / "out" / "summary.json").read_text())["configs"]
    assert c["memory"]["cap_bytes"] == cap and c["memory"]["per_run"][0]["cap_bytes"] == cap


def test_speed_with_default_cap_refused_names_the_reason(tmp_path, monkeypatch, capsys, fake_systemd):
    """The helper refuses (MemAvailable 8.5 GiB at the start): the run fails with the helper's reason, not only its
    exit code, and the engine never starts (review R1-1)."""
    marker = tmp_path / "started"
    stub = write_stub(tmp_path / "speed", SPEED, marker_head(marker))
    monkeypatch.setenv("TTIOM_EVAL_PROC_DIR", str(_meminfo(tmp_path / "proc", int(8.5 * GIB))))
    assert _speed(tmp_path, monkeypatch, stub, "--cap-gib", "default") == 1
    err = capsys.readouterr().err
    assert "ttiom-eval: error: --cap-gib default: the cap would be 0.50 GiB, under 1 GiB" in err, err
    assert not marker.exists()
    assert (
        scope.refused_cap([{"type": "client_unparsed", "text": "ttiom-eval: --cap-gib default: MemoryMax=5 x"}]) is None
    )


def test_speed_without_a_cap_records_no_memory(tmp_path, monkeypatch, fake_systemd):
    assert _speed(tmp_path, monkeypatch, write_stub(tmp_path / "speed", SPEED)) == 0
    [c] = json.loads((tmp_path / "out" / "summary.json").read_text())["configs"]
    assert c["memory"] is None
    assert not (tmp_path / "out" / "default" / "memory.tsv").exists()
    assert _calls(fake_systemd) == []
    assert "- memory " not in (tmp_path / "out" / "summary.md").read_text()


def _session(tmp_path, stub, *extra) -> Session:
    args = ["speed", "--fake", "--engine", str(stub), "--out", str(tmp_path / "out"), "--timeout", "30", *extra]
    return Session("speed", cli.parser().parse_args(args))


def _generate(session: Session) -> None:
    with session.engine("default") as run:
        run.engine.complete(tokens=[3, 4], max_tokens=4, timeout=run.left())


def test_oom_kill_at_exit(tmp_path, monkeypatch, capsys, fake_systemd):
    (fake_systemd / "show").write_text("Result=oom-kill\nActiveState=failed\n")
    stub = write_stub(tmp_path / "speed", SPEED)
    with pytest.raises(scope.OomKilled) as e:
        _generate(_session(tmp_path, stub, "--cap-gib", "1"))
    assert e.value.name == "default" and e.value.unit == f"ttiom-eval-{os.getpid()}-1"
    assert e.value.memory["oom_killed"] is True and e.value.memory["cap_honoured"] is False
    assert _calls(fake_systemd)[-1] == f"systemctl --user reset-failed {e.value.unit}.scope"
    assert _speed(tmp_path, monkeypatch, stub, "--cap-gib", "1") == 1
    assert "OOM-killed in ttiom-eval-" in capsys.readouterr().err
    assert not (tmp_path / "out" / "summary.json").exists()
    assert not _samplers()


def test_exit_137_without_oom_is_no_oom_kill(tmp_path, fake_systemd):
    stub = write_stub(tmp_path / "speed", SPEED + "sys.exit(137)\n")
    with pytest.raises(EngineError) as e:
        _generate(_session(tmp_path, stub, "--cap-gib", "1"))
    assert not isinstance(e.value, scope.OomKilled) and e.value.exit_code == 137
    assert _calls(fake_systemd)[-1].startswith("systemctl --user reset-failed ")


def test_oom_kill_during_a_request(tmp_path, fake_systemd):
    (fake_systemd / "show").write_text("Result=oom-kill\nActiveState=failed\n")
    session = _session(tmp_path, write_stub(tmp_path / "dies", "import os\n" + DIES_MID_REQUEST), "--cap-gib", "1")
    with pytest.raises(scope.OomKilled) as e:
        _generate(session)
    assert isinstance(e.value.__cause__, EngineError)
    assert _calls(fake_systemd)[-1] == f"systemctl --user reset-failed {e.value.unit}.scope"
    assert not _samplers()
    # the next run is the session's second unit
    (fake_systemd / "show").write_text("Result=success\nActiveState=inactive\n")
    session.args.engine = write_stub(tmp_path / "speed", SPEED)
    _generate(session)
    assert _calls(fake_systemd)[-1] == f"systemctl --user reset-failed ttiom-eval-{os.getpid()}-2.scope"
    assert [r.memory["oom_killed"] for r in session.records] == [False]


def _record(name: str, memory: dict | None) -> Record:
    return Record(name, [], {}, [], None, memory)


def test_memory_per_config(tmp_path):
    cap = 128 * GIB
    first = scope.verdict(_samples([100, 101]), cap, {"anonymous": 102 * GIB}, False, memory_max=cap)
    second = scope.verdict(_samples([90, 120]), cap, {"anonymous": 95 * GIB}, False, memory_max=cap)
    assert first["cap_honoured"] is True and second["cap_honoured"] is False
    session = types.SimpleNamespace(records=[_record("a", first), _record("b", None), _record("a", second)])
    m = report.memory(session, "a")
    assert m["per_run"] == [first, second]
    assert (m["peak_rss"], m["peak_anon"]) == (120 * GIB, 120 * GIB)
    assert m["ledger_total"] == 102 * GIB
    assert m["ledger_ratio"] == second["ledger_ratio"]  # 95/105 is farther from 1 than 102/100.5
    assert (m["oom_killed"], m["cap_honoured"]) == (False, False)
    assert report.memory(session, "b") is None
    nulls = scope.verdict(_samples([100]), cap, None, False)
    session.records = [_record("a", first), _record("a", nulls)]
    assert report.memory(session, "a")["cap_honoured"] is None
    session.records = [_record("a", first), _record("a", scope.verdict(_samples([100]), cap, None, True))]
    assert report.memory(session, "a")["oom_killed"] is True
    assert report.memory(session, "a")["cap_honoured"] is False


def test_ctrl_c_while_closing_still_ends_the_scope(tmp_path, monkeypatch, fake_systemd):
    """A KeyboardInterrupt during the normal path's engine.close: the sampler stops and reset-failed runs."""
    real_close = Engine.close

    def interrupted(self, timeout=None, kill_grace_s=5):
        code = real_close(self, timeout, kill_grace_s)
        if timeout != 0:
            raise KeyboardInterrupt
        return code

    monkeypatch.setattr(Engine, "close", interrupted)
    session = _session(tmp_path, write_stub(tmp_path / "speed", SPEED), "--cap-gib", "1")
    with pytest.raises(KeyboardInterrupt):
        _generate(session)
    assert _calls(fake_systemd)[-1] == f"systemctl --user reset-failed ttiom-eval-{os.getpid()}-1.scope"
    assert not _samplers()
    (fake_systemd / "show").write_text("Result=oom-kill\nActiveState=failed\n")
    with pytest.raises(scope.OomKilled) as e:
        _generate(session)
    assert isinstance(e.value.__cause__, KeyboardInterrupt)
    assert _calls(fake_systemd)[-1] == f"systemctl --user reset-failed ttiom-eval-{os.getpid()}-2.scope"
    assert not _samplers() and session.records == []
